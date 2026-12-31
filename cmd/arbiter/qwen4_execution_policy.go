package main

import (
	"arbiter/internal/ninferprofile"
	"arbiter/internal/qwen4profile"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"maps"
	"os/exec"
	"path/filepath"
	"slices"
	"sync/atomic"
)

const (
	qwenNeverRegistered uint8 = iota
	qwenRegistered
	qwenRetired
)

// Immutable actual launch stamp. Only set after successful worker start,
// together with the installed command/reader of that exact worker epoch.
type qwenWorkerLaunch struct {
	fingerprint [32]byte
	epoch       uint64
	cmd         *exec.Cmd
	readerDone  chan struct{}
	// Monotonic after any load dispatch attempt, under inst.mu. A failed
	// or truncated reply cannot prove that engine descendants were not born.
	enginePossible bool
	managed        *qwenManagedUnit
	// Root wait is started once under teardownMu, not once per retry.
	rootWait      <-chan struct{}
	writeGate     chan struct{}
	writePoisoned atomic.Bool
}

func isQwenProfileModel(modelID string) bool { return modelID == qwen4profile.ModelID }
func isNInferModel(modelID string) bool      { return modelID == ninferprofile.ModelID }
func isManagedNativeModel(modelID string) bool {
	return isQwenProfileModel(modelID) || isNInferModel(modelID)
}

// Only exact fixed profiles need the complete registered launch config.
// The experiment remains a regular audited Python worker, not a managed
// native engine and does not enter the Qwen/NInfer residency ledger.
func requiresExactRegisteredWorkerProfile(modelID string) bool {
	return isManagedNativeModel(modelID) || modelID == "intentional-moe-experiment"
}

func managedWorkerForModel(modelID string) string {
	if isQwenProfileModel(modelID) {
		return managedQwenWorker
	}
	if isNInferModel(modelID) {
		return managedNInferWorker
	}
	return ""
}

func qwenLaunchFingerprint(cfg ModelConfig) ([32]byte, error) {
	// Encode the settings that affect the launched worker and its retained
	// scheduler reservation/concurrency. JSON maps have deterministic key
	// ordering. Do not include changing latency statistics or keepalive.
	encoded, err := json.Marshal(struct {
		Worker     []string
		Params     map[string]string
		Memory     float64
		Concurrent int
	}{cfg.WorkerCmd, cfg.AdapterParams, cfg.MemoryGB, cfg.MaxConcurrent})
	if err != nil {
		return [32]byte{}, err
	}
	return sha256.Sum256(encoded), nil
}

func qwenLaunchChanged(before, after ModelConfig) bool {
	return before.MemoryGB != after.MemoryGB || before.MaxConcurrent != after.MaxConcurrent ||
		!slices.Equal(before.WorkerCmd, after.WorkerCmd) || !maps.Equal(before.AdapterParams, after.AdapterParams)
}

// workerExecutionConfigLocked preserves historical worker-only
// revalidation for other models. Fixed profiles need their real registered config.
// Caller owns inst.mu; never acquire a manager lock here (manager→instance
// is the pool's lock order). Registration is a monotonic instance-local
// authority set/revoked by the manager under both locks.
func (inst *Instance) workerExecutionConfigLocked() (ModelConfig, error) {
	retained := ModelConfig{WorkerCmd: cloneStrings(inst.workerCmd), AdapterParams: cloneAdapterParams(inst.adapterParams)}
	if !requiresExactRegisteredWorkerProfile(inst.ModelID) {
		return retained, nil
	}
	if inst.qwenRegistration != qwenRegistered || inst.manager == nil || inst.manager.config == nil || inst.host != LocalHost {
		if inst.ModelID == "intentional-moe-experiment" {
			return ModelConfig{}, fmt.Errorf("fixed MoE experiment requires a registered local Spark instance")
		}
		return ModelConfig{}, fmt.Errorf("Qwen4 execution requires a registered local Spark instance")
	}
	selected, ok := inst.manager.config.GetModel(inst.ModelID)
	if !ok || selected.MaxInstances == nil || *selected.MaxInstances != 1 ||
		selected.MemoryGB != inst.memoryGB || selected.MaxConcurrent != inst.MaxConcurrent ||
		!slices.Equal(selected.WorkerCmd, retained.WorkerCmd) || !maps.Equal(selected.AdapterParams, retained.AdapterParams) {
		if inst.ModelID == "intentional-moe-experiment" {
			return ModelConfig{}, fmt.Errorf("fixed MoE experiment registered config and retained instance do not agree, or model is disabled")
		}
		return ModelConfig{}, fmt.Errorf("Qwen4 registered config and retained instance do not agree, or model is disabled")
	}
	selected.WorkerCmd = retained.WorkerCmd
	selected.AdapterParams = retained.AdapterParams
	selected.Placements = cloneStrings(selected.Placements)
	instances := *selected.MaxInstances
	selected.MaxInstances = &instances
	if selected.PressureIndex != nil {
		p := *selected.PressureIndex
		selected.PressureIndex = &p
	}
	return selected, nil
}

func (inst *Instance) qwenWorkerCurrentLocked() error {
	if !isManagedNativeModel(inst.ModelID) {
		return nil
	}
	selected, err := inst.workerExecutionConfigLocked()
	if err != nil {
		return err
	}
	if err = validateAdapterParams(inst.projectRoot, inst.ModelID, selected); err != nil {
		return err
	}
	fingerprint, err := qwenLaunchFingerprint(selected)
	if err != nil {
		return err
	}
	launched := inst.qwenLaunched
	if launched == nil || launched.fingerprint != fingerprint || launched.epoch != inst.workerEpoch ||
		launched.cmd == nil || launched.cmd != inst.cmd || launched.cmd.Process == nil ||
		launched.readerDone == nil || launched.readerDone != inst.readerDone || inst.stdin == nil {
		return fmt.Errorf("Qwen4 worker generation or launched settings differ; explicit reload_workers is required")
	}
	if launched.writePoisoned.Load() {
		return fmt.Errorf("Qwen4 worker command stream requires accounted teardown")
	}
	if isNInferModel(inst.ModelID) && launched.managed == nil {
		return fmt.Errorf("NInfer managed authority required")
	}
	if launched.managed != nil && (managedWorkerForUnit(launched.managed.name) != managedWorkerForModel(inst.ModelID) || !launched.managed.current(filepath.Join(inst.projectRoot, managedWorkerForModel(inst.ModelID)))) {
		return fmt.Errorf("Qwen4 actual managed worker identity no longer current")
	}

	select {
	case <-launched.readerDone:
		return fmt.Errorf("Qwen4 launched worker reader has exited")
	default:
	}
	return nil
}

// Before returning a loaded fast path, or claiming VRAM for a new load,
// validate the actual registration and current selected settings. A warm
// loaded worker must additionally prove its immutable launch stamp.
func (inst *Instance) qwenExecutionAdmission() error {
	if !isManagedNativeModel(inst.ModelID) {
		return nil
	}
	inst.mu.Lock()
	defer inst.mu.Unlock()
	if inst.state == "error" && (inst.cmd != nil || inst.vramHeld || inst.qwenUnstarted != "") {
		return fmt.Errorf("Qwen4 previous residency requires accounted teardown")
	}
	if inst.state == "loaded" || inst.state == "unloaded" {
		return inst.qwenWorkerCurrentLocked()
	}
	selected, err := inst.workerExecutionConfigLocked()
	if err != nil {
		return err
	}
	return validateAdapterParams(inst.projectRoot, inst.ModelID, selected)
}

// Used only under manager.mu. Mark once and never re-admit a retired
// Instance object through a late pointer or reused instance name.
func revokeQwenRegistration(inst *Instance) {
	if inst == nil || !requiresExactRegisteredWorkerProfile(inst.ModelID) {
		return
	}
	inst.mu.Lock()
	inst.qwenRegistration = qwenRetired
	inst.mu.Unlock()
}

// A load response may have succeeded immediately before a reload
// retired this generation. Do not release its still-physical reservation
// based only on the stale policy result; the existing accounted teardown
// path owns that release.
type qwenResidencyStillHeldError struct{ cause error }

func (e qwenResidencyStillHeldError) Error() string {
	return "Qwen4 load no longer authorized; teardown must account for existing residency: " + e.cause.Error()
}
func (e qwenResidencyStillHeldError) Unwrap() error { return e.cause }

func (inst *Instance) qwenLaunchChangedLocked(cfg ModelConfig) bool {
	return qwenLaunchChanged(ModelConfig{MemoryGB: inst.memoryGB, MaxConcurrent: inst.MaxConcurrent, WorkerCmd: inst.workerCmd, AdapterParams: inst.adapterParams}, cfg)
}

// The existing operator-selected reload path is required for launch
// changes with a live process, including the resident-but-unloaded phase.
func (m *InstanceManager) qwenRequiresReload(modelID string, before, after ModelConfig) bool {
	if !isManagedNativeModel(modelID) || !qwenLaunchChanged(before, after) {
		return false
	}
	for _, inst := range m.GetModelInstances(modelID) {
		inst.mu.Lock()
		live := inst.cmd != nil || inst.state == "starting" || inst.state == "loading"
		inst.mu.Unlock()
		if live {
			return true
		}
	}
	return false
}

// An exact confirmed root exit is sufficient ONLY for a generation
// that never attempted a model load. The native worker starts vLLM only
// in its load command handler. Once dispatched, reparented engine
// descendants require an independent kernel containment witness. A
// closed pipe, process-group check or pattern sweep is not that witness.
func qwenRootOnlyCleanupConfirmed(launch *qwenWorkerLaunch, cmd *exec.Cmd, reader chan struct{}, rootExited, readerExited bool) bool {
	if launch == nil {
		return cmd == nil && reader == nil
	}
	return !launch.enginePossible && launch.cmd != nil && launch.cmd == cmd &&
		launch.readerDone != nil && launch.readerDone == reader && rootExited && readerExited
}
