package main

import (
	"arbiter/internal/qwen4profile"
	"bufio"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func qwenFixture(t *testing.T) (string, ModelConfig) {
	t.Helper()
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	model := filepath.Join(root, qwen4profile.Revision)
	if err = os.Mkdir(model, 0700); err != nil {
		t.Fatal(err)
	}
	cfg := repositoryWorkerConfig(root, "vllm-chat-worker", "vllm")
	cfg.MemoryGB = 90
	cfg.MaxConcurrent = 8
	pressure := 0.125
	cfg.PressureIndex = &pressure
	cfg.Placements = []string{"spark"}
	cfg.AdapterParams = map[string]string{
		"VLLM_PROFILE": "qwen4-text", "LLM_BACKEND": "vllm", "LLM_CTX_SIZE": "32768", "VLLM_MODEL": model,
		"VLLM_MODEL_REVISION": qwen4profile.Revision, "VLLM_MAX_MODEL_LEN": "32768", "VLLM_MAX_NUM_SEQS": "8",
		"VLLM_MAX_NUM_BATCHED_TOKENS": "8192", "VLLM_KV_CACHE_MEMORY_BYTES": "8589934592", "VLLM_GPU_MEMORY_UTILIZATION": "0.65",
	}
	return root, cfg
}
func TestQwen4ExactModelAdmission(t *testing.T) {
	root, cfg := qwenFixture(t)
	if err := validateAdapterParams(root, qwen4profile.ModelID, cfg); err != nil {
		t.Fatal(err)
	}
	if err := validateAdapterParams(root, "llm:lookalike", cfg); err == nil {
		t.Fatal("lookalike accepted")
	}
	for name, mutate := range map[string]func(*ModelConfig){
		"memory":      func(c *ModelConfig) { c.MemoryGB = 79 },
		"too_high":    func(c *ModelConfig) { c.MemoryGB = 91 },
		"concurrency": func(c *ModelConfig) { c.MaxConcurrent = 9 },
		"instances":   func(c *ModelConfig) { n := 2; c.MaxInstances = &n },
		"pressure":    func(c *ModelConfig) { p := 0.1; c.PressureIndex = &p },
		"remote":      func(c *ModelConfig) { c.Placements = []string{"other"} },
		"download":    func(c *ModelConfig) { c.AutoDownload = "anything" },
		"worker":      func(c *ModelConfig) { c.WorkerCmd = []string{"/tmp/fake"} },
		"args":        func(c *ModelConfig) { c.AdapterParams["VLLM_EXTRA_ARGS"] = "--trust-remote-code" },
	} {
		t.Run(name, func(t *testing.T) {
			root, cfg := qwenFixture(t)
			mutate(&cfg)
			if err := validateAdapterParams(root, qwen4profile.ModelID, cfg); err == nil {
				t.Fatal("unsafe config accepted")
			}
		})
	}
}

// The real Spawn path used to validate an incomplete ModelConfig. Use a
// deliberately missing fixture executable: correct policy reaches
// executable resolution and refuses there, never starting any process.
func TestQwen4SpawnRevalidatesActualRegisteredConfig(t *testing.T) {
	root, cfg := qwenFixture(t)
	config := &Config{Models: map[string]ModelConfig{qwen4profile.ModelID: cfg}}
	manager := NewInstanceManager(config, "", root)
	inst := manager.newInstance(qwen4profile.ModelID, qwen4profile.ModelID, cfg)
	manager.Register(inst)
	if err := inst.Spawn(); err == nil || !strings.Contains(err.Error(), "inspect path") {
		t.Fatalf("spawn did not reach missing executable check: %v", err)
	}
}
func TestQwen4SpawnRejectsStaleOrDisabledInstance(t *testing.T) {
	for name, change := range map[string]func(*ModelConfig){
		"disabled":    func(c *ModelConfig) { n := 0; c.MaxInstances = &n },
		"memory":      func(c *ModelConfig) { c.MemoryGB = 89 },
		"concurrency": func(c *ModelConfig) { c.MaxConcurrent = 7 },
		"worker":      func(c *ModelConfig) { c.WorkerCmd = []string{"/bad"} },
		"adapter": func(c *ModelConfig) {
			m := cloneAdapterParams(c.AdapterParams)
			m["VLLM_MTP_TOKENS"] = "3"
			c.AdapterParams = m
		},
	} {
		t.Run(name, func(t *testing.T) {
			root, cfg := qwenFixture(t)
			config := &Config{Models: map[string]ModelConfig{qwen4profile.ModelID: cfg}}
			mgr := NewInstanceManager(config, "", root)
			inst := mgr.newInstance(qwen4profile.ModelID, qwen4profile.ModelID, cfg)
			mgr.Register(inst)
			change(&cfg)
			config.SetModel(qwen4profile.ModelID, cfg)
			if err := inst.Spawn(); err == nil || !strings.Contains(err.Error(), "registered config and retained instance") {
				t.Fatalf("unexpected spawn policy: %v", err)
			}
		})
	}
	root, cfg := qwenFixture(t)
	inst := NewInstance(qwen4profile.ModelID, qwen4profile.ModelID, cfg.MaxConcurrent, cfg.MemoryGB, "", root)
	inst.workerCmd = cfg.WorkerCmd
	inst.adapterParams = cfg.AdapterParams
	if err := inst.Spawn(); err == nil || !strings.Contains(err.Error(), "registered local Spark instance") {
		t.Fatalf("unregistered spawn: %v", err)
	}
}

// Fixture only: no process is started, signalled or probed. The fake
// command pointer/epoch tests actual launch witness identity and policy.
type qwenFixturePipe struct {
	onWrite func()
}

func (p *qwenFixturePipe) Write(b []byte) (int, error) {
	if p.onWrite != nil {
		p.onWrite()
	}
	return len(b), nil
}
func (p *qwenFixturePipe) Close() error { return nil }

func qwenWarmFixture(t *testing.T) (*InstanceManager, *Instance, ModelConfig) {
	t.Helper()
	root, cfg := qwenFixture(t)
	manager := NewInstanceManager(&Config{VRAMBudgetGB: 90, Models: map[string]ModelConfig{qwen4profile.ModelID: cfg}}, "", root)
	inst := manager.newInstance(qwen4profile.ModelID, qwen4profile.ModelID, cfg)
	manager.Register(inst)
	fingerprint, err := qwenLaunchFingerprint(cfg)
	if err != nil {
		t.Fatal(err)
	}
	inst.mu.Lock()
	inst.cmd = &exec.Cmd{Process: &os.Process{Pid: 1}}
	inst.stdin = &qwenFixturePipe{}
	inst.workerEpoch = 1
	inst.readerDone = make(chan struct{})
	inst.state = "unloaded"
	inst.qwenLaunched = &qwenWorkerLaunch{fingerprint: fingerprint, epoch: inst.workerEpoch, cmd: inst.cmd, readerDone: inst.readerDone, writeGate: make(chan struct{}, 1)}
	inst.mu.Unlock()
	return manager, inst, cfg
}

func TestQwen4UnloadedProcessCannotBeRelabeled(t *testing.T) {
	manager, inst, cfg := qwenWarmFixture(t)
	if err := inst.Spawn(); err != nil {
		t.Fatal(err)
	}
	updated := cfg
	updated.AdapterParams = cloneAdapterParams(cfg.AdapterParams)
	updated.AdapterParams["VLLM_MTP_TOKENS"] = "3"
	if !manager.qwenRequiresReload(qwen4profile.ModelID, cfg, updated) {
		t.Fatal("unloaded live worker did not require reload")
	}
	manager.config.SetModel(qwen4profile.ModelID, updated)
	manager.ApplyModelConfig(qwen4profile.ModelID, updated)
	if inst.adapterParams["VLLM_MTP_TOKENS"] != "" {
		t.Fatal("live worker relabeled")
	}
	if err := inst.Spawn(); err == nil {
		t.Fatal("stale unloaded process accepted")
	}
	if err := inst.Load("cuda"); err == nil {
		t.Fatal("stale worker load accepted")
	}
}

func TestQwen4RetiredRegistrationCannotBeReused(t *testing.T) {
	manager, inst, cfg := qwenWarmFixture(t)
	replacement := manager.newInstance(qwen4profile.ModelID, qwen4profile.ModelID+"#1", cfg)
	manager.Register(replacement)
	if err := inst.Spawn(); err == nil {
		t.Fatal("old retained instance still admitted")
	}
	manager.Register(inst)
	if err := inst.Spawn(); err == nil {
		t.Fatal("retired instance resurrected")
	}
	// No child start; registered fresh replacement can pass policy and
	// reach the deliberate missing executable fixture only.
	if err := replacement.Spawn(); err == nil || !strings.Contains(err.Error(), "inspect path") {
		t.Fatalf("replacement policy: %v", err)
	}
}

func TestQwen4LoadedFastPathRejectsStaleEpoch(t *testing.T) {
	_, inst, _ := qwenWarmFixture(t)
	inst.mu.Lock()
	inst.state = "loaded"
	inst.mu.Unlock()
	s := &Scheduler{}
	if err := s.ensureLoaded(inst); err != nil {
		t.Fatal(err)
	}
	inst.mu.Lock()
	inst.workerEpoch++
	inst.mu.Unlock()
	if err := s.ensureLoaded(inst); err == nil {
		t.Fatal("stale loaded epoch accepted")
	}
}

func TestQwen4LoadSuccessAfterConfigChangeKeepsActualResidency(t *testing.T) {
	manager, inst, cfg := qwenWarmFixture(t)
	inst.mu.Lock()
	inst.vramHeld = true
	readPipe, writePipe, err := os.Pipe()
	if err != nil {
		inst.mu.Unlock()
		t.Fatal(err)
	}
	defer readPipe.Close()
	defer writePipe.Close()
	inst.stdin = writePipe
	go func() {
		// Actual disposable pipe, preserving original fixture's transition
		// only after a complete command was written.
		if _, err := bufio.NewReader(readPipe).ReadBytes('\n'); err != nil {
			return
		}
		updated := cfg
		updated.AdapterParams = cloneAdapterParams(cfg.AdapterParams)
		updated.AdapterParams["VLLM_MTP_TOKENS"] = "3"
		manager.config.SetModel(qwen4profile.ModelID, updated)
		inst.pendingMu.Lock()
		ch := inst.pending["_default"]
		inst.pendingMu.Unlock()
		if ch != nil {
			ch <- json.RawMessage(`{"status":"ok"}`)
		}
	}()
	inst.mu.Unlock()
	err = inst.Load("cuda")
	var held qwenResidencyStillHeldError
	if !errors.As(err, &held) {
		t.Fatalf("expected held actual residency: %v", err)
	}
	if inst.State() != "loaded" || !inst.vramHeld {
		t.Fatal("physical residency lost its accounting")
	}
	if err := inst.qwenExecutionAdmission(); err == nil {
		t.Fatal("stale loaded worker admitted")
	}
}

func TestQwen4CondemnRevokesBeforeRemoval(t *testing.T) {
	manager, inst, _ := qwenWarmFixture(t)
	inst.mu.Lock()
	inst.state = "loaded"
	inst.activeJobs = 1
	inst.mu.Unlock()
	result := map[string]any{"removed": 0, "condemned": 0}
	manager.mu.Lock()
	teardown := manager.retireInstanceLocked(inst.ModelID, inst.InstanceID, result)
	manager.mu.Unlock()
	if teardown != nil || result["condemned"] != 1 {
		t.Fatal("active fixture should be condemned without teardown")
	}
	if err := inst.qwenExecutionAdmission(); err == nil {
		t.Fatal("condemned instance still admitted")
	}
	if err := inst.Spawn(); err == nil {
		t.Fatal("condemned worker reusable")
	}
}
func TestQwen4MemoryOnlyUpdateCannotVerifyStaleLiveWorker(t *testing.T) {
	manager, inst, cfg := qwenWarmFixture(t)
	updated := cfg
	updated.MemoryGB = 89
	manager.config.SetModel(inst.ModelID, updated)
	manager.ApplyModelConfig(inst.ModelID, updated)
	if err := verifyModelRuntime(manager.config, manager, inst.ModelID, updated, 1); err == nil {
		t.Fatal("stale live memory verified")
	}
	if inst.memoryGB != 90 {
		t.Fatal("actual old reservation relabeled")
	}
}

func TestQwen4RetiredHolderRemainsReconciledUntilClean(t *testing.T) {
	m, inst, _ := qwenWarmFixture(t)
	if !m.ReserveMemoryFor(inst, inst.memoryGB) {
		t.Fatal("fixture reservation")
	}
	result := map[string]any{"removed": 0, "condemned": 0}
	m.mu.Lock()
	teardown := m.retireInstanceLocked(inst.ModelID, inst.InstanceID, result)
	m.mu.Unlock()
	// The fake process is never signalled. Exercise only the pure retirement/accounting state.
	if teardown == nil || m.Get(inst.InstanceID) != inst || len(m.GetModelInstances(inst.ModelID)) != 0 {
		t.Fatal("retirement removed accounting or left dispatchable")
	}
	if m.ReconcileFromInstances() != 0 || m.usedGB != inst.memoryGB || m.forgetCleanQwenRetirement(inst) {
		t.Fatal("physical holder reclaimed prematurely")
	}
	if m.ReserveMemoryFor(inst, inst.memoryGB) {
		t.Fatal("retired reservation admitted")
	}
	inst.mu.Lock()
	inst.cmd = nil
	inst.state = "stopped"
	inst.mu.Unlock()
	if m.forgetCleanQwenRetirement(inst) {
		t.Fatal("still accounted")
	}
	if m.ReleaseMemoryFor(inst) != inst.memoryGB || m.ReleaseMemoryFor(inst) != 0 || !m.forgetCleanQwenRetirement(inst) || m.Get(inst.InstanceID) != nil {
		t.Fatal("clean accounting retirement failed")
	}
}

func TestQwen4MalformedLoadAndEOFKeepReservation(t *testing.T) {
	m, inst, _ := qwenWarmFixture(t)
	if !m.ReserveMemoryFor(inst, inst.memoryGB) {
		t.Fatal("fixture reservation")
	}
	inst.mu.Lock()
	readPipe, writePipe, err := os.Pipe()
	if err != nil {
		inst.mu.Unlock()
		t.Fatal(err)
	}
	defer readPipe.Close()
	defer writePipe.Close()
	inst.stdin = writePipe
	go func() {
		// Actual disposable pipe, preserving original fixture's transition
		// only after a complete command was written.
		if _, err := bufio.NewReader(readPipe).ReadBytes('\n'); err != nil {
			return
		}
		inst.pendingMu.Lock()
		ch := inst.pending["_default"]
		inst.pendingMu.Unlock()
		ch <- json.RawMessage("{")
	}()
	inst.mu.Unlock()
	var held qwenResidencyStillHeldError
	if err := inst.Load("cuda"); !errors.As(err, &held) {
		t.Fatalf("ambiguous load not held: %v", err)
	}
	if inst.State() != "error" || !inst.qwenLaunched.enginePossible || !inst.vramHeld || m.ReconcileFromInstances() != 0 {
		t.Fatal("ambiguous residency released")
	}
	inst.markSubprocessExited()
	if inst.cmd == nil || !inst.vramHeld || m.usedGB != inst.memoryGB || m.ReconcileFromInstances() != 0 {
		t.Fatal("EOF lost physical handle or budget")
	}
	if err := (&Scheduler{}).ensureLoaded(inst); err == nil {
		t.Fatal("uncertain prior residency admitted")
	}
}

func TestQwen4RootOnlyCleanupCannotCertifyEngineTree(t *testing.T) {
	_, inst, _ := qwenWarmFixture(t)
	launch := inst.qwenLaunched
	cmd := inst.cmd
	reader := inst.readerDone
	if !qwenRootOnlyCleanupConfirmed(nil, nil, nil, false, false) {
		t.Fatal("no worker ever launched")
	}
	if qwenRootOnlyCleanupConfirmed(nil, cmd, reader, true, true) ||
		qwenRootOnlyCleanupConfirmed(launch, cmd, reader, false, true) ||
		qwenRootOnlyCleanupConfirmed(launch, cmd, reader, true, false) ||
		qwenRootOnlyCleanupConfirmed(launch, cmd, make(chan struct{}), true, true) {
		t.Fatal("missing or mismatched root witness accepted")
	}
	if !qwenRootOnlyCleanupConfirmed(launch, cmd, reader, true, true) {
		t.Fatal("known never-loaded root retirement should be safe")
	}
	launch.enginePossible = true
	if qwenRootOnlyCleanupConfirmed(launch, cmd, reader, true, true) ||
		qwenRootOnlyCleanupConfirmed(launch, nil, nil, true, true) {
		t.Fatal("root exit was mistaken for actual engine-tree retirement")
	}
}

func TestQwen4NeverStartedReservationCanRetire(t *testing.T) {
	root, cfg := qwenFixture(t)
	m := NewInstanceManager(&Config{VRAMBudgetGB: 90, Models: map[string]ModelConfig{qwen4profile.ModelID: cfg}}, "", root)
	inst := m.newInstance(qwen4profile.ModelID, qwen4profile.ModelID, cfg)
	m.Register(inst)
	if !m.ReserveMemoryFor(inst, inst.memoryGB) {
		t.Fatal("fixture reserve")
	}
	// No process, no pipe, and no reader. Uses actual cleanup but cannot
	// signal anything; unrelated workers are never swept for Qwen.
	inst.Kill()
	if inst.State() != "stopped" || inst.vramHeld || m.usedGB != 0 {
		t.Fatal("never-started reservation not retired")
	}
}
