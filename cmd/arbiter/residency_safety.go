package main

import (
	"os/exec"
	"time"
)

// A stale PID or repeated state string cannot authorize worker teardown.
// The exact cmd and epoch survive only for the same process attempt;
// state and phase timestamp must still match at the final transition.
type workerSafetyWitness struct {
	epoch      uint64
	cmd        *exec.Cmd
	state      string
	lastActive time.Time
}

func (inst *Instance) workerWitnessLocked() workerSafetyWitness {
	return workerSafetyWitness{inst.workerEpoch, inst.cmd, inst.state, inst.lastActive}
}
func (inst *Instance) workerWitness() workerSafetyWitness {
	inst.mu.Lock()
	defer inst.mu.Unlock()
	return inst.workerWitnessLocked()
}
func (inst *Instance) matchesWorkerLocked(w workerSafetyWitness) bool {
	return inst.workerEpoch == w.epoch && inst.cmd == w.cmd && inst.state == w.state
}

type safetyReason uint8

const (
	safetyInferenceTimeout safetyReason = iota + 1
	safetyHealthError
	safetyHealthLoading
	safetyGPUIdle
	safetyEmergencyGuardian
	safetyServiceShutdown
)

func (r safetyReason) String() string {
	switch r {
	case safetyInferenceTimeout:
		return "inference_timeout"
	case safetyHealthError:
		return "health_error_reset"
	case safetyHealthLoading:
		return "health_loading_stuck"
	case safetyGPUIdle:
		return "gpu_idle_watchdog"
	case safetyEmergencyGuardian:
		return "emergency_guardian"
	case safetyServiceShutdown:
		return "admin_service_shutdown"
	default:
		return ""
	}
}

// The observation and phase-specific predicate are rechecked while the
// same teardown guard excludes Spawn and both worker/pending locks hold
// the actual state. A generic reason string is never override authority.
func (inst *Instance) killObserved(w workerSafetyWitness, reason safetyReason, preflight func() bool, guard func() bool) bool {
	if reason.String() == "" || reason == safetyServiceShutdown || guard == nil {
		return false
	}
	inst.teardownMu.Lock()
	defer inst.teardownMu.Unlock()
	if preflight != nil && !preflight() {
		return false
	}
	return inst.killGuardedUnderTeardown(reason, func() bool {
		return inst.safetyPermitLocked(w, reason, guard)
	})
}

// Pure final predicate; caller holds instance, pending and output guards.
func (inst *Instance) safetyPermitLocked(w workerSafetyWitness, reason safetyReason, guard func() bool) bool {
	return reason.String() != "" && guard != nil && inst.matchesWorkerLocked(w) && guard()
}
