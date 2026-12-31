package main

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

// All tests below operate on isolated in-memory instance state. The
// synthetic cmd is NEVER started, killed, or probed; beginUnload is the
// actual transition used by Unload, tested before any process action.
func residencyFixture(t *testing.T) (*InstanceManager, *Instance) {
	t.Helper()
	m := NewInstanceManager(&Config{VRAMBudgetGB: 90}, "", t.TempDir())
	inst := &Instance{ModelID: "qwen-" + t.Name(), InstanceID: "qwen#0-" + t.Name(), state: "loaded", memoryGB: 60,
		lastActive: time.Now().Add(-time.Hour), loadedAt: time.Now().Add(-time.Hour),
		cmd: &exec.Cmd{Process: &os.Process{Pid: 2147483647}}}
	m.Register(inst)
	if !m.ReserveMemoryFor(inst, 60) {
		t.Fatal("fixture accounted memory")
	}
	return m, inst
}

func TestResidencyCapacityAndUnlock(t *testing.T) {
	m, inst := residencyFixture(t)
	if !m.ClaimVRAMForStarvedModel("larger", 80, time.Minute) {
		t.Fatal("fixture claim")
	}
	st, err := m.LockResidentModel(inst.ModelID)
	if err != nil || !st.Locked || !st.Resident || st.InstanceID != inst.InstanceID {
		t.Fatalf("lock: %+v %v", st, err)
	}
	if st2, err := m.LockResidentModel(inst.ModelID); err != nil || st2.InstanceID != st.InstanceID {
		t.Fatalf("duplicate lock: %+v %v", st2, err)
	}
	if m.ReclaimableIdleGB("") != 0 {
		t.Fatal("locked residency advertised as reclaimable")
	}
	if holder, _ := m.VRAMClaimHolder(); holder != "" {
		t.Fatal("impossible old claim retained")
	}
	if m.ClaimVRAMForStarvedModel("larger", 31, time.Minute) {
		t.Fatal("impossible challenger withheld leftover capacity")
	}
	if !m.reserveMemoryForModel("small", 20) || m.reserveMemoryForModel("large", 11) {
		t.Fatal("leftover memory accounting")
	}
	if err := inst.beginUnload(); !errors.Is(err, errResidencyLocked) {
		t.Fatalf("normal unload %v", err)
	}
	if m.FreeGBFor("") != 10 {
		t.Fatalf("lock altered real accounting: %v", m.FreeGBFor(""))
	}
	// Test the actual manager's guard predicate without invoking any
	// destructive lifecycle method even if the guard regresses.
	if !m.hasResidencyLock(inst.ModelID) || !m.anyResidencyLock() {
		t.Fatal("manager cannot see the lock for mutation admission")
	}
	m.UnlockResidentModel(inst.ModelID)
	if m.ReclaimableIdleGB("") != 60 {
		t.Fatal("unlocked memory not reclaimable")
	}
	if err := inst.beginUnload(); err != nil {
		t.Fatalf("unlock blocked normal eviction: %v", err)
	}
}
func TestResidencyLockUnloadAtomic(t *testing.T) {
	for range 30 {
		m, inst := residencyFixture(t)
		var wg sync.WaitGroup
		wg.Add(2)
		var st ResidencyStatus
		var lockErr, unloadErr error
		start := make(chan struct{})
		go func() { defer wg.Done(); <-start; st, lockErr = m.LockResidentModel(inst.ModelID) }()
		go func() { defer wg.Done(); <-start; unloadErr = inst.beginUnload() }()
		close(start)
		wg.Wait()
		if (lockErr == nil) == (unloadErr == nil) {
			t.Fatalf("both/neither transitions won: lock %+v %v unload %v", st, lockErr, unloadErr)
		}
		if lockErr == nil && !st.Resident {
			t.Fatal("lock returned nonresident success")
		}
	}
}
func TestResidencyHardSafetyReportsLoss(t *testing.T) {
	m, inst := residencyFixture(t)
	if _, err := m.LockResidentModel(inst.ModelID); err != nil {
		t.Fatal(err)
	}
	if err := inst.beginHardUnload(inst.workerWitness()); err != nil {
		t.Fatal(err)
	}
	st := m.ResidencyStatus(inst.ModelID)
	if !st.Locked || st.Resident || st.LostReason != "hard_vram_pressure" {
		t.Fatalf("status %+v", st)
	}
	if _, err := m.LockResidentModel(inst.ModelID); err == nil {
		t.Fatal("lost lock silently reused")
	}
	m.UnlockResidentModel(inst.ModelID)
	if m.ResidencyStatus(inst.ModelID).Locked {
		t.Fatal("broken lock not cleared")
	}
}
func TestResidencyProcessExitReportsLoss(t *testing.T) {
	m, inst := residencyFixture(t)
	if _, err := m.LockResidentModel(inst.ModelID); err != nil {
		t.Fatal(err)
	}
	// Existing actual exit transition only mutates state and accounting;
	// no process actions. Synthetic stdin/cmd are cleared but not killed.
	inst.markSubprocessExited()
	st := m.ResidencyStatus(inst.ModelID)
	if !st.Locked || st.Resident || st.LostReason != "worker_process_exit" {
		t.Fatalf("status %+v", st)
	}
	if m.FreeGB() != 90 {
		t.Fatalf("broken lock retained phantom reservation: %v", m.FreeGB())
	}
}
func TestResidencyLocalRoute(t *testing.T) {
	m, inst := residencyFixture(t)
	cfg := m.config
	cfg.Models = map[string]ModelConfig{inst.ModelID: {}}
	a := &API{mgr: m, config: cfg}
	req := func(method, remote, origin string) *httptest.ResponseRecorder {
		r := httptest.NewRequest(method, "http://localhost/residency", nil)
		r.RemoteAddr = remote
		r.SetPathValue("model_id", inst.ModelID)
		if origin != "" {
			r.Header.Set("Origin", origin)
		}
		w := httptest.NewRecorder()
		a.residency(w, r)
		return w
	}
	if w := req(http.MethodPut, "192.0.2.1:123", ""); w.Code != 403 {
		t.Fatalf("nonlocal %d", w.Code)
	}
	if w := req(http.MethodPut, "127.0.0.1:123", "https://example.invalid"); w.Code != 403 {
		t.Fatalf("browser origin %d", w.Code)
	}
	if w := req(http.MethodPut, "127.0.0.1:123", ""); w.Code != 200 {
		t.Fatalf("local lock %d %s", w.Code, w.Body)
	}
	if w := req(http.MethodGet, "[::1]:123", ""); w.Code != 200 {
		t.Fatalf("local status %d", w.Code)
	}
	if w := req(http.MethodDelete, "127.0.0.1:123", ""); w.Code != 200 {
		t.Fatalf("local unlock %d", w.Code)
	}
}

func TestResidencySafetyWitnessRejectsStaleWorkerAndRequest(t *testing.T) {
	m, inst := residencyFixture(t)
	if _, err := m.LockResidentModel(inst.ModelID); err != nil {
		t.Fatal(err)
	}
	witness := inst.workerWitness()
	ch := make(chan json.RawMessage, 1)
	inst.mu.Lock()
	inst.pendingMu.Lock()
	inst.outputMu.Lock()
	if inst.pending == nil {
		inst.pending = make(map[string]chan json.RawMessage)
	}
	inst.pending["job"] = ch
	guard := func() bool { return inst.state == "loaded" && inst.pending["job"] == ch }
	if !inst.safetyPermitLocked(witness, safetyInferenceTimeout, guard) {
		t.Fatal("exact current pending request refused")
	}
	delete(inst.pending, "job")
	if inst.safetyPermitLocked(witness, safetyInferenceTimeout, guard) {
		t.Fatal("completed request authorized kill")
	}
	inst.pending["job"] = make(chan json.RawMessage, 1)
	if inst.safetyPermitLocked(witness, safetyInferenceTimeout, guard) {
		t.Fatal("reused job id authorized kill")
	}
	inst.workerEpoch++
	if inst.safetyPermitLocked(witness, safetyHealthError, func() bool { return true }) {
		t.Fatal("stale worker epoch authorized kill")
	}
	inst.outputMu.Unlock()
	inst.pendingMu.Unlock()
	inst.mu.Unlock()
	if err := inst.beginHardUnload(witness); err == nil {
		t.Fatal("stale hard pressure victim admitted")
	}
	if st := m.ResidencyStatus(inst.ModelID); !st.Resident || st.LostReason != "" {
		t.Fatalf("stale proof broke lock: %+v", st)
	}
}

func TestResidencyWatchdogAttemptCAS(t *testing.T) {
	store, err := NewStore(filepath.Join(t.TempDir(), "watchdog.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	j, err := store.CreateJobWithRequestedModel("test", "test", json.RawMessage("{}"), 0, "")
	if err != nil {
		t.Fatal(err)
	}
	if err = store.UpdateState(j.ID, "running", WithStartedAt(1)); err != nil {
		t.Fatal(err)
	}
	if err = store.UpdateState(j.ID, "queued", WithClearStartedAt()); err != nil {
		t.Fatal(err)
	}
	if err = store.UpdateState(j.ID, "running", WithStartedAt(2)); err != nil {
		t.Fatal(err)
	}
	if changed, err := store.FailRunningAttempt(j.ID, 1, "stale", 3); err != nil || changed {
		t.Fatalf("stale attempt changed=%v err=%v", changed, err)
	}
	if changed, err := store.FailRunningAttempt(j.ID, 2, "current", 4); err != nil || !changed {
		t.Fatalf("current attempt changed=%v err=%v", changed, err)
	}
}
