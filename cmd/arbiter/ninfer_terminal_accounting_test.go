package main

import (
	"arbiter/internal/ninferprofile"
	"context"
	"encoding/json"
	"errors"
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"
)

func TestNativeTerminalWaiterActualLoadRefusal(t *testing.T) {
	root := t.TempDir()
	store, e := NewStore(filepath.Join(root, "test.db"))
	if e != nil {
		t.Fatal(e)
	}
	defer store.Close()
	cfg := &Config{VRAMBudgetGB: 90}
	logger := NewEventLogger(filepath.Join(root, "logs"))
	defer logger.Close()
	m := NewInstanceManager(cfg, "", root)
	s := NewScheduler(cfg, store, m, logger, root)
	a := &API{scheduler: s, store: store}
	job, e := store.CreateJob(ninferprofile.ModelID, "chat-completion-stream", json.RawMessage("{}"), 1)
	if e != nil {
		t.Fatal(e)
	}
	h := s.RegisterStreamHandoff(job.ID)
	// Unregistered local instance => source policy rejects before any
	// executable, GPU, worker, or process probe.
	inst := NewInstance(ninferprofile.ModelID, "synthetic", 8, 90, "", root)
	rec := newNativeDeadlineRecorder()
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	done := make(chan struct{})
	go func() { defer close(done); a.waitNativeNInferHandoff(rec, req, job.ID, h, nil) }()
	s.dispatchJobToInstance(job, inst, 0)
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("terminal failed to notify waiter")
	}
	if rec.Code != 503 {
		t.Fatalf("status=%d", rec.Code)
	}
	j, e := store.GetJob(job.ID)
	if e != nil || j.State != "failed" {
		t.Fatalf("state=%v err=%v", j.State, e)
	}
	if s.nativeHandoffCurrent(job.ID, h) {
		t.Fatal("terminal waiter retained")
	}
}
func TestNativeTerminalExactCancelBeforeAndAfterHandoff(t *testing.T) {
	root := t.TempDir()
	store, e := NewStore(filepath.Join(root, "test.db"))
	if e != nil {
		t.Fatal(e)
	}
	defer store.Close()
	s := &Scheduler{streamHandoffs: make(map[string]*streamHandoff)}
	a := &API{scheduler: s, store: store}
	for _, after := range []bool{false, true} {
		job, e := store.CreateJob(ninferprofile.ModelID, "chat-completion-stream", json.RawMessage("{}"), 1)
		if e != nil {
			t.Fatal(e)
		}
		h := s.RegisterStreamHandoff(job.ID)
		if after {
			h.instCh <- nil
		}
		if !s.cancelNativeStream(job.ID) {
			t.Fatal("cancel not signalled")
		}
		rec := newNativeDeadlineRecorder()
		req := httptest.NewRequest("POST", "/", nil)
		a.waitNativeNInferHandoff(rec, req, job.ID, h, nil)
		if rec.Code != 409 {
			t.Fatalf("cancel status=%d", rec.Code)
		}
		j, e := store.GetJob(job.ID)
		if e != nil || j.State != "cancelled" {
			t.Fatalf("cancel state=%v err=%v", j.State, e)
		}
	}
	// Cancellation after ownership reaches serving code: no endpoint call.
	c, cancel := context.WithCancel(context.Background())
	cancel()
	rec := newNativeDeadlineRecorder()
	if e := serveNativeNInferHandoff(rec, httptest.NewRequest("POST", "/", nil), c, nil, nil); !errors.Is(e, context.Canceled) || rec.Code != 409 {
		t.Fatalf("post-handoff cancellation %d %v", rec.Code, e)
	}
}
func TestNativeManagedStaleLaunchCannotReleaseCharge(t *testing.T) {
	root := t.TempDir()
	cfg := &Config{VRAMBudgetGB: 90}
	m := NewInstanceManager(cfg, "", root)
	inst := NewInstance(ninferprofile.ModelID, "synthetic", 8, 90, "", root)
	m.Register(inst)
	if !m.ReserveMemoryFor(inst, 90) {
		t.Fatal("reserve")
	}
	// Deliberately incomplete retained launch; no cmd or process is
	// installed, so neither revalidation nor teardown probes/signals one.
	inst.mu.Lock()
	inst.state = "unloaded"
	launch := &qwenWorkerLaunch{managed: &qwenManagedUnit{name: "arbiter-ninfer-00112233445566778899aabbccddeeff.service"}}
	inst.qwenLaunched = launch
	inst.mu.Unlock()
	var held qwenResidencyStillHeldError
	if e := inst.Load("cuda"); !errors.As(e, &held) {
		t.Fatalf("stale launch not held: %v", e)
	}
	if m.ReleaseMemoryFor(inst) != 0 || m.ReconcileFromInstances() != 0 || m.usedGB != 90 {
		t.Fatal("released managed charge")
	}
	inst.Kill()
	if !inst.vramHeld || inst.qwenLaunched != launch || m.usedGB != 90 {
		t.Fatal("failed retirement released charge")
	}
}

// Recorder explicitly models the standard server's write-deadline
// capability. No real socket or process is needed.
type nativeDeadlineRecorder struct {
	*httptest.ResponseRecorder
	deadline time.Time
}

func newNativeDeadlineRecorder() *nativeDeadlineRecorder {
	return &nativeDeadlineRecorder{ResponseRecorder: httptest.NewRecorder()}
}
func (w *nativeDeadlineRecorder) SetWriteDeadline(t time.Time) error { w.deadline = t; return nil }

func TestNativeBoundedTerminalErrorPreservesStatusAndDeadline(t *testing.T) {
	for _, status := range []int{503, 504, 409} {
		r := httptest.NewRequest("POST", "/", nil)
		w := newNativeDeadlineRecorder()
		before := time.Now()
		writeNativeBoundedError(w, r, status, "synthetic terminal")
		if w.Code != status || w.deadline.Before(before) || w.deadline.After(time.Now().Add(time.Second)) {
			t.Fatalf("status/deadline %d %v", w.Code, w.deadline)
		}
	}
	// No deadline capability means no potentially blocking response.
	w := httptest.NewRecorder()
	writeNativeBoundedError(w, httptest.NewRequest("POST", "/", nil), 503, "synthetic")
	if w.Body.Len() != 0 {
		t.Fatal("unbounded error body")
	}
}

func TestNativeTerminalReconcilerRetainsExactSlot(t *testing.T) {
	root := t.TempDir()
	store, e := NewStore(filepath.Join(root, "test.db"))
	if e != nil {
		t.Fatal(e)
	}
	defer store.Close()
	cfg := &Config{VRAMBudgetGB: 90}
	logger := NewEventLogger(filepath.Join(root, "logs"))
	defer logger.Close()
	m := NewInstanceManager(cfg, "", root)
	s := NewScheduler(cfg, store, m, logger, root)
	inst := NewInstance(ninferprofile.ModelID, "synthetic", 8, 90, "", root)
	m.Register(inst)
	if !m.ReserveMemoryFor(inst, 90) {
		t.Fatal("reserve")
	}
	job, e := store.CreateJob(ninferprofile.ModelID, "chat-completion-stream", json.RawMessage("{}"), 1)
	if e != nil {
		t.Fatal(e)
	}
	if !s.markInFlight(job.ID, inst, 0.125, false) {
		t.Fatal("slot")
	}
	if e = store.UpdateState(job.ID, "failed", WithFinishedAt(nowTS())); e != nil {
		t.Fatal(e)
	}
	if s.reconcileInFlight() != 0 || inst.ActiveJobs() != 1 || m.usedGB != 90 {
		t.Fatal("terminal database row released native owner")
	}
	if _, ok := s.releaseInFlightOwned(job.ID, true); ok {
		t.Fatal("reconciliation bypass")
	}
	// Synthetic owner return; no inference or physical process was started.
	s.releaseDispatchSlot(job, inst)
	if inst.ActiveJobs() != 0 || m.usedGB != 90 {
		t.Fatal("exact owner slot release affected VRAM")
	}
}

// The original Qwen test models a clean legacy root-only retirement
// with no engine dispatch. An actual managed unit is not equivalent to
// that synthetic state, even with the exact same stopped/nil cmd labels.
func TestQwen4StoppedManagedOrEngineReceiptStillBlocksRelease(t *testing.T) {
	for _, mode := range []string{"managed", "enginePossible"} {
		t.Run(mode, func(t *testing.T) {
			m, inst, _ := qwenWarmFixture(t)
			if !m.ReserveMemoryFor(inst, inst.memoryGB) {
				t.Fatal("reserve")
			}
			inst.mu.Lock()
			inst.cmd = nil
			inst.state = "stopped"
			inst.qwenRegistration = qwenRetired
			if mode == "managed" {
				inst.qwenLaunched.managed = &qwenManagedUnit{name: "arbiter-qwen4-00112233445566778899aabbccddeeff.service"}
			} else {
				inst.qwenLaunched.enginePossible = true
			}
			inst.mu.Unlock()
			if m.ReleaseMemoryFor(inst) != 0 || !inst.vramHeld || m.ReconcileFromInstances() != 0 || m.usedGB != inst.memoryGB {
				t.Fatal("stopped label released unresolved receipt")
			}
		})
	}
}
