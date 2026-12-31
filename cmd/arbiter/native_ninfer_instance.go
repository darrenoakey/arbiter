package main

import (
	"arbiter/internal/ninferpeer"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"time"
)

func (inst *Instance) nativeNInferStreamTarget(ctx context.Context) (nativeNInferTarget, error) {
	var empty nativeNInferTarget
	if inst == nil || !isNInferModel(inst.ModelID) || inst.isRemote() {
		return empty, errNativeNInferUnavailable
	}
	inst.mu.Lock()
	launch := inst.qwenLaunched
	stdin, reader := inst.stdin, inst.readerDone
	inst.mu.Unlock()
	current := func() (ninferpeer.ManagedWitness, error) {
		inst.mu.Lock()
		defer inst.mu.Unlock()
		var w ninferpeer.ManagedWitness
		if inst.state != "loaded" || !inst.vramHeld || inst.memoryGB != 90 || inst.qwenWorkerCurrentLocked() != nil ||
			launch == nil || inst.qwenLaunched != launch || inst.stdin != stdin || inst.readerDone != reader ||
			launch.managed == nil || inst.manager == nil || inst.manager.qwenLedger == nil {
			return w, errNativeNInferUnavailable
		}
		u := launch.managed
		l := inst.manager.qwenLedger
		l.mu.Lock()
		defer l.mu.Unlock()
		r := l.record
		if r == nil || !qwenRecordValid(*r) || r.Boot != l.boot || r.Phase != "bound" || r.Name != u.name ||
			managedWorkerForUnit(r.Name) != managedNInferWorker || r.MemoryGB != inst.memoryGB ||
			r.Invocation != u.receipt.invocation || r.Cgroup != u.receipt.cgroup || r.MainPID != u.receipt.mainPID ||
			r.MainStart != u.mainStart || r.Device != u.cgroupDevice || r.Inode != u.cgroupInode {
			return w, errNativeNInferUnavailable
		}
		return ninferpeer.ManagedWitness{WorkerPID: r.MainPID, WorkerStart: r.MainStart, Cgroup: r.Cgroup, CgroupDevice: r.Device, CgroupInode: r.Inode}, nil
	}
	expected, err := current()
	if err != nil {
		return empty, err
	}
	reqID := "native-ninfer-stream-peer-" + genID()
	data, err := json.Marshal(map[string]string{"cmd": "get_endpoint", "req_id": reqID})
	if err != nil {
		return empty, err
	}
	ch := make(chan json.RawMessage, 1)
	inst.pendingMu.Lock()
	if _, exists := inst.pending[reqID]; exists {
		inst.pendingMu.Unlock()
		return empty, errNativeNInferUnavailable
	}
	inst.pending[reqID] = ch
	inst.pendingMu.Unlock()
	defer func() {
		inst.pendingMu.Lock()
		if inst.pending[reqID] == ch {
			delete(inst.pending, reqID)
		}
		inst.pendingMu.Unlock()
	}()
	c, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	if _, err = current(); err != nil || c.Err() != nil {
		return empty, errNativeNInferUnavailable
	}
	err = launch.writeQwenRecord(c, stdin, append(data, '\n'))
	inst.noteQwenCommandPoison(launch)
	if err != nil {
		return empty, errNativeNInferUnavailable
	}
	var raw json.RawMessage
	select {
	case raw = <-ch:
	case <-c.Done():
		return empty, errNativeNInferUnavailable
	case <-reader:
		return empty, errNativeNInferUnavailable
	}
	if c.Err() != nil {
		return empty, errNativeNInferUnavailable
	}
	return decodeNativeNInferTarget(raw, reqID, expected, current)
}

func requiresNativeDirectStream(modelID string) bool {
	return requiresNativeQwenStream(modelID) || isNInferModel(modelID)
}

// Track commitment without hiding ResponseController/Flusher capability.
// Do not append an HTTP error to an already-started SSE response.
type nativeCommitWriter struct {
	http.ResponseWriter
	committed bool
}

func (w *nativeCommitWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }
func (w *nativeCommitWriter) WriteHeader(status int) {
	if !w.committed {
		w.committed = true
		w.ResponseWriter.WriteHeader(status)
	}
}
func (w *nativeCommitWriter) Write(p []byte) (int, error) {
	if !w.committed {
		w.WriteHeader(http.StatusOK)
	}
	return w.ResponseWriter.Write(p)
}

// No unbounded terminal response write. Production net/http supports
// ResponseController write deadlines; if a wrapper cannot prove the
// deadline, decline to write rather than block the native owner.
func writeNativeBoundedError(w http.ResponseWriter, r *http.Request, status int, msg string) {
	if r.Context().Err() != nil {
		return
	}
	if err := http.NewResponseController(w).SetWriteDeadline(time.Now().Add(time.Second)); err != nil {
		return
	}
	writeError(w, status, msg)
}
func nativePreflightError(w http.ResponseWriter, r *http.Request, err error) {
	status, msg := http.StatusBadGateway, errNativeNInferUnavailable.Error()
	if errors.Is(err, context.Canceled) {
		status, msg = http.StatusConflict, "NInfer stream cancelled"
	}
	if errors.Is(err, context.DeadlineExceeded) {
		status, msg = http.StatusGatewayTimeout, "NInfer stream timed out"
	}
	writeNativeBoundedError(w, r, status, msg)
}
func serveNativeNInferHandoff(w http.ResponseWriter, r *http.Request, jobCtx context.Context, inst *Instance, body []byte) (err error) {
	tracked := &nativeCommitWriter{ResponseWriter: w}
	ctx, cancel := context.WithCancel(jobCtx)
	defer cancel()
	stop := context.AfterFunc(r.Context(), cancel)
	defer stop()
	defer func() {
		if recover() != nil {
			err = errNativeNInferUnavailable
		}
		if err != nil && !tracked.committed {
			nativePreflightError(tracked, r, err)
		}
	}()
	if ctx.Err() != nil {
		return ctx.Err()
	}
	target, err := inst.nativeNInferStreamTarget(ctx)
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return err
	}
	return proxyNativeNInferStream(tracked, r, ctx, target, body)
}

// This handler owns the exact registered waiter, including cancellation and
// terminal failure before a slot arrives. Always notify an already-racing
// dispatcher, and never unregister a replacement pointer.
func (a *API) waitNativeNInferHandoff(w http.ResponseWriter, r *http.Request, jobID string, h *streamHandoff, body []byte) {
	defer a.scheduler.unregisterNativeWaiter(jobID, h)
	var result error
	defer func() { h.doneCh <- result }()
	terminal := func(t nativeStreamTerminal) {
		result = errNativeNInferUnavailable
		writeNativeBoundedError(w, r, t.status, t.message)
	}
	cancelled := func() {
		result = context.Canceled
		_ = a.store.UpdateState(jobID, "cancelled", WithFinishedAt(nowTS()))
		nativePreflightError(w, r, result)
	}
	timer := time.NewTimer(15 * time.Minute)
	defer timer.Stop()
	select {
	case t := <-h.terminal:
		terminal(t)
		return
	case <-h.ctx.Done():
		select {
		case t := <-h.terminal:
			terminal(t)
		default:
			cancelled()
		}
		return
	case <-r.Context().Done():
		cancelled()
		return
	case <-timer.C:
		result = errNativeQwenQueueTimeout
		_ = a.store.UpdateState(jobID, "failed", WithError("queued >15min waiting for slot"), WithFinishedAt(nowTS()))
		writeNativeBoundedError(w, r, 504, "chat completion timed out waiting for slot")
		return
	case inst := <-h.instCh:
		if h.ctx.Err() != nil || r.Context().Err() != nil {
			cancelled()
			return
		}
		result = serveNativeNInferHandoff(w, r, h.ctx, inst, body)
	}
}
