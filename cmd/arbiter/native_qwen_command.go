package main

import (
	"context"
	"errors"
	"io"
	"os"
	"time"
)

const maxNativeQwenCommandBytes = 9 << 20 // worker Scanner hard cap is 10 MiB
const maxNativeQwenRequestBytes = 9 << 20

var errNativeQwenOversize = errors.New("native Qwen request exceeds supported size")
var errNativeQwenCommandPoisoned = errors.New("native Qwen command stream requires accounted teardown")

// A poisoned stream cannot be repaired by more NDJSON. Publish the error
// for this exact launch only, preserving its actual reservation; the
// existing health watchdog waits for active work and accounted teardown.
func (inst *Instance) noteQwenCommandPoison(launch *qwenWorkerLaunch) {
	if launch == nil || !launch.writePoisoned.Load() {
		return
	}
	inst.mu.Lock()
	defer inst.mu.Unlock()
	if inst.qwenLaunched != launch || inst.workerEpoch != launch.epoch ||
		inst.cmd != launch.cmd || inst.readerDone != launch.readerDone {
		return
	}
	if inst.state == "loaded" || inst.state == "unloaded" || inst.state == "loading" {
		inst.state = "error"
	}
}

// Every Qwen command uses this per-generation gate. A large nonstream
// NDJSON record must never be interleaved with a short endpoint query.
// A truncated record permanently poisons this launch. Only the existing
// accounted teardown path may retire it; never send a second record to repair it.
func (l *qwenWorkerLaunch) writeQwenRecord(ctx context.Context, stdin io.Writer, data []byte) error {
	if len(data) > maxNativeQwenCommandBytes {
		return errNativeQwenOversize
	}
	if l != nil && l.writePoisoned.Load() {
		return errNativeQwenCommandPoisoned
	}
	if l == nil || l.writeGate == nil || len(data) == 0 {
		return errors.New("native Qwen command stream unavailable")
	}
	file, ok := stdin.(*os.File)
	if !ok {
		return errors.New("native Qwen command pipe unavailable")
	}
	bounded, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	select {
	case l.writeGate <- struct{}{}:
		defer func() { <-l.writeGate }()
	case <-bounded.Done():
		return bounded.Err()
	}
	if err := bounded.Err(); err != nil {
		return err
	}
	if l.writePoisoned.Load() {
		return errNativeQwenCommandPoisoned
	}
	deadline, _ := bounded.Deadline()
	if err := file.SetWriteDeadline(deadline); err != nil {
		return err // no bytes written
	}
	n, err := file.Write(data)
	if resetErr := file.SetWriteDeadline(time.Time{}); resetErr != nil {
		l.writePoisoned.Store(true)
		if err == nil {
			err = resetErr
		}
	}
	if n != len(data) {
		if n > 0 {
			l.writePoisoned.Store(true)
		}
		if err == nil {
			err = io.ErrShortWrite
		}
	}
	if l.writePoisoned.Load() {
		return errors.Join(errNativeQwenCommandPoisoned, err)
	}
	return err
}
