package main

import (
	"bufio"
	"context"
	"errors"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

func TestNativeQwenCommandSerialRecords(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	defer w.Close()
	l := &qwenWorkerLaunch{writeGate: make(chan struct{}, 1)}
	large := strings.Repeat("x", 65536) + "\n"
	short := "{\"cmd\":\"get_port\"}\n"
	errs := make(chan error, 2)
	go func() { errs <- l.writeQwenRecord(context.Background(), w, []byte(large)) }()
	go func() { errs <- l.writeQwenRecord(context.Background(), w, []byte(short)) }()
	rd := bufio.NewReader(r)
	a, e1 := rd.ReadString('\n')
	b, e2 := rd.ReadString('\n')
	if e1 != nil || e2 != nil || !((a == large && b == short) || (a == short && b == large)) {
		t.Fatal("interleaved worker records")
	}
	if <-errs != nil || <-errs != nil {
		t.Fatal("command delivery failed")
	}
	l.writeGate <- struct{}{}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if l.writeQwenRecord(ctx, w, []byte(short)) == nil {
		t.Fatal("cancelled command admitted")
	}
	<-l.writeGate
	l.writePoisoned.Store(true)
	if l.writeQwenRecord(context.Background(), w, []byte(short)) == nil {
		t.Fatal("poisoned stream admitted")
	}
}

func TestNativeQwenPoisonExactLaunchKeepsReservation(t *testing.T) {
	_, inst, _ := qwenWarmFixture(t)
	inst.mu.Lock()
	inst.state = "loaded"
	inst.vramHeld = true
	launch := inst.qwenLaunched
	inst.mu.Unlock()
	launch.writePoisoned.Store(true)
	inst.noteQwenCommandPoison(&qwenWorkerLaunch{})
	if inst.State() != "loaded" {
		t.Fatal("stale launch marked current error")
	}
	inst.noteQwenCommandPoison(launch)
	if inst.State() != "error" || !inst.vramHeld || inst.qwenLaunched != launch {
		t.Fatal("exact poison did not retain accounted error")
	}
	inst.mu.Lock()
	inst.state = "unloading"
	inst.workerEpoch++
	inst.mu.Unlock()
	inst.noteQwenCommandPoison(launch)
	if inst.State() != "unloading" {
		t.Fatal("stale poison changed teardown")
	}
}

func TestNativeQwenOversizeBeforePipeAndDispatch(t *testing.T) {
	l := &qwenWorkerLaunch{writeGate: make(chan struct{}, 1)}
	oversize := make([]byte, maxNativeQwenCommandBytes+1)
	if !errors.Is(l.writeQwenRecord(context.Background(), nil, oversize), errNativeQwenOversize) || l.writePoisoned.Load() {
		t.Fatal("oversize poisoned or reached pipe")
	}
	// No scheduler or store exists: either ingress must deliver 413 before
	// work creation. Known oversized shared length need not be read.
	a := &API{}
	w := httptest.NewRecorder()
	r := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader("{}"))
	r.ContentLength = 101 << 20
	a.chatCompletion(w, r)
	if w.Code != 413 {
		t.Fatalf("chat ceiling: %d", w.Code)
	}
	w = httptest.NewRecorder()
	a.chatCompletionStreamRequested(w, r, nativeQwenStreamModel, oversize, "fixture", nil)
	if w.Code != 413 {
		t.Fatalf("stream ceiling: %d", w.Code)
	}
	if _, err := nativeQwenStreamBody(oversize, "/fixture/model"); !errors.Is(err, errNativeQwenOversize) {
		t.Fatal("oversize rewrite")
	}
}
