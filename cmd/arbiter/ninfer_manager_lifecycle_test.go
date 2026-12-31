package main

import (
	"arbiter/internal/ninferprofile"
	"context"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestNativeOwnedPipesAbortClosesBothEnds(t *testing.T) {
	cmd := exec.Command("/not-executed")
	p, e := newNativeOwnedPipes(cmd)
	if e != nil {
		t.Fatal(e)
	}
	files := append(p.children, p.stdin, p.stdout, p.stderr)
	p.closeBeforeStart()
	for _, f := range files {
		if _, err := f.Stat(); err == nil {
			t.Fatal("descriptor retained")
		}
	}
}
func TestNInferExactManagerProfile(t *testing.T) {
	root := t.TempDir()
	one := 1
	cfg := ModelConfig{WorkerCmd: []string{filepath.Join(root, "ninfer-chat-worker")}, ModelPath: ninferprofile.CheckpointPath, MemoryGB: 90, MaxConcurrent: 8, MaxInstances: &one}
	if err := validateModelWorkerPolicy(root, ninferprofile.ModelID, cfg, true); err != nil {
		t.Fatal(err)
	}
	cfg.MemoryGB = 89
	if err := validateModelWorkerPolicy(root, ninferprofile.ModelID, cfg, true); err == nil {
		t.Fatal("underbooking")
	}
	cfg.MemoryGB = 90
	cfg.WorkerCmd = []string{filepath.Join(root, "vllm-chat-worker")}
	if err := validateModelWorkerPolicy(root, ninferprofile.ModelID, cfg, true); err == nil {
		t.Fatal("wrong backend")
	}
	cfg.WorkerCmd = []string{filepath.Join(root, "ninfer-chat-worker")}
	if err := validateModelWorkerPolicy(root, "llm:other", cfg, true); err == nil {
		t.Fatal("cross backend")
	}
	if validateLLMAliases(map[string]string{"local-test": ninferprofile.ModelID}, map[string]ModelConfig{ninferprofile.ModelID: cfg}) == nil {
		t.Fatal("alias")
	}
	inst := NewInstance(ninferprofile.ModelID, "synthetic", 8, 90, "", root)
	if _, err := inst.nativeNInferStreamTarget(context.Background()); err == nil {
		t.Fatal("unowned endpoint")
	}
	if _, err := inst.GetPort(); err == nil {
		t.Fatal("TCP fallback")
	}
	if err := inst.Cancel(); err == nil {
		t.Fatal("generic cancel")
	}
}
func TestNInferJobCancellationIsExact(t *testing.T) {
	s := &Scheduler{streamHandoffs: make(map[string]*streamHandoff)}
	a := s.RegisterStreamHandoff("a")
	b := s.RegisterStreamHandoff("b")
	if !s.cancelNativeStream("a") || a.ctx.Err() == nil || b.ctx.Err() != nil {
		t.Fatal("wrong job cancellation")
	}
	s.UnregisterStreamHandoff("a")
	s.UnregisterStreamHandoff("b")
	if s.cancelNativeStream("a") {
		t.Fatal("retired job")
	}
}
