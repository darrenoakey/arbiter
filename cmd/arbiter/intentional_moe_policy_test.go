package main

import (
	"path/filepath"
	"testing"
)

func intentionalMoEProfileFixture(root string) ModelConfig {
	const id = "intentional-moe-experiment"
	one, pressure, off, on := 1, 1.0, false, true
	return ModelConfig{
		MemoryGB: 6, MaxConcurrent: 1, MaxInstances: &one,
		MaxRuntimeSec: 900, KeepAliveSec: 15, PressureIndex: &pressure,
		ModelPath:  "/mnt/t9/models/smollm2-135m-intentional-moe-12fd25f7",
		WorkerCmd:  []string{filepath.Join(root, "venvs", "routing-decide", "bin", "python"), "-m", "arbiter.worker_main", id},
		Placements: []string{LocalHost}, RemoteEnabled: &off, NoRemoteSpill: &on,
	}
}

func TestIntentionalMoEFixedProfile(t *testing.T) {
	const id = "intentional-moe-experiment"
	root := t.TempDir()
	cfg := intentionalMoEProfileFixture(root)
	on := true
	if err := validateModelWorkerPolicy(root, id, cfg, true); err != nil {
		t.Fatal(err)
	}
	if err := validateJobModelCompatibility(id, id); err != nil {
		t.Fatal(err)
	}
	if JobTypeToModel[id] != id {
		t.Fatal("wrong job mapping")
	}
	for _, other := range []string{"mini-agi", id + "-other"} {
		if validateJobModelCompatibility(id, other) == nil {
			t.Fatal("wrong model accepted")
		}
		if validateJobModelCompatibility(other, id) == nil {
			t.Fatal("wrong job accepted")
		}
	}
	bad := cfg
	bad.MemoryGB = 8
	if validateModelWorkerPolicy(root, id, bad, true) == nil {
		t.Fatal("wrong cap accepted")
	}
	bad = cfg
	bad.MaxConcurrent = 2
	if validateModelWorkerPolicy(root, id, bad, true) == nil {
		t.Fatal("concurrent run accepted")
	}
	bad = cfg
	bad.RemoteEnabled = &on
	if validateModelWorkerPolicy(root, id, bad, true) == nil {
		t.Fatal("remote enabled accepted")
	}
	bad = cfg
	bad.AdapterParams = map[string]string{"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
	if validateModelWorkerPolicy(root, id, bad, true) == nil {
		t.Fatal("extra adapter setting accepted")
	}
}
