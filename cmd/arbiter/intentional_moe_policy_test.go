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

// Regression: actual Instance.Spawn obtains this retained policy input, not
// a synthetic full profile constructed by the test. No worker is launched.
func TestIntentionalMoERegisteredExecutionProfile(t *testing.T) {
	const id = "intentional-moe-experiment"
	root := t.TempDir()
	profile := intentionalMoEProfileFixture(root)
	config := &Config{Models: map[string]ModelConfig{id: profile}, VRAMBudgetGB: 90}
	manager := NewInstanceManager(config, "python3", root)
	inst := manager.newInstance(id, id+"#0", profile)
	selected := func() (ModelConfig, error) {
		inst.mu.Lock()
		defer inst.mu.Unlock()
		return inst.workerExecutionConfigLocked()
	}
	if _, err := selected(); err == nil {
		t.Fatal("unregistered instance accepted")
	}
	manager.Register(inst)
	full, err := selected()
	if err != nil {
		t.Fatal(err)
	}
	if err := validateModelWorkerPolicy(root, id, full, true); err != nil {
		t.Fatalf("actual execution policy rejected registered full profile: %v", err)
	}
	bad := profile
	bad.MemoryGB = 8
	config.SetModel(id, bad)
	if _, err := selected(); err == nil {
		t.Fatal("mismatched registered memory accepted")
	}
	zero := 0
	disabled := profile
	disabled.MaxInstances = &zero
	config.SetModel(id, disabled)
	if _, err := selected(); err == nil {
		t.Fatal("disabled profile accepted")
	}
	result := manager.ScaleModel(id, 0, disabled)
	if result["removed"] != 1 {
		t.Fatalf("unexpected retirement: %v", result)
	}
	config.SetModel(id, profile)
	manager.Register(inst)
	if _, err := selected(); err == nil {
		t.Fatal("retired instance re-admitted")
	}
	if manager.ReserveMemoryFor(inst, 6) {
		t.Fatal("retired instance reserved memory")
	}
}
