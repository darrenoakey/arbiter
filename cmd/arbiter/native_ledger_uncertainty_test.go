package main

import (
	"arbiter/internal/qwen4profile"
	"os"
	"path/filepath"
	"testing"
)

func TestNativeUnstartedLedgerUncertaintyRetainsCharge(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "output"), 0755); err != nil {
		t.Fatal(err)
	}
	l, err := openQwenGenerationLedger(root, qwenTestBoot)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	m := NewInstanceManager(&Config{VRAMBudgetGB: 90}, "", root)
	m.qwenLedger = l
	inst := NewInstance(qwen4profile.ModelID, "synthetic-native", 1, 90, "", root)
	m.Register(inst)
	if !m.ReserveMemoryFor(inst, 90) {
		t.Fatal("reservation failed")
	}
	name, err := newQwenUnitName()
	if err != nil {
		t.Fatal(err)
	}
	// Nonregular destination triggers rename failure after in-memory
	// admission has become uncertain. No process is started by this fixture.
	target := filepath.Join(l.path, "generation.json")
	if err := os.Mkdir(target, 0700); err != nil {
		t.Fatal(err)
	}
	owns, err := l.beginAdmission(name, 90)
	if !owns || err == nil || l.record == nil || l.record.Name != name {
		t.Fatal("uncertain own record not retained")
	}
	inst.mu.Lock()
	inst.qwenUnstarted = name
	inst.state = "error"
	inst.mu.Unlock()
	if err := inst.Spawn(); err == nil {
		t.Fatal("pending attempt respawned")
	}
	if freed := m.ReleaseMemoryFor(inst); freed != 0 {
		t.Fatal("uncertain admission released")
	}
	if m.ReconcileFromInstances() != 0 || m.usedGB != 90 {
		t.Fatal("reconcile lost reservation")
	}
	inst.teardownMu.Lock()
	done := inst.killGuardedUnderTeardown(0, nil)
	inst.teardownMu.Unlock()
	if done || !inst.vramHeld || m.usedGB != 90 || inst.qwenUnstarted != name {
		t.Fatal("failed durable retirement released charge")
	}
	if err := os.Remove(target); err != nil {
		t.Fatal(err)
	} // fixture-only repair
	inst.teardownMu.Lock()
	done = inst.killGuardedUnderTeardown(0, nil)
	inst.teardownMu.Unlock()
	if !done || inst.vramHeld || m.usedGB != 0 || inst.qwenUnstarted != "" || l.record != nil {
		t.Fatal("exact no-start durable retirement not accounted")
	}
}
func TestNativeUnstartedCannotRetireAnotherOwner(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "output"), 0755); err != nil {
		t.Fatal(err)
	}
	l, err := openQwenGenerationLedger(root, qwenTestBoot)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	n, _ := newQwenUnitName()
	other, _ := newQwenUnitName()
	if owns, err := l.beginAdmission(n, 90); !owns || err != nil {
		t.Fatal("expected owner", err)
	}
	if owns, err := l.beginAdmission(other, 90); owns || err == nil {
		t.Fatal("other inherited uncertain authority")
	}
	if err := l.retireUnstarted(other); err == nil || l.record.Name != n {
		t.Fatal("incorrect retirement")
	}
}
