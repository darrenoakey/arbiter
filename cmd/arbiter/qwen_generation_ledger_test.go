package main

import (
	"fmt"
	"os"

	"path/filepath"
	"testing"
)

const qwenTestBoot = "00112233-4455-6677-8899-aabbccddeeff"

func TestQwen4DurableGenerationSurvivesRestart(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "output"), 0755); err != nil {
		t.Fatal(err)
	}
	l, err := openQwenGenerationLedger(root, qwenTestBoot)
	if err != nil {
		t.Fatal(err)
	}
	name, err := newQwenUnitName()
	if err != nil {
		t.Fatal(err)
	}
	if err = l.begin(name, 90); err != nil {
		t.Fatal(err)
	}
	if second, e := openQwenGenerationLedger(root, qwenTestBoot); e == nil {
		second.Close()
		t.Fatal("duplicate live generation owner")
	}
	if err = l.begin(name, 90); err == nil {
		t.Fatal("duplicate pending admission")
	}
	l.Close()
	l, err = openQwenGenerationLedger(root, qwenTestBoot)
	if err != nil {
		t.Fatal(err)
	}
	if l.record == nil || l.record.Name != name || l.record.Phase != "pending" || l.record.MemoryGB != 90 {
		t.Fatal("pending record lost")
	}
	if held := l.recoverPriorWith(func(qwenGenerationRecord) bool { t.Fatal("pending sent to empty recovery"); return false },
		func(r qwenGenerationRecord, _ string, _ *qwenGenerationLedger) bool {
			if r.Phase != "pending" || r.Name != name {
				t.Fatal("wrong pending owner")
			}
			return false
		}); held != 90 || l.record == nil {
		t.Fatal("unconfirmed pending owner erased")
	}

	// This test never asks the real systemd recovery to inspect a unit.
	// Reboot identity differs; all prior physical processes are gone.
	l.Close()
	l, err = openQwenGenerationLedger(root, "10112233-4455-6677-8899-aabbccddeeff")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	if held := l.recoverPrior(); held != 0 || l.record != nil {
		t.Fatal("old boot was not retired")
	}
	if err = l.begin(name, 85); err != nil {
		t.Fatal("post-reboot admission", err)
	}
	if err = l.retire("wrong"); err == nil {
		t.Fatal("wrong generation cleared")
	}
	if err = l.retire(name); err != nil {
		t.Fatal(err)
	}
}
func TestQwen4UnresolvedGenerationIsAudited(t *testing.T) {
	m := NewInstanceManager(&Config{VRAMBudgetGB: 90}, "", t.TempDir())
	m.qwenRecoveryHeldGB = 85
	m.usedGB = 85
	if freed := m.ReconcileFromInstances(); freed != 0 || m.usedGB != 85 {
		t.Fatal("reconcile erased retired prior generation")
	}
	if m.ReserveMemory(10) {
		t.Fatal("reserved across unresolved prior physical budget")
	}
	if !m.ReserveMemory(5) {
		t.Fatal("independent headroom unnecessarily blocked")
	}
}

func TestQwen4DurableEmptyReceiptSurvivesCrash(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "output"), 0755); err != nil {
		t.Fatal(err)
	}
	l, err := openQwenGenerationLedger(root, qwenTestBoot)
	if err != nil {
		t.Fatal(err)
	}
	name, err := newQwenUnitName()
	if err != nil {
		t.Fatal(err)
	}
	if err = l.begin(name, 85); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(root)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	uid := os.Geteuid()
	u := &qwenManagedUnit{name: name, receipt: qwenUnitReceipt{name, "00112233445566778899aabbccddeeff", fmt.Sprintf("/user.slice/user-%d.slice/user@%d.service/app.slice/%s", uid, uid, name), 42}, mainStart: "12345", dir: f}
	// Only ledger transitions, not real unit/cgroup tests or process
	// actions. Actual kernel empty proof is required by production caller.
	if err = l.bind(u); err != nil {
		t.Fatal(err)
	}
	u.cgroupDevice = l.record.Device
	u.cgroupInode = l.record.Inode
	if held := l.recoverPriorWith(func(qwenGenerationRecord) bool { t.Fatal("bound sent to empty recovery"); return false },
		func(r qwenGenerationRecord, _ string, _ *qwenGenerationLedger) bool {
			if r.Phase != "bound" || r.Name != name {
				t.Fatal("wrong bound owner")
			}
			return false
		}); held != 85 || l.record == nil {
		t.Fatal("unconfirmed bound owner erased")
	}

	if u.durableEmptyMatches() {
		t.Fatal("bound record inferred as durable empty")
	}
	if err = l.markEmpty(u); err != nil {
		t.Fatal(err)
	}
	if !u.durableEmptyMatches() {
		t.Fatal("fsynced exact empty receipt not recognized")
	}
	u.cgroupInode++
	if u.durableEmptyMatches() {
		t.Fatal("receipt admitted another cgroup inode")
	}
	u.cgroupInode--
	u.receipt.invocation = "00112233445566778899aabbccddeefe"
	if u.durableEmptyMatches() {
		t.Fatal("receipt admitted another invocation")
	}
	l.Close()
	l, err = openQwenGenerationLedger(root, qwenTestBoot)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	if l.record == nil || l.record.Phase != "empty" {
		t.Fatal("durable proof missing")
	}
	// Same boot must not discard the durable empty receipt until exact
	// manager cleanup has been confirmed. A failed/missing manager proof
	// leaves the charge unchanged and never calls bound/pending recovery.
	noLive := func(qwenGenerationRecord, string, *qwenGenerationLedger) bool {
		t.Fatal("empty generation sent to live recovery")
		return false
	}
	if held := l.recoverPriorWith(func(r qwenGenerationRecord) bool { return false }, noLive); held != 85 || l.record == nil {
		t.Fatal("unconfirmed manager cleanup erased empty owner")
	}
	exact := *l.record
	if held := l.recoverPriorWith(func(r qwenGenerationRecord) bool {
		if r != exact || r.Phase != "empty" {
			t.Fatal("wrong generation offered for cleanup")
		}
		return true
	}, noLive); held != 0 || l.record != nil {
		t.Fatal("confirmed exact empty generation still holds budget")
	}

}
