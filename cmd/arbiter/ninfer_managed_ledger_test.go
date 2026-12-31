package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestNInferSharedManagedLedger(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "output"), 0755); err != nil {
		t.Fatal(err)
	}
	l, err := openQwenGenerationLedger(root, qwenTestBoot)
	if err != nil {
		t.Fatal(err)
	}
	n, err := newManagedUnitName(managedNInferWorker)
	if err != nil {
		t.Fatal(err)
	}
	q, err := newQwenUnitName()
	if err != nil {
		t.Fatal(err)
	}
	if !validManagedUnitName(n) || validQwenUnitName(n) || managedWorkerForUnit(n) != managedNInferWorker || managedWorkerForUnit(q) != managedQwenWorker {
		t.Fatal("incorrect managed identity")
	}
	if _, err := qwenSystemdArgs(n, filepath.Join(root, managedQwenWorker), root, nil); err == nil {
		t.Fatal("cross backend command")
	}
	if _, err := qwenSystemdArgs(q, filepath.Join(root, managedNInferWorker), root, nil); err == nil {
		t.Fatal("cross backend command")
	}
	if _, err := qwenSystemdArgs(n, filepath.Join(root, managedNInferWorker), root, nil); err != nil {
		t.Fatal(err)
	}
	if err := l.begin(n, 85); err == nil {
		t.Fatal("underbooked NInfer")
	}
	if err := l.begin(n, 90); err != nil {
		t.Fatal(err)
	}
	if err := l.begin(q, 90); err == nil {
		t.Fatal("second native generation admitted")
	}
	l.Close()
	l, err = openQwenGenerationLedger(root, qwenTestBoot)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	held := l.recoverPriorWith(func(qwenGenerationRecord) bool { t.Fatal("pending sent to empty"); return false }, func(r qwenGenerationRecord, _ string, _ *qwenGenerationLedger) bool {
		if r.Name != n || managedWorkerForUnit(r.Name) != managedNInferWorker {
			t.Fatal("wrong native receipt")
		}
		return false
	})
	if held != 90 {
		t.Fatalf("held=%v", held)
	}
	if err := l.retire(q); err == nil {
		t.Fatal("wrong backend retirement")
	}
}
