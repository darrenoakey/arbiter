//go:build linux

package main

import (
	"arbiter/internal/ninferpeer"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
)

func TestNativeNInferCredentialPinsExactPrivateFile(t *testing.T) {
	dir, err := os.MkdirTemp("/tmp", "arbiter-ninfer-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(dir) // only synthetic test-owned temporary directory
	info, err := os.Lstat(dir)
	if err != nil {
		t.Fatal(err)
	}
	st := info.Sys().(*syscall.Stat_t)
	e := ninferpeer.Endpoint{Socket: filepath.Join(dir, "api.sock"), PeerPID: 101, PeerStart: "100", DirectoryDevice: uint64(st.Dev), DirectoryInode: st.Ino}
	w := ninferpeer.ManagedWitness{WorkerPID: 100, WorkerStart: "99", Cgroup: "/test.service", CgroupDevice: 1, CgroupInode: 2}
	key := strings.Repeat("a", 64)
	p := filepath.Join(dir, "credential")
	if err = os.WriteFile(p, []byte(key), 0600); err != nil {
		t.Fatal(err)
	}
	if got, err := readNativeNInferCredential(e, w); err != nil || got != key {
		t.Fatal("exact private credential rejected")
	}
	bad := e
	bad.DirectoryInode++
	if _, err := readNativeNInferCredential(bad, w); err == nil {
		t.Fatal("accepted unknown directory inode")
	}
	if err = os.Chmod(p, 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := readNativeNInferCredential(e, w); err == nil {
		t.Fatal("accepted non-private credential")
	}
	if err = os.Remove(p); err != nil {
		t.Fatal(err)
	}
	q := filepath.Join(dir, "other")
	if err = os.WriteFile(q, []byte(key), 0600); err != nil {
		t.Fatal(err)
	}
	if err = os.Symlink(q, p); err != nil {
		t.Fatal(err)
	}
	if _, err := readNativeNInferCredential(e, w); err == nil {
		t.Fatal("accepted symlink credential")
	}
}
