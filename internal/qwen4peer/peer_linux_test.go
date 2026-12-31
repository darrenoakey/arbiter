//go:build linux

package qwen4peer

import (
	"context"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestKernelStatParsing(t *testing.T) {
	fields := []string{"S", "12"}
	for len(fields) < 19 {
		fields = append(fields, "0")
	}
	fields = append(fields, "456")
	stat := "123 (name with ) parentheses) " + strings.Join(fields, " ")
	start, parent, err := parseIdentity(123, stat)
	if err != nil || start != "456" || parent != 12 {
		t.Fatalf("wrong epoch or parent: %q %d %v", start, parent, err)
	}
	if _, _, err = parseIdentity(124, stat); err == nil {
		t.Fatal("wrong pid accepted")
	}
	fields[0] = "Z"
	if _, _, err = parseIdentity(123, "123 (name) "+strings.Join(fields, " ")); err == nil {
		t.Fatal("zombie accepted")
	}
}

// Pure disposable socket fixture: no model, provider, external traffic or
// real worker is used. Connection credentials must be verified before data.
func TestConnectedPeerAndParentFixture(t *testing.T) {
	dir, err := os.MkdirTemp("/tmp", "arbiter-qwen4-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.Remove(dir)
	socket := filepath.Join(dir, "api.sock")
	listener, err := net.ListenUnix("unix", &net.UnixAddr{Name: socket, Net: "unix"})
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	pid := os.Getpid()
	epoch, err := ProcessStart(pid)
	if err != nil {
		t.Fatal(err)
	}
	parent := os.Getppid()
	parentEpoch, err := ProcessStart(parent)
	if err != nil {
		t.Fatal(err)
	}
	endpoint := Endpoint{Socket: socket, Model: "/models/fixture", PeerPID: pid, PeerStart: epoch}
	if err = VerifyChild(endpoint, parent, parentEpoch); err != nil {
		t.Fatal(err)
	}
	if VerifyChild(endpoint, parent, "1") == nil {
		t.Fatal("wrong parent epoch accepted")
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	conn, err := DialContext(ctx, endpoint)
	if err != nil {
		t.Fatal(err)
	}
	conn.Close()
	// The path and UID are unchanged, but the connected peer PID must
	// still match; an expected different live process is refused.
	wrong := endpoint
	wrong.PeerPID = parent
	wrong.PeerStart = parentEpoch
	if conn, err = DialContext(ctx, wrong); err == nil || conn != nil {
		t.Fatal("wrong connected peer accepted")
	}
}
