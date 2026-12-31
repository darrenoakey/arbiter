//go:build linux

package ninferpeer

import (
	"strings"
	"testing"
)

func TestParseNativeProcessEpoch(t *testing.T) {
	fields := []string{"S", "12"}
	for len(fields) < 19 {
		fields = append(fields, "0")
	}
	fields = append(fields, "12345")
	stat := func() string { return "123 (native process) name) " + strings.Join(fields, " ") }
	start, parent, err := parseIdentity(123, stat())
	if err != nil || start != "12345" || parent != 12 {
		t.Fatal("actual stat field order")
	}
	for _, state := range []string{"Z", "X", "x", ""} {
		fields[0] = state
		if _, _, err := parseIdentity(123, stat()); err == nil {
			t.Fatal("accepted exited or invalid epoch")
		}
	}
	fields[0] = "S"
	fields[19] = "0123"
	if _, _, err := parseIdentity(123, stat()); err == nil {
		t.Fatal("accepted noncanonical birth")
	}
}

func TestInvalidGenerationFailsBeforeKernelDial(t *testing.T) {
	e := Endpoint{Socket: "/tmp/arbiter-ninfer-123/api.sock", PeerPID: 123, PeerStart: "1234", DirectoryInode: 2}
	w := ManagedWitness{WorkerPID: 123, WorkerStart: "1234", Cgroup: "/user.slice/test.service", CgroupInode: 4}
	if err := Verify(e, w); err == nil {
		t.Fatal("accepted self as direct child")
	}
}
