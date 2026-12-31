package ninferpeer

import (
	"context"
	"testing"
)

func TestExactEndpoint(t *testing.T) {
	e := Endpoint{Socket: "/tmp/arbiter-ninfer-123/api.sock", PeerPID: 123, PeerStart: "1234", DirectoryDevice: 1, DirectoryInode: 2}
	w := ManagedWitness{WorkerPID: 12, WorkerStart: "1000", Cgroup: "/user.slice/arbiter-ninfer-test.service", CgroupDevice: 3, CgroupInode: 4}
	if err := e.Validate(w); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{"/tmp/arbiter-qwen4-123/api.sock", "/tmp/arbiter-ninfer-abc/api.sock", "/tmp/arbiter-ninfer-1/../arbiter-ninfer-1/api.sock", "/tmp/arbiter-ninfer-1/other.sock"} {
		bad := e
		bad.Socket = path
		if bad.Validate(w) == nil {
			t.Fatal("accepted wrong socket path")
		}
	}
	for _, group := range []string{"/", "/user.slice", "/user.slice/../escape.service", "/x.service\n"} {
		bad := w
		bad.Cgroup = group
		if e.Validate(bad) == nil {
			t.Fatal("accepted wrong managed cgroup path")
		}
	}
	bad := e
	bad.PeerPID = w.WorkerPID
	if bad.Validate(w) == nil {
		t.Fatal("accepted worker as native peer")
	}
	bad = e
	bad.PeerStart = "0123"
	if bad.Validate(w) == nil {
		t.Fatal("accepted invalid epoch")
	}
	bad = e
	bad.DirectoryInode = 0
	if bad.Validate(w) == nil {
		t.Fatal("accepted absent directory identity")
	}
	transport := Transport(e, w)
	if !transport.DisableKeepAlives || !transport.DisableCompression || transport.Proxy != nil {
		t.Fatal("unsafe transport defaults")
	}
	if c, err := transport.DialContext(context.Background(), "tcp", "127.0.0.1:8080"); c != nil || err == nil {
		t.Fatal("accepted TCP fallback")
	}
	if c, err := transport.DialContext(context.Background(), "unix", "ninfer-local:80"); c != nil || err == nil {
		t.Fatal("accepted arbitrary dial mode")
	}
}
