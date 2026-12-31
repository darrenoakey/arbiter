package qwen4peer

import (
	"context"
	"testing"
)

func fixture() Endpoint {
	return Endpoint{Socket: "/tmp/arbiter-qwen4-fixture/api.sock", Model: "/models/fixture", PeerPID: 123, PeerStart: "456"}
}
func TestEndpointRejectsNoncanonicalRoute(t *testing.T) {
	e := fixture()
	if err := e.Validate(); err != nil {
		t.Fatal(err)
	}
	for _, socket := range []string{"/tmp/other/api.sock", "/tmp/arbiter-qwen4-fixture/../api.sock", "/tmp/arbiter-qwen4-fixture/other.sock", "/tmp/arbiter-qwen4-fixture/\x00api.sock", "/tmp/arbiter-qwen4-fixture/nested/api.sock"} {
		bad := e
		bad.Socket = socket
		if bad.Validate() == nil {
			t.Fatal("unexpected socket accepted")
		}
	}
	for _, epoch := range []string{"0", "0456", "-1", "", "+456"} {
		bad := e
		bad.PeerStart = epoch
		if bad.Validate() == nil {
			t.Fatal("unexpected epoch accepted")
		}
	}
	transport := Transport(e)
	if !transport.DisableKeepAlives || !transport.DisableCompression || transport.Proxy != nil {
		t.Fatal("unexpected transport settings")
	}
	if conn, err := transport.DialContext(context.Background(), "tcp", "example.invalid:80"); err == nil || conn != nil {
		t.Fatal("alternate virtual host accepted")
	}
}
