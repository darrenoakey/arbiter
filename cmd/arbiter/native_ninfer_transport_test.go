package main

import (
	"arbiter/internal/ninferpeer"
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"testing"
)

func TestNativeNInferBodyNoLoss(t *testing.T) {
	body := []byte(`{"model":"llm:qwen4-35b-a3b-ninfer","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"fixture"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"const":9007199254740993}}}],"tool_choice":"required"}`)
	got, err := nativeNInferStreamBody(body)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"model":"qwen4-35b-a3b-ninfer"`, `"include_usage":true`, `9007199254740993`, `"tool_choice":"required"`} {
		if !strings.Contains(string(got), want) {
			t.Fatal("native request lost field", want)
		}
	}
	for _, bad := range []string{`{"stream":false}`, `{"stream":true,"stream":true}`, `{"stream":true,"MODEL":"other"}`, `{"stream":true,"Stream":true}`, `{"stream":true}{}`} {
		if _, err = nativeNInferStreamBody([]byte(bad)); err == nil {
			t.Fatal("accepted ambiguous stream body", bad)
		}
	}
}

func TestNativeNInferReceiptRequiresActualAuthority(t *testing.T) {
	e := ninferpeer.Endpoint{Socket: "/tmp/arbiter-ninfer-123/api.sock", PeerPID: 101, PeerStart: "100", DirectoryDevice: 1, DirectoryInode: 2}
	expected := ninferpeer.ManagedWitness{WorkerPID: 100, WorkerStart: "99", Cgroup: "/test.service", CgroupDevice: 1, CgroupInode: 2}
	raw, _ := json.Marshal(map[string]any{"status": "ok", "req_id": "id", "result": map[string]any{"endpoint": e, "worker": expected, "model": "qwen4-35b-a3b-ninfer"}})
	if _, err := decodeNativeNInferTarget(raw, "id", expected, nil); err == nil {
		t.Fatal("worker receipt accepted without manager authority")
	}
	changed := expected
	changed.CgroupInode++
	if _, err := decodeNativeNInferTarget(raw, "id", expected, func() (ninferpeer.ManagedWitness, error) { return changed, nil }); err == nil {
		t.Fatal("accepted replaced managed generation")
	}
	if c, err := (nativeNInferTarget{}).dial(context.Background(), "tcp", "127.0.0.1:8080"); c != nil || err == nil {
		t.Fatal("unexpected TCP fallback")
	}
}

func TestNativeNInferPinnedEventShapePreserved(t *testing.T) {
	// Source-native shape: role/content, tool start & argument delta, finish,
	// usage-only choices:[], [DONE]. Synthetic values; no model request.
	body := "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}],\"usage\":null}\n\n" +
		"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_fixture\",\"function\":{\"name\":\"f\"}}]},\"finish_reason\":null}]}\n\n" +
		"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{}\"}}]},\"finish_reason\":null}]}\n\n" +
		"data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n" +
		"data: {\"choices\":[],\"usage\":{\"total_tokens\":7}}\n\n" +
		"data: [DONE]\n\n"
	var copied bytes.Buffer
	if err := copyNativeQwenSSE(&copied, strings.NewReader(body), func() error { return nil }); err != nil || copied.String() != body {
		t.Fatal("native SSE was not preserved exactly", err)
	}
	copied.Reset()
	if err := copyNativeQwenSSE(&copied, strings.NewReader(strings.TrimSuffix(body, "data: [DONE]\n\n")), func() error { return nil }); err == nil {
		t.Fatal("truncated stream treated as complete")
	}
}
