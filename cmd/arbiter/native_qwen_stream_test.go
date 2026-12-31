package main

import (
	"bytes"
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func TestNativeQwenStreamExactModelAndBody(t *testing.T) {
	if !requiresNativeQwenStream("llm:qwen4-35b-a3b") ||
		requiresNativeQwenStream("qwen4-35b-a3b") ||
		requiresNativeQwenStream("llm:qwen4-35b-a3b-alias") ||
		requiresNativeQwenStream("llm:qwen3.6-35b") {
		t.Fatal("native streaming model selection changed")
	}
	input := []byte(`{"model":"qwen4-35b-a3b","stream":true,"stream_options":{"include_usage":true},"tools":[{"type":"function","function":{"name":"example","parameters":{"type":"object"}}}],"tool_choice":"auto","reasoning_effort":"high","seed":9007199254740993}`)
	canonical := "/fixture/model/snapshots/frozen"
	got, err := nativeQwenStreamBody(input, canonical)
	if err != nil {
		t.Fatal(err)
	}
	var before, after map[string]json.RawMessage
	if json.Unmarshal(input, &before) != nil || json.Unmarshal(got, &after) != nil {
		t.Fatal("JSON")
	}
	before["model"], _ = json.Marshal(canonical)
	if !reflect.DeepEqual(before, after) {
		t.Fatalf("native request fields changed: %s", got)
	}
	for _, invalid := range []string{`{"stream":false}`, `{"stream":"true"}`, `null`, `[]`, `{}`} {
		if _, err := nativeQwenStreamBody([]byte(invalid), canonical); err == nil {
			t.Fatal("nonstream request admitted")
		}
	}
	if _, err := nativeQwenStreamBody(input, "relative"); err == nil {
		t.Fatal("unbound model admitted")
	}
}

func TestNativeQwenStreamTargetReceipt(t *testing.T) {
	valid := `{"status":"ok","req_id":"fixture","result":{"socket":"/tmp/arbiter-qwen4-example/api.sock","model":"/fixture/model","peer_pid":12345,"peer_start":"98765"}}`
	got, err := decodeNativeQwenTarget(json.RawMessage(valid), "fixture", "/fixture/model")
	if err != nil || got.PeerPID != 12345 || got.PeerStart != "98765" {
		t.Fatalf("valid receipt: %v %v", got, err)
	}
	for _, invalid := range []string{
		strings.Replace(valid, "fixture\"", "other\"", 1),
		strings.Replace(valid, "/fixture/model", "/other/model", 1),
		strings.Replace(valid, "12345", "0", 1),
		strings.Replace(valid, "98765", "0", 1),
		strings.Replace(valid, "/tmp/arbiter-qwen4-example/api.sock", "/tmp/other/api.sock", 1),
		`{"status":"ok","req_id":"fixture","result":{"port":12345,"model":"/fixture/model"}}`,
		`{"status":"error","req_id":"fixture","result":{"socket":"/tmp/arbiter-qwen4-example/api.sock","model":"/fixture/model","peer_pid":12345,"peer_start":"98765"}}`,
	} {
		if _, err := decodeNativeQwenTarget(json.RawMessage(invalid), "fixture", "/fixture/model"); err == nil {
			t.Fatal("unbound worker receipt admitted")
		}
	}
}

func TestNativeQwenStreamForwardsRawDeltas(t *testing.T) {
	payload := "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"thinking\"}}]}\n\n" +
		"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"" +
		strings.Repeat("x", 10000) + "\"}}]}}]}\r\n\r\n" +
		"data: {\"choices\":[{\"index\":0,\"finish_reason\":\"tool_calls\",\"delta\":{}}]}\n\n" +
		"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2}}\n\n" +
		"data: [DONE]\n\n"
	var out bytes.Buffer
	flushes := 0
	err := copyNativeQwenSSE(&out, strings.NewReader(payload), func() error { flushes++; return nil })
	if err != nil || out.String() != payload || flushes < 8 {
		t.Fatalf("native stream altered/failed: length=%d flushes=%d err=%v", out.Len(), flushes, err)
	}
	for _, incomplete := range []string{
		"data: {\"x\":1}\n\n",
		"data: [DONE]\n",
		"data: [DONE]\n\n",
		"data: {\"error\":{\"message\":\"fixture\"}}\n\ndata: [DONE]\n\n",
		"data: {\"choices\":[{\"index\":0,\"delta\":{}}]}\n\ndata: [DONE]\n\n",
		"data: prefix\ndata: [DONE]\n\n",
		"data: " + strings.Repeat("x", 9000) + "data: [DONE]\n\n",
	} {
		out.Reset()
		if err := copyNativeQwenSSE(&out, strings.NewReader(incomplete), func() error { return nil }); err == nil {
			t.Fatal("incomplete or nonterminal event accepted")
		}
		if out.String() != incomplete {
			t.Fatal("synthetic bytes generated")
		}
	}
}

func TestNativeQwenAdmissionKeepsNestedCallerNumbers(t *testing.T) {
	input := []byte(`{"model":"role","stream":true,"who":"fixture","why":"synthetic","seed":9007199254740993,"chat_template_kwargs":{"large":9007199254740995,"think":false},"tools":[{"function":{"parameters":{"maximum":9007199254740997}}}]}`)
	source, stripped, err := extractNativeQwenSource(input)
	if err != nil || source == nil || source.Who != "fixture" || source.Why != "synthetic" {
		t.Fatal("source extraction")
	}
	canonical, err := canonicalizeNativeQwenBody(stripped, nativeQwenStreamModel)
	if err != nil {
		t.Fatal(err)
	}
	enforced, _, err := applyNativeQwenAliasParams(canonical, map[string]any{"chat_template_kwargs": map[string]any{"think": true}})
	if err != nil {
		t.Fatal(err)
	}
	wire, err := nativeQwenStreamBody(enforced, "/fixture/model")
	if err != nil {
		t.Fatal(err)
	}
	got := string(wire)
	for _, v := range []string{"9007199254740993", "9007199254740995", "9007199254740997", `"think":true`, `"model":"/fixture/model"`} {
		if !strings.Contains(got, v) {
			t.Fatalf("caller value lost: %s", v)
		}
	}
	if strings.Contains(got, `"who"`) || strings.Contains(got, `"why"`) {
		t.Fatal("provenance leaked")
	}
}

func TestNativeQwenStreamDefaultToolChoice(t *testing.T) {
	for _, fixture := range []struct{ body, choice string }{
		{`{"stream":true,"tools":[{}]}`, `"auto"`},
		{`{"stream":true,"tools":[{}],"tool_choice":null}`, `"auto"`},
		{`{"stream":true,"tools":[{}],"tool_choice":"none"}`, `"none"`},
		{`{"stream":true,"tools":[]}`, ""},
	} {
		got, err := nativeQwenStreamBody([]byte(fixture.body), "/fixture/model")
		var fields map[string]json.RawMessage
		if err != nil || json.Unmarshal(got, &fields) != nil || string(fields["tool_choice"]) != fixture.choice {
			t.Fatalf("native tool choice mismatch: %s %v", got, err)
		}
	}
}
