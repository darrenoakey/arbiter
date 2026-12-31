package ninferprofile

import (
	"strings"
	"testing"
)

// Deliberately synthetic fixed test-only credential; never used for a launch.
const fakeCredential = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

func TestFixedProfile(t *testing.T) {
	got, err := RenderConfig("/tmp/arbiter-ninfer-123456789/api.sock", fakeCredential)
	if err != nil {
		t.Fatal(err)
	}
	want := `[model]
path = "/mnt/t9/models/qwen4-35b-a3b-ninfer-c2c71ee1/qwen4_35b_a3b.ninfer"
vision = false

[engine]
max_context = 32768
max_concurrency = 8
kv_dtype = "fp8"
linear_state_dtype = "fp32"
ple_placement = "auto"
context_capacity = "8GiB"
memory_headroom = "1GiB"
prefill_chunk = 4096
cuda_graph = true

[speculative]
backend = "dflash2"
draft_tokens = 7
proposal_head = "optimized"

[context_cache]
prefix_reuse = true
host_capacity = "0B"

[server]
host = "127.0.0.1"
port = 8080
unix_socket = "/tmp/arbiter-ninfer-123456789/api.sock"
model_id = "qwen4-35b-a3b-ninfer"
api_key = "` + fakeCredential + `"
cors = false

[logging]
request_jsonl = ""
`
	if string(got) != want {
		t.Fatal("NInfer profile differs from fixed qualification configuration")
	}
}

func TestRejectInvalidGenerationInputs(t *testing.T) {
	for _, c := range []struct {
		socket string
		key    string
	}{
		{"", fakeCredential}, {"relative/api.sock", fakeCredential},
		{"/tmp/arbiter-ninfer-/api.sock", fakeCredential},
		{"/tmp/arbiter-ninfer-x/api.sock", fakeCredential},
		{"/tmp/arbiter-qwen4-123/api.sock", fakeCredential},
		{"/tmp/arbiter-ninfer-123/../arbiter-ninfer-123/api.sock", fakeCredential},
		{"/tmp/arbiter-ninfer-123/wrong.sock", fakeCredential},
		{"/tmp/arbiter-ninfer-" + strings.Repeat("1", 100) + "/api.sock", fakeCredential},
		{"/tmp/arbiter-ninfer-123/api.sock", ""}, {"/tmp/arbiter-ninfer-123/api.sock", strings.ToUpper(fakeCredential)},
		{"/tmp/arbiter-ninfer-123/api.sock", strings.Repeat("x", 64)},
		{"/tmp/arbiter-ninfer-123/api.sock", fakeCredential[:62] + "\n\""},
	} {
		got, err := RenderConfig(c.socket, c.key)
		if err == nil || got != nil {
			t.Fatal("accepted invalid generation input")
		}
		if c.key != "" && strings.Contains(err.Error(), c.key) {
			t.Fatal("credential appeared in error")
		}
	}
}

func TestNativeDiscovery(t *testing.T) {
	valid := `{"object":"list","data":[{"id":"qwen4-35b-a3b-ninfer","object":"model","created":1760000000,"owned_by":"ninfer","max_model_len":32768}]}`
	if err := ValidateDiscovery([]byte(valid)); err != nil {
		t.Fatal(err)
	}
	for _, body := range []string{
		"", "null", "{}",
		strings.Replace(valid, "qwen4-35b-a3b-ninfer", "llm:qwen4-35b-a3b", 1),
		strings.Replace(valid, "32768", "65536", 1),
		strings.Replace(valid, "\"ninfer\"", "\"vllm\"", 1),
		strings.Replace(valid, "1760000000", "0", 1),
		strings.Replace(valid, "\"object\":\"list\"", "\"object\":\"error\"", 1),
		valid + "{}",
		strings.Replace(valid, `"id":`, `"ID":`, 1),
		strings.Replace(valid, `"id":`, `"id":"wrong","id":`, 1),
		strings.Replace(valid, `"id":`, `"ID":"wrong","id":`, 1),
		strings.Replace(valid, `"object":"list"`, `"object":"list","object":"list"`, 1),
		strings.Replace(valid, `"max_model_len":`, `"MAX_MODEL_LEN":`, 1),
		strings.Replace(valid, `"created":`, `"created":0,"created":`, 1),
		valid + strings.Repeat(" ", MaxDiscoveryBytes),
		`{"object":"list","data":[]}`,
		`{"object":"list","data":[{},{}]}`,
		strings.Replace(valid, "\"created\":1760000000", "\"other\":1760000000", 1),
	} {
		if err := ValidateDiscovery([]byte(body)); err == nil {
			t.Fatal("accepted non-native discovery metadata")
		}
	}
}
