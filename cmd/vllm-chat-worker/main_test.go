package main

import (
	"net/http"
	"reflect"
	"strings"
	"testing"
)

func TestAppendVllmTuningUsesStructuredArgumentBoundaries(t *testing.T) {
	t.Setenv("VLLM_MAX_MODEL_LEN", "32768")
	t.Setenv("VLLM_QUANTIZATION", "awq")
	t.Setenv("VLLM_DTYPE", "bfloat16")
	t.Setenv("VLLM_TENSOR_PARALLEL_SIZE", "2")
	t.Setenv("VLLM_GPU_MEMORY_UTILIZATION", "0.9")
	t.Setenv("VLLM_MAX_NUM_SEQS", "16")
	t.Setenv("VLLM_EXTRA_ARGS", "--max-num-batched-tokens 32768 --enforce-eager")
	want := []string{
		"serve", "model", "--max-model-len", "32768", "--quantization", "awq",
		"--dtype", "bfloat16", "--tensor-parallel-size", "2",
		"--gpu-memory-utilization", "0.9", "--max-num-seqs", "16",
		"--max-num-batched-tokens", "32768", "--enforce-eager",
	}
	if got := appendVllmTuning([]string{"serve", "model"}); !reflect.DeepEqual(got, want) {
		t.Fatalf("structured arguments = %#v, want %#v", got, want)
	}
}

func TestPortResponseExactModelAndRequestIdentity(t *testing.T) {
	const model = "/models/pinned-revision"
	got := portResponse("request-unique", 12345, model)
	if got.Status != "ok" || got.ReqID != "request-unique" {
		t.Fatalf("bad identity: %+v", got)
	}
	if string(got.Result) != "{\"model\":\"/models/pinned-revision\",\"port\":12345}" {
		t.Fatalf("bad port model: %s", got.Result)
	}
}

func TestNativeModelListExactIdentity(t *testing.T) {
	const model = "/models/pinned-revision"
	if err := checkNativeModelList(200, strings.NewReader(`{"data":[{"id":"/models/pinned-revision"}]}`), model); err != nil {
		t.Fatal(err)
	}
	for _, body := range []string{`{"data":[{"id":"wrong"}]}`, `{"data":[{"id":"/models/pinned-revision"},{"id":"extra"}]}`, `{}`, "bad"} {
		if err := checkNativeModelList(200, strings.NewReader(body), model); err == nil {
			t.Fatal("wrong model list accepted")
		}
	}
}

func TestHealthRedirectRefused(t *testing.T) {
	req, err := http.NewRequest("GET", "https://example.invalid/", nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := refuseHealthRedirect(req, nil); got != http.ErrUseLastResponse {
		t.Fatalf("redirect accepted: %v", got)
	}
}
