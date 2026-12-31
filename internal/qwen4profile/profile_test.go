package qwen4profile

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func params(t *testing.T) map[string]string {
	t.Helper()
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	model := filepath.Join(root, Revision)
	if err = os.Mkdir(model, 0700); err != nil {
		t.Fatal(err)
	}
	return map[string]string{
		ProfileKey: Profile, "LLM_BACKEND": "vllm", "LLM_CTX_SIZE": "32768", "VLLM_MODEL": model,
		"VLLM_MODEL_REVISION": Revision, "VLLM_MAX_MODEL_LEN": "32768", "VLLM_MAX_NUM_SEQS": "8",
		"VLLM_MAX_NUM_BATCHED_TOKENS": "8192", "VLLM_KV_CACHE_MEMORY_BYTES": "8589934592",
		"VLLM_GPU_MEMORY_UTILIZATION": "0.65",
	}
}
func TestProfileExactNativeArguments(t *testing.T) {
	p := params(t)
	c, err := Parse(p)
	if err != nil {
		t.Fatal(err)
	}
	if err = c.CheckLocalSnapshot(); err != nil {
		t.Fatal(err)
	}
	args := c.Args()
	for _, flag := range []string{"--model-impl", "--tokenizer-mode", "--language-model-only", "--load-format", "--enable-prefix-caching", "--enable-auto-tool-choice", "--tool-call-parser", "--reasoning-parser", "--kv-cache-memory-bytes", "--max-num-seqs"} {
		if !slices.Contains(args, flag) {
			t.Fatalf("missing %s", flag)
		}
	}
	for _, flag := range []string{"--trust-remote-code", "--speculative-config", "--quantization", "--enforce-eager"} {
		if slices.Contains(args, flag) {
			t.Fatalf("unrequested %s", flag)
		}
	}
	p["VLLM_MTP_TOKENS"] = "3"
	c, err = Parse(p)
	if err != nil {
		t.Fatal(err)
	}
	args = c.Args()
	if !slices.Contains(args, `{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}`) {
		t.Fatal(args)
	}
}
func TestProfileRejectsUnsafeVariants(t *testing.T) {
	for key, value := range map[string]string{
		"VLLM_BIN": "/tmp/evil", "VLLM_EXTRA_ARGS": "--trust-remote-code", "VLLM_MODEL": "RedHatAI/Qwen4", "VLLM_MODEL_REVISION": "main",
		"VLLM_MAX_MODEL_LEN": "32769", "LLM_CTX_SIZE": "1", "VLLM_MAX_NUM_SEQS": "9", "VLLM_MAX_NUM_BATCHED_TOKENS": "32769",
		"VLLM_KV_CACHE_MEMORY_BYTES": "17179869185", "VLLM_GPU_MEMORY_UTILIZATION": "0.66", "VLLM_MTP_TOKENS": "4",
		"VLLM_PROFILE": "qwen4-vision", "VLLM_QUANTIZATION": "awq", "VLLM_READY_TIMEOUT_SEC": "1801", "MAX_JOBS": "2",
	} {
		t.Run(key, func(t *testing.T) {
			p := params(t)
			p[key] = value
			if _, err := Parse(p); err == nil {
				t.Fatalf("accepted %s", key)
			}
		})
	}
}
func TestRuntimeBinaryFixedNonRedirected(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(root, RuntimeDir, "bin", "vllm")
	if _, err = RuntimeBinary(root); err == nil {
		t.Fatal("missing runtime accepted")
	}
	if err = os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path, []byte("synthetic only"), 0700); err != nil {
		t.Fatal(err)
	}
	if got, err := runtimeBinaryLocation(root); err != nil || got != path {
		t.Fatalf("%s %v", got, err)
	}
	if _, err := RuntimeBinary(root); err == nil {
		t.Fatal("unattested tokenizer runtime accepted")
	}
	if err = os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if err = os.Symlink("/bin/sh", path); err != nil {
		t.Fatal(err)
	}
	if _, err = RuntimeBinary(root); err == nil {
		t.Fatal("redirected runtime accepted")
	}
}
func TestRuntimeEnvironmentNoCredentialsOrPlugins(t *testing.T) {
	out := RuntimeEnvironment([]string{"HOME=/home/test", "PATH=/safe", "PYTHONPATH=/bad", "HF_TOKEN=secret", "CUSTOM_SECRET=secret", "VLLM_PLUGINS=bad", "HTTP_PROXY=http://bad", "LD_PRELOAD=/bad", "VLLM_MODEL=/weights"})
	joined := strings.Join(out, " ")
	for _, v := range []string{"PYTHONPATH", "secret", "HTTP_PROXY", "LD_PRELOAD", "VLLM_MODEL=", "VLLM_PLUGINS=bad"} {
		if strings.Contains(joined, v) {
			t.Fatalf("unsafe environment %s", v)
		}
	}
	for _, v := range []string{"HOME=/home/test", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "VLLM_PLUGINS=", "PYTHONNOUSERSITE=1"} {
		if !slices.Contains(out, v) {
			t.Fatal(v)
		}
	}
}

func TestRuntimeEnvironmentBoundsFlashInferJobs(t *testing.T) {
	for _, inherited := range [][]string{
		nil,
		{"PATH=/safe", "MAX_JOBS=48", "MAX_JOBS=1", "MAX_JOBS=", "MAX_JOBS=2"},
	} {
		out := RuntimeEnvironment(inherited)
		var jobs []string
		for _, entry := range out {
			if strings.HasPrefix(entry, "MAX_JOBS=") {
				jobs = append(jobs, entry)
			}
		}
		if !slices.Equal(jobs, []string{"MAX_JOBS=2"}) {
			t.Fatalf("expected exactly one profile-owned compiler limit, got %v", jobs)
		}
	}
}

func TestPinnedTokenizerFileIdentity(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(root, "fixture")
	data := []byte("synthetic pinned bytes")
	sum := sha256.Sum256(data)
	pins := []pinnedFile{{"fixture", hex.EncodeToString(sum[:])}}
	if err := verifyPinnedFiles(root, pins); err == nil {
		t.Fatal("missing file accepted")
	}
	if err := os.WriteFile(file, data, 0600); err != nil {
		t.Fatal(err)
	}
	if err := verifyPinnedFiles(root, pins); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file, []byte("different"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := verifyPinnedFiles(root, pins); err == nil {
		t.Fatal("changed source accepted")
	}
	if err := os.WriteFile(file, data, 0666); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(file, 0666); err != nil {
		t.Fatal(err)
	}
	if err := verifyPinnedFiles(root, pins); err == nil {
		t.Fatal("group writable source accepted")
	}
	if err := os.Remove(file); err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(root, "other")
	if err := os.WriteFile(target, data, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(target, file); err != nil {
		t.Fatal(err)
	}
	if err := verifyPinnedFiles(root, pins); err == nil {
		t.Fatal("redirected source accepted")
	}
}
