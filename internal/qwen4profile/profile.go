// Package qwen4profile contains the closed Spark Qwen4 text-only launch
// contract. No model code, remote model, generic flags, or runtime path
// can be selected through adapter parameters.
package qwen4profile

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
)

const ModelID = "llm:qwen4-35b-a3b"
const Profile = "qwen4-text"
const Revision = "6d56278d78dcb541dbf2ed125ac9b60ce92d5b08"

// The immutable successor contains the reviewed vLLM upstream native tokenizer
// merge 6874bfb4e0a7afbf19d3dccd6d8f34c15277c7b9, backported to 0.36.0.
const RuntimeDir = ".venv-vllm-qwen4-0.36-native-6874bfb4"
const ProfileKey = "VLLM_PROFILE"

type Config struct {
	Model                               string
	Context, Seqs, Batch, MTP, ReadySec int64
	KVBytes                             int64
	GPUFraction                         string
}

// Parse is also run in the worker, never trusting the config boundary alone.
func Parse(params map[string]string) (Config, error) {
	var c Config
	allowed := map[string]bool{
		ProfileKey: true, "LLM_BACKEND": true, "LLM_CTX_SIZE": true, "VLLM_MODEL": true,
		"VLLM_MODEL_REVISION": true, "VLLM_MAX_MODEL_LEN": true, "VLLM_MAX_NUM_SEQS": true,
		"VLLM_MAX_NUM_BATCHED_TOKENS": true, "VLLM_KV_CACHE_MEMORY_BYTES": true,
		"VLLM_GPU_MEMORY_UTILIZATION": true, "VLLM_MTP_TOKENS": true, "VLLM_READY_TIMEOUT_SEC": true,
	}
	for k := range params {
		if !allowed[k] {
			return c, fmt.Errorf("Qwen4 profile setting %q is not allowed", k)
		}
	}
	if params[ProfileKey] != Profile || params["LLM_BACKEND"] != "vllm" || params["VLLM_MODEL_REVISION"] != Revision {
		return c, fmt.Errorf("Qwen4 requires exact native text profile, vLLM backend and pinned checkpoint revision")
	}
	c.Model = params["VLLM_MODEL"]
	if !filepath.IsAbs(c.Model) || filepath.Clean(c.Model) != c.Model || filepath.Base(c.Model) != Revision || strings.ContainsAny(c.Model, "\x00\r\n") {
		return c, fmt.Errorf("Qwen4 requires an absolute canonical pinned local snapshot directory")
	}
	parse := func(key string, min, max int64) (int64, error) {
		text := params[key]
		n, err := strconv.ParseInt(text, 10, 64)
		if err != nil || strconv.FormatInt(n, 10) != text || n < min || n > max {
			return 0, fmt.Errorf("%s requires canonical integer in [%d,%d]", key, min, max)
		}
		return n, nil
	}
	var err error
	if c.Context, err = parse("VLLM_MAX_MODEL_LEN", 2048, 32768); err != nil {
		return c, err
	}
	if params["LLM_CTX_SIZE"] != strconv.FormatInt(c.Context, 10) {
		return c, fmt.Errorf("LLM_CTX_SIZE must match Qwen4 model context")
	}
	if c.Seqs, err = parse("VLLM_MAX_NUM_SEQS", 1, 8); err != nil {
		return c, err
	}
	if c.Batch, err = parse("VLLM_MAX_NUM_BATCHED_TOKENS", 512, 32768); err != nil {
		return c, err
	}
	if c.KVBytes, err = parse("VLLM_KV_CACHE_MEMORY_BYTES", 8<<30, 16<<30); err != nil {
		return c, err
	}
	c.GPUFraction = params["VLLM_GPU_MEMORY_UTILIZATION"]
	f, err := strconv.ParseFloat(c.GPUFraction, 64)
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) || f < 0.1 || f > 0.65 || strconv.FormatFloat(f, 'f', -1, 64) != c.GPUFraction {
		return c, fmt.Errorf("Qwen4 GPU fraction must be canonical decimal 0.1..0.65")
	}
	if v, ok := params["VLLM_MTP_TOKENS"]; ok {
		if v != "0" && v != "3" {
			return c, fmt.Errorf("only native MTP 0 or 3 is supported")
		}
		if v == "3" {
			c.MTP = 3
		}
	}
	c.ReadySec = 900
	if _, ok := params["VLLM_READY_TIMEOUT_SEC"]; ok {
		if c.ReadySec, err = parse("VLLM_READY_TIMEOUT_SEC", 1, 1800); err != nil {
			return c, err
		}
	}
	return c, nil
}

// CheckLocalSnapshot validates location, not provenance. The owner must
// separately verify every checkpoint file against the approved revision.
func (c Config) CheckLocalSnapshot() error {
	resolved, err := filepath.EvalSymlinks(c.Model)
	if err != nil || resolved != c.Model {
		return fmt.Errorf("Qwen4 snapshot root must resolve to its canonical directory")
	}
	info, err := os.Lstat(c.Model)
	if err != nil || !info.IsDir() || !ownerControlled(info) {
		return fmt.Errorf("Qwen4 local snapshot root must be an owner-controlled directory")
	}
	return nil
}

type pinnedFile struct{ path, sha string }

// These bytes are the exact independently reviewed upstream backport (not
// model-provided executable code). Whole-wheel provenance, native CPU parity,
// and driver compatibility remain separate release admission requirements.
var nativeTokenizerSourcePins = []pinnedFile{
	{"lib/python3.12/site-packages/vllm/tokenizers/registry.py", "6e8cc72163eb82ec7aba7d99907e0fd6e594300c3fb17ecbb51d7945ce50ac99"},
	{"lib/python3.12/site-packages/vllm/config/model.py", "99c82c066295c033ae6bdd0f3f780613f22766f095f345657e67d30faadb96cb"},
	{"lib/python3.12/site-packages/vllm/tokenizers/qwen4.py", "77fa6f82c4625e8e4645afbb75010041702ed3c4885dce40462e42dbb69a58d8"},
	{"lib/python3.12/site-packages/vllm/tokenizers/qwen4_encoding.py", "4688e39da1991ae0fa941c44a4c9cc03dd8e58fca34e2405f8e3ebb42d231be6"},
	{"lib/python3.12/site-packages/vllm/renderers/qwen4.py", "8339cd4926e53da414f9ffa7de714e9d49a2f8c1a80f69003cb3e26d3e4b4081"},
}

var nativeTokenizerDataPins = []pinnedFile{
	{"tiktoken.model", "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"},
	{"tokenizer_config.json", "90841467a63592b448395e4ca4b1284a1d1acf8c1f8ca128a0b4772a02fbbb2c"},
	{"processor_config.json", "33da6c14b3c366f671e6014f477330ff11296e4a9d19965a6ea4682418aa23dd"},
}

// CheckTokenizerData independently binds the local vocabulary and metadata
// before the worker can launch, without importing checkpoint Python.
func (c Config) CheckTokenizerData() error {
	return verifyPinnedFiles(c.Model, nativeTokenizerDataPins)
}

func verifyPinnedFiles(root string, pins []pinnedFile) error {
	const maxPinnedBytes = 8 << 20 // largest fixed vocabulary <5 MB
	for _, pin := range pins {
		path := filepath.Join(root, pin.path)
		resolved, err := filepath.EvalSymlinks(path)
		if err != nil || resolved != path {
			return fmt.Errorf("Qwen4 pinned file missing or redirected: %s", pin.path)
		}
		// Every parent within the dedicated immutable root is owner controlled.
		for dir := filepath.Dir(path); ; dir = filepath.Dir(dir) {
			info, e := os.Lstat(dir)
			if e != nil || !info.IsDir() || !ownerControlled(info) {
				return fmt.Errorf("Qwen4 pinned parent not owner-controlled: %s", pin.path)
			}
			if dir == root {
				break
			}
			if filepath.Dir(dir) == dir {
				return fmt.Errorf("Qwen4 pinned file outside expected root: %s", pin.path)
			}
		}
		before, err := os.Lstat(path)
		if err != nil || !before.Mode().IsRegular() || !ownerControlled(before) || before.Size() > maxPinnedBytes {
			return fmt.Errorf("Qwen4 pinned file not trusted regular data: %s", pin.path)
		}
		f, err := os.Open(path)
		if err != nil {
			return fmt.Errorf("Qwen4 pinned file unreadable: %s", pin.path)
		}
		opened, openErr := f.Stat()
		h := sha256.New()
		n, hashErr := io.Copy(h, io.LimitReader(f, maxPinnedBytes+1))
		after, afterErr := f.Stat()
		closeErr := f.Close()
		current, currentErr := os.Lstat(path)
		if openErr != nil || hashErr != nil || afterErr != nil || closeErr != nil || currentErr != nil ||
			!os.SameFile(before, opened) || !os.SameFile(before, after) || !os.SameFile(before, current) ||
			before.Size() != n || before.Size() != after.Size() || before.Size() != current.Size() ||
			before.ModTime() != after.ModTime() || before.ModTime() != current.ModTime() ||
			before.Mode() != current.Mode() || hex.EncodeToString(h.Sum(nil)) != pin.sha {
			return fmt.Errorf("Qwen4 pinned file identity mismatch: %s", pin.path)
		}
	}
	return nil
}

// RuntimeBinary admits only the fixed dedicated versioned executable with
// the exact native tokenizer sources. Never silently use the old runtime or
// a model-provided tokenizer implementation.
func RuntimeBinary(projectRoot string) (string, error) {
	executable, err := runtimeBinaryLocation(projectRoot)
	if err != nil {
		return "", err
	}
	runtimeRoot := filepath.Dir(filepath.Dir(executable))
	if runtimeRoot != nativeRuntimeRoot {
		return "", fmt.Errorf("Qwen4 runtime root is not the approved Spark installation")
	}
	if err := verifyRuntimeManifest(runtimeRoot, runtimeManifestSHA); err != nil {
		return "", err
	}
	if err := verifyPinnedFiles(runtimeRoot, nativeTokenizerSourcePins); err != nil {
		return "", err
	}
	if err := verifySystemPython(); err != nil {
		return "", err
	}
	return executable, nil
}

func runtimeBinaryLocation(projectRoot string) (string, error) {
	root, err := filepath.EvalSymlinks(projectRoot)
	if err != nil || !filepath.IsAbs(root) {
		return "", fmt.Errorf("Qwen4 project root unavailable")
	}
	candidate := filepath.Join(root, RuntimeDir, "bin", "vllm")
	resolved, err := filepath.EvalSymlinks(candidate)
	if err != nil || resolved != candidate {
		return "", fmt.Errorf("dedicated Qwen4 runtime path unavailable or redirected")
	}
	for _, dir := range []string{filepath.Join(root, RuntimeDir), filepath.Dir(candidate)} {
		info, err := os.Lstat(dir)
		if err != nil || !info.IsDir() || !ownerControlled(info) {
			return "", fmt.Errorf("dedicated Qwen4 runtime directory is not owner-controlled")
		}
	}
	info, err := os.Lstat(candidate)
	if err != nil || !info.Mode().IsRegular() || info.Mode().Perm()&0111 == 0 || !ownerControlled(info) {
		return "", fmt.Errorf("dedicated Qwen4 runtime is not an owner-controlled executable regular file")
	}
	return candidate, nil
}

// Only the local user or root may own these provisioning roots; no
// group/world write access. Whole-tree provenance is still a release gate.
func ownerControlled(info os.FileInfo) bool {
	if info.Mode().Perm()&0022 != 0 {
		return false
	}
	stat, ok := info.Sys().(*syscall.Stat_t)
	return ok && (stat.Uid == 0 || stat.Uid == uint32(os.Geteuid()))
}

func (c Config) Args() []string {
	args := []string{
		"--model-impl", "vllm", "--tokenizer-mode", "qwen4", "--load-format", "safetensors",
		"--language-model-only", "--enable-prefix-caching",
		"--enable-auto-tool-choice", "--tool-call-parser", "qwen4", "--reasoning-parser", "qwen4",
		"--tensor-parallel-size", "1", "--max-model-len", strconv.FormatInt(c.Context, 10),
		"--max-num-seqs", strconv.FormatInt(c.Seqs, 10), "--max-num-batched-tokens", strconv.FormatInt(c.Batch, 10),
		"--kv-cache-dtype", "fp8_e4m3", "--kv-cache-memory-bytes", strconv.FormatInt(c.KVBytes, 10),
		"--gpu-memory-utilization", c.GPUFraction,
	}
	if c.MTP == 3 {
		args = append(args, "--speculative-config", `{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}`)
	}
	return args
}

// EnvironmentParams extracts only adapter settings, including unexpected
// keys so Parse can reject them. No inherited loader or generic flags.
func EnvironmentParams(environ []string) map[string]string {
	out := make(map[string]string)
	for _, entry := range environ {
		k, v, ok := strings.Cut(entry, "=")
		if ok && (strings.HasPrefix(k, "VLLM_") || strings.HasPrefix(k, "LLM_")) {
			out[k] = v
		}
	}
	return out
}

// RuntimeEnvironment disables remote downloads, plugins, telemetry and
// inherited Python/module paths. The Arbiter-provided executable PATH
// remains controlled by the existing worker launcher; venv path is added
// by the worker in its common startup path.
func RuntimeEnvironment(environ []string) []string {
	allowed := map[string]bool{
		"HOME": true, "USER": true, "LOGNAME": true, "LANG": true, "LC_ALL": true, "LC_CTYPE": true,
		"TZ": true, "TMPDIR": true, "PATH": true, "CUDA_VISIBLE_DEVICES": true, "NVIDIA_VISIBLE_DEVICES": true,
		"ARBITER_MEMORY_GB": true,
	}
	out := make([]string, 0, len(allowed)+8)
	for _, entry := range environ {
		key, _, _ := strings.Cut(entry, "=")
		if allowed[key] {
			out = append(out, entry)
		}
	}
	// FlashInfer reads MAX_JOBS when constructing its Ninja command. Keep
	// cold-load compilation bounded on Spark; inherited or adapter values
	// must not override this profile-owned worker-child limit.
	return append(out, "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "VLLM_PLUGINS=", "PYTHONNOUSERSITE=1", "PYTHONDONTWRITEBYTECODE=1", "DO_NOT_TRACK=1", "VLLM_NO_USAGE_STATS=1", "TORCH_CUDA_ARCH_LIST=12.1", "MAX_JOBS=2")
}
