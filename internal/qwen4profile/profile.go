// Package qwen4profile contains the closed Spark Qwen4 text-only launch
// contract. No model code, remote model, generic flags, or runtime path
// can be selected through adapter parameters.
package qwen4profile

import (
	"fmt"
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
const RuntimeDir = ".venv-vllm-qwen4-0.36"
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

// RuntimeBinary returns only the dedicated, owner-installed venv entry
// point. It does not establish wheel identity, native support or driver
// compatibility; those are separate admission checks, never fallback.
func RuntimeBinary(projectRoot string) (string, error) {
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
	return append(out, "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "VLLM_PLUGINS=", "PYTHONNOUSERSITE=1", "DO_NOT_TRACK=1", "VLLM_NO_USAGE_STATS=1", "TORCH_CUDA_ARCH_LIST=12.1", "MAX_JOBS=2")
}
