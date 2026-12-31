// Package ninferprofile specifies the isolated, benchmark-only Qwen4 NInfer
// protocol. It is not an adapter registration or permission to launch a worker.
// A managed launch must independently establish artifact provenance, the
// reservation/containment generation and the identity of each Unix-socket connection.
package ninferprofile

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"strings"
)

const (
	ModelID                    = "llm:qwen4-35b-a3b-ninfer"
	NativeModelID              = "qwen4-35b-a3b-ninfer"
	SourceRevision             = "c64a4600f9603ab41c2455845907d754b33c495b"
	CheckpointRevision         = "c2c71ee14785204f649d88cf44e292bbbc1ed898"
	CheckpointPath             = "/mnt/t9/models/qwen4-35b-a3b-ninfer-c2c71ee1/qwen4_35b_a3b.ninfer"
	CheckpointSHA256           = "7bc003cc38e087cd948caba1e297236577c14c076fbd853503aee3589530c072"
	CheckpointBytes      int64 = 34205684228
	ServerSHA256               = "a21e5386d7253672977052619fdadc44cc76f0af49f971af524cac1238eed418"
	NativeUDSPatchSHA256       = "c44129de3626b873b216e75d1a4fba0e6cfeeb851114bca934546b2348a839d6"
	OpsSHA256                  = "384bbd6740d20d4b139b88cfa2241b9acf378d4fa44b7e4cfd2b21c3d19862a4"
	RuntimeRelative            = ".ninfer-build-c64a4600f/build-13.4/apps/ninfer-serve"
	Context                    = 32768
	Concurrency                = 8
	ContextBytes         int64 = 8 << 30
	// Discovery is a small native metadata response, not arbitrary completion content.
	MaxDiscoveryBytes = 4096
)

// RenderConfig is the fixed source-compatible Spark configuration. The caller
// must supply a separately generated unpredictable 256-bit credential and
// fresh private socket pathname for this managed generation. The returned bytes contain
// the credential: keep them private (0600), never log them, never use them as
// command-line arguments. Path syntax is not listener ownership: the worker
// must independently retain the directory identity and verify every peer.
func RenderConfig(socket, credential string) ([]byte, error) {
	if !validSocketPath(socket) {
		return nil, errors.New("NInfer profile requires a private generation socket pathname")
	}
	if len(credential) != 64 {
		return nil, errors.New("NInfer profile requires a 256-bit hex credential")
	}
	decoded, err := hex.DecodeString(credential)
	if err != nil || hex.EncodeToString(decoded) != credential {
		return nil, errors.New("NInfer profile requires a canonical hex credential")
	}
	return []byte(fmt.Sprintf(`[model]
path = "%s"
vision = false

[engine]
max_context = %d
max_concurrency = %d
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
unix_socket = "%s"
model_id = "%s"
api_key = "%s"
cors = false

[logging]
request_jsonl = ""
`, CheckpointPath, Context, Concurrency, socket, NativeModelID, credential)), nil
}

// validSocketPath matches the dedicated Linux worker's generation names.
// Native validation additionally requires canonical owner-only parent, no
// existing socket and actual uid/mode after bind. Nothing here touches disk.
func validSocketPath(socket string) bool {
	if len(socket) > 107 || filepath.Clean(socket) != socket || !filepath.IsAbs(socket) ||
		filepath.Base(socket) != "api.sock" || filepath.Dir(filepath.Dir(socket)) != "/tmp" {
		return false
	}
	name := filepath.Base(filepath.Dir(socket))
	suffix, ok := strings.CutPrefix(name, "arbiter-ninfer-")
	if !ok || len(suffix) == 0 {
		return false
	}
	for _, c := range suffix {
		if c < '0' || c > '9' {
			return false
		}
	}
	return true
}

// exactObject verifies exact field names, uniqueness and object shape without
// accepting encoding/json's case-insensitive struct-field matching.
func exactObject(body []byte, fields ...string) (map[string]json.RawMessage, bool) {
	d := json.NewDecoder(bytes.NewReader(body))
	if t, err := d.Token(); err != nil || t != json.Delim('{') {
		return nil, false
	}
	allowed := make(map[string]bool, len(fields))
	for _, field := range fields {
		allowed[field] = true
	}
	out := make(map[string]json.RawMessage, len(fields))
	for d.More() {
		t, err := d.Token()
		name, ok := t.(string)
		if err != nil || !ok || !allowed[name] {
			return nil, false
		}
		if _, duplicate := out[name]; duplicate {
			return nil, false
		}
		var value json.RawMessage
		if err = d.Decode(&value); err != nil {
			return nil, false
		}
		out[name] = value
	}
	if t, err := d.Token(); err != nil || t != json.Delim('}') {
		return nil, false
	}
	if err := d.Decode(new(any)); err != io.EOF || len(out) != len(fields) {
		return nil, false
	}
	return out, true
}

// ValidateDiscovery checks only the exact native GET /v1/models payload schema
// of the pinned source, after a caller separately proved the authenticated
// connection and generation. This does not verify a model's loaded weights,
// service availability, or the identity of an arbitrary TCP server.
func ValidateDiscovery(body []byte) error {
	invalid := errors.New("unexpected NInfer native model discovery metadata")
	if len(body) == 0 || len(body) > MaxDiscoveryBytes {
		return invalid
	}
	outer, ok := exactObject(body, "object", "data")
	if !ok {
		return invalid
	}
	var rows []json.RawMessage
	if err := json.Unmarshal(outer["data"], &rows); err != nil || len(rows) != 1 {
		return invalid
	}
	if _, ok := exactObject(rows[0], "id", "object", "created", "owned_by", "max_model_len"); !ok {
		return invalid
	}
	var data struct {
		Object string `json:"object"`
		Data   []struct {
			ID          string `json:"id"`
			Object      string `json:"object"`
			Created     int64  `json:"created"`
			OwnedBy     string `json:"owned_by"`
			MaxModelLen int    `json:"max_model_len"`
		} `json:"data"`
	}
	d := json.NewDecoder(bytes.NewReader(body))
	d.DisallowUnknownFields()
	if err := d.Decode(&data); err != nil {
		return invalid
	}
	if err := d.Decode(new(any)); err != io.EOF {
		return invalid
	}
	if data.Object != "list" || len(data.Data) != 1 {
		return invalid
	}
	m := data.Data[0]
	if m.ID != NativeModelID || m.Object != "model" || m.Created <= 0 ||
		m.OwnedBy != "ninfer" || m.MaxModelLen != Context {
		return invalid
	}
	return nil
}
