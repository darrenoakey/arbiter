//go:build linux

package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestNativeRequestKeepsToolsAndOverridesOnlyModel(t *testing.T) {
	input := json.RawMessage(`{"model":"wrong","messages":[{"role":"user","content":"synthetic"}],"tools":[{"type":"function","function":{"name":"sample","parameters":{"type":"object"}}}],"tool_choice":"required","temperature":0.2,"stream":false}`)
	out, err := nativeRequest(input)
	if err != nil {
		t.Fatal(err)
	}
	var obj map[string]json.RawMessage
	if json.Unmarshal(out, &obj) != nil || string(obj["model"]) != "\"qwen4-35b-a3b-ninfer\"" ||
		string(obj["tool_choice"]) != "\"required\"" || string(obj["temperature"]) != "0.2" ||
		!strings.Contains(string(obj["tools"]), "\"sample\"") {
		t.Fatal("lost native request fields")
	}
	if _, err = nativeRequest(json.RawMessage(`{"stream":true}`)); err == nil {
		t.Fatal("nonstream IPC silently buffered stream")
	}
}

func TestPublicResponsePreservesNativeToolUsage(t *testing.T) {
	raw := []byte(`{"id":"synthetic","choices":[{"message":{"role":"assistant","content":null,"reasoning_content":"private fixture","tool_calls":[{"id":"call_1","type":"function","function":{"name":"sample","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`)
	out, err := publicResponse(raw)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(out), "private fixture") ||
		!strings.Contains(string(out), "call_1") || !strings.Contains(string(out), "\"total_tokens\":15") ||
		!strings.Contains(string(out), "\"finish_reason\":\"tool_calls\"") {
		t.Fatal("unexpected native public response")
	}
}

func TestPrivateCredentialFileExclusive(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "credential")
	// Synthetic secret only; no provider, server, child or GPU.
	info, err := writePrivate(path, []byte("synthetic-key"))
	if err != nil || info.Mode().Perm() != 0600 {
		t.Fatal("private file mode", err)
	}
	if _, err = writePrivate(path, []byte("replacement")); err == nil {
		t.Fatal("accepted existing credential")
	}
	body, err := os.ReadFile(path)
	if err != nil || string(body) != "synthetic-key" {
		t.Fatal("changed retained credential")
	}
}

type cancelDuringRead struct {
	cancel context.CancelFunc
	calls  int
}

func (r *cancelDuringRead) Read(p []byte) (int, error) {
	r.calls++
	r.cancel()
	copy(p, []byte("synthetic"))
	return len("synthetic"), nil
}

func TestCancelledStartupNeverStartsChild(t *testing.T) {
	for _, late := range []bool{false, true} {
		ctx, cancel := context.WithCancel(context.Background())
		r := &cancelDuringRead{cancel: cancel}
		if !late {
			cancel()
		}
		if _, _, err := hashContext(ctx, r); !errors.Is(err, context.Canceled) {
			t.Fatal("digest did not stop at cancellation", err)
		}
		if (!late && r.calls != 0) || (late && r.calls != 1) {
			t.Fatal("unexpected digest reads", r.calls)
		}
		// The synthetic executable path is deliberately nonexistent. A
		// cancellation must return before exec even attempts resolution.
		cmd := exec.CommandContext(ctx, filepath.Join(t.TempDir(), "never-start"))
		if err := startOwnedCommand(ctx, cmd); !errors.Is(err, context.Canceled) || cmd.Process != nil {
			t.Fatal("cancelled generation attempted native launch", err)
		}
		if _, err := start(ctx, "cuda"); err == nil {
			t.Fatal("pre-cancelled worker startup accepted")
		}
		cancel()
	}
}
