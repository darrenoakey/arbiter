//go:build linux

// Native NInfer qualification worker. The manager must independently own
// its systemd generation and charge before sending load. No TCP or legacy
// backend fallback; direct stream clients use an independently verified
// generation receipt and private credential file, not adapter stdout secrets.
package main

import (
	"arbiter/internal/ninferpeer"
	"arbiter/internal/ninferprofile"
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"sync"
	"syscall"
	"time"
)

const maxRecord = 10 << 20
const maxResponse = 16 << 20
const readyTimeout = 900 * time.Second
const requestTimeout = 900 * time.Second // bounded nonstream IPC; manager per-job cancellation remains separate

type request struct {
	Cmd    string          `json:"cmd"`
	ReqID  string          `json:"req_id"`
	Device string          `json:"device"`
	Params json.RawMessage `json:"params"`
}

type response struct {
	Status string          `json:"status"`
	ReqID  string          `json:"req_id,omitempty"`
	Result json.RawMessage `json:"result,omitempty"`
	Error  string          `json:"error,omitempty"`
}

type generationReceipt struct {
	Endpoint ninferpeer.Endpoint `json:"endpoint"`
	// Actual manager must compare against the separately bound systemd
	// receipt. This field is evidence, never dispatch/retirement authority.
	Worker ninferpeer.ManagedWitness `json:"worker"`
	Model  string                    `json:"model"`
}

type generation struct {
	dir                           string
	dirInfo                       os.FileInfo
	configInfo, keyInfo, sockInfo os.FileInfo
	credential                    string
	witness                       ninferpeer.ManagedWitness
	endpoint                      ninferpeer.Endpoint
	cmd                           *exec.Cmd
	done                          chan struct{}
	ctx                           context.Context
	cancel                        context.CancelFunc
}

var errGeneration = errors.New("NInfer managed generation unavailable")

func writePrivate(path string, body []byte) (os.FileInfo, error) {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return nil, errGeneration
	}
	defer f.Close()
	if n, err := f.Write(body); err != nil || n != len(body) {
		return nil, errGeneration
	}
	if err = f.Sync(); err != nil {
		return nil, errGeneration
	}
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Mode().Perm() != 0600 || !controlled(info) {
		return nil, errGeneration
	}
	return info, nil
}

func (g *generation) path(name string) string { return filepath.Join(g.dir, name) }

// Only retained exact entries are removed after direct child exit. An
// unknown/replaced socket or unexpected file is left for managed owner review.
func (g *generation) cleanup() {
	now, err := os.Lstat(g.dir)
	if err != nil || !os.SameFile(now, g.dirInfo) || !now.IsDir() {
		return
	}
	for _, f := range []struct {
		name string
		info os.FileInfo
	}{
		{"api.sock", g.sockInfo}, {"config.toml", g.configInfo}, {"credential", g.keyInfo},
	} {
		if f.info == nil {
			continue
		}
		path := g.path(f.name)
		cur, err := os.Lstat(path)
		if err == nil && os.SameFile(cur, f.info) {
			_ = os.Remove(path)
		}
	}
	_ = os.Remove(g.dir)
}

func (g *generation) exited() bool {
	if g.done == nil {
		return true
	}
	select {
	case <-g.done:
		return true
	default:
		return false
	}
}

func (g *generation) stop() error {
	g.cancel()
	if g.cmd == nil || g.exited() {
		g.cleanup()
		return nil
	}
	// Never signal arbitrary PIDs or descendants. Go retains the launched
	// child handle; manager cgroup retirement still owns the memory charge.
	// CommandContext's exact child cancellation callback sends SIGTERM.
	// There is no PID sweep or fallback kill here.
	select {
	case <-g.done:
		g.cleanup()
		return nil
	case <-time.After(20 * time.Second):
		return errGeneration
	}
}

func client(g *generation, timeout time.Duration) *http.Client {
	return &http.Client{Transport: ninferpeer.Transport(g.endpoint, g.witness), Timeout: timeout,
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
}

func (g *generation) get(ctx context.Context, path string, auth bool) (int, []byte, error) {
	if path != "/health" && path != "/v1/models" {
		return 0, nil, errGeneration
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, ninferpeer.HTTPOrigin+path, nil)
	if err != nil {
		return 0, nil, errGeneration
	}
	if auth {
		req.Header.Set("Authorization", "Bearer "+g.credential)
	}
	c := client(g, 5*time.Second)
	defer c.CloseIdleConnections()
	r, err := c.Do(req)
	if err != nil {
		return 0, nil, errGeneration
	}
	defer r.Body.Close()
	body, err := io.ReadAll(io.LimitReader(r.Body, ninferprofile.MaxDiscoveryBytes+1))
	if err != nil || len(body) > ninferprofile.MaxDiscoveryBytes {
		return 0, nil, errGeneration
	}
	return r.StatusCode, body, nil
}

func (g *generation) ready(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, readyTimeout)
	defer cancel()
	for {
		if g.exited() {
			return errGeneration
		}
		code, body, err := g.get(ctx, "/health", false)
		if err == nil && code == http.StatusOK {
			var health struct {
				Status string `json:"status"`
			}
			if json.Unmarshal(body, &health) != nil || health.Status != "ok" {
				return errGeneration
			}
			code, body, err = g.get(ctx, "/v1/models", true)
			if err != nil || code != http.StatusOK || ninferprofile.ValidateDiscovery(body) != nil ||
				ninferpeer.Verify(g.endpoint, g.witness) != nil || g.exited() {
				return errGeneration
			}
			before, err := os.Lstat(g.path("api.sock"))
			if err != nil || before.Mode()&os.ModeSocket == 0 {
				return errGeneration
			}
			conn, err := ninferpeer.DialContext(ctx, g.endpoint, g.witness)
			if err != nil {
				return errGeneration
			}
			_ = conn.Close()
			after, err := os.Lstat(g.path("api.sock"))
			if err != nil || !os.SameFile(before, after) {
				return errGeneration
			}
			g.sockInfo = after
			return nil
		}
		select {
		case <-ctx.Done():
			return errGeneration
		case <-g.done:
			return errGeneration
		case <-time.After(time.Second):
		}
	}
}

func start(ctx context.Context, device string) (g *generation, err error) {
	if ctx.Err() != nil || device != "cuda" || os.Getenv("ARBITER_MEMORY_GB") != "90" {
		return nil, errGeneration
	}
	w, err := ninferpeer.CaptureWorker()
	if err != nil {
		return nil, errGeneration
	}
	root, err := os.Getwd()
	if err != nil || ctx.Err() != nil {
		return nil, errGeneration
	}
	bin, err := exactRuntime(ctx, root)
	if err != nil {
		return nil, err
	}
	if ctx.Err() != nil {
		return nil, errGeneration
	}
	dir, err := os.MkdirTemp("/tmp", "arbiter-ninfer-")
	if err != nil {
		return nil, errGeneration
	}
	info, err := os.Lstat(dir)
	if err != nil || !info.IsDir() || info.Mode().Perm() != 0700 || !controlled(info) {
		return nil, errGeneration
	}
	g = &generation{dir: dir, dirInfo: info, witness: w}
	g.ctx, g.cancel = context.WithCancel(ctx)
	// Once created, return the generation even on a post-creation failure
	// so the caller cannot mistake it for a clean/unowned launch.
	defer func() {
		if err != nil && g != nil {
			_ = g.stop()
		}
	}()
	if g.ctx.Err() != nil {
		return g, errGeneration
	}
	key := make([]byte, 32)
	if _, err = rand.Read(key); err != nil {
		return g, errGeneration
	}
	g.credential = hex.EncodeToString(key)
	config, err := ninferprofile.RenderConfig(g.path("api.sock"), g.credential)
	if err != nil {
		return g, errGeneration
	}
	if g.ctx.Err() != nil {
		return g, errGeneration
	}
	g.configInfo, err = writePrivate(g.path("config.toml"), config)
	if err != nil {
		return g, errGeneration
	}
	if g.ctx.Err() != nil {
		return g, errGeneration
	}
	g.keyInfo, err = writePrivate(g.path("credential"), []byte(g.credential))
	if err != nil {
		return g, errGeneration
	}
	// No arbitrary loader, proxy, model or inherited runtime settings.
	if g.ctx.Err() != nil {
		return g, errGeneration
	}
	// Recheck the managed worker's actual identity after hashing and
	// preparing the private configuration, before any child can be started.
	again, err := ninferpeer.CaptureWorker()
	if err != nil || again != g.witness || g.ctx.Err() != nil {
		return g, errGeneration
	}
	g.cmd = exec.CommandContext(g.ctx, bin, "--config", g.path("config.toml"))
	g.cmd.Cancel = func() error { return g.cmd.Process.Signal(syscall.SIGTERM) }
	g.cmd.Dir = root
	g.cmd.Env = []string{"PATH=/usr/bin:/bin", "LANG=C", "LC_ALL=C", "CUDA_VISIBLE_DEVICES=0"}
	g.cmd.Stdout = os.Stderr
	g.cmd.Stderr = os.Stderr
	if err = startOwnedCommand(g.ctx, g.cmd); err != nil {
		g.cmd = nil
		return g, errGeneration
	}
	g.done = make(chan struct{})
	go func() { _ = g.cmd.Wait(); close(g.done) }()
	g.endpoint, err = ninferpeer.CaptureEndpoint(g.path("api.sock"), g.cmd.Process.Pid, g.witness)
	if err != nil {
		return g, errGeneration
	}
	// The exact direct child must execute the pinned native path.
	actual, err := os.Readlink(fmt.Sprintf("/proc/%d/exe", g.endpoint.PeerPID))
	if err != nil || actual != bin {
		return g, errGeneration
	}
	if err = g.ready(g.ctx); err != nil {
		return g, errGeneration
	}
	return g, nil
}

// Start checks the exact generation context immediately before Start.
// exec.CommandContext independently rejects already-cancelled contexts
// and terminates the exact child if cancellation races the syscall.
func startOwnedCommand(ctx context.Context, cmd *exec.Cmd) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	return cmd.Start()
}

func nativeRequest(params json.RawMessage) ([]byte, error) {
	var object map[string]json.RawMessage
	if json.Unmarshal(params, &object) != nil || object == nil {
		return nil, errGeneration
	}
	if stream, present := object["stream"]; present && string(stream) != "false" {
		return nil, errGeneration
	}
	delete(object, "stream_options")
	object["stream"] = json.RawMessage("false")
	object["model"], _ = json.Marshal(ninferprofile.NativeModelID)
	return json.Marshal(object)
}

func publicResponse(body []byte) (json.RawMessage, error) {
	var object map[string]json.RawMessage
	if json.Unmarshal(body, &object) != nil || object == nil {
		return nil, errGeneration
	}
	var choices []map[string]json.RawMessage
	if json.Unmarshal(object["choices"], &choices) != nil || len(choices) == 0 {
		return nil, errGeneration
	}
	// Preserve native tools, finish reason, usage and all visible fields.
	// Private reasoning is not substituted for visible assistant content.
	for _, choice := range choices {
		var message map[string]json.RawMessage
		if json.Unmarshal(choice["message"], &message) != nil || message == nil {
			return nil, errGeneration
		}
		delete(message, "reasoning_content")
		choice["message"], _ = json.Marshal(message)
	}
	object["choices"], _ = json.Marshal(choices)
	native, err := json.Marshal(object)
	if err != nil {
		return nil, errGeneration
	}
	result := map[string]any{"format": "json", "response": json.RawMessage(native), "usage": object["usage"]}
	if len(choices) > 0 {
		var msg map[string]json.RawMessage
		if json.Unmarshal(choices[0]["message"], &msg) == nil {
			result["text"] = msg["content"]
		}
		result["finish_reason"] = choices[0]["finish_reason"]
	}
	return json.Marshal(result)
}

func (g *generation) infer(req request) response {
	out := response{Status: "error", ReqID: req.ReqID, Error: "NInfer native request unavailable"}
	data, err := nativeRequest(req.Params)
	if err != nil || len(data) > maxRecord || g.exited() {
		return out
	}
	ctx, cancel := context.WithTimeout(g.ctx, requestTimeout)
	defer cancel()
	r, err := http.NewRequestWithContext(ctx, http.MethodPost, ninferpeer.HTTPOrigin+"/v1/chat/completions", bytes.NewReader(data))
	if err != nil {
		return out
	}
	r.Header.Set("Content-Type", "application/json")
	r.Header.Set("Authorization", "Bearer "+g.credential)
	c := client(g, 0)
	defer c.CloseIdleConnections()
	res, err := c.Do(r)
	if err != nil {
		return out
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return out
	}
	body, err := io.ReadAll(io.LimitReader(res.Body, maxResponse+1))
	if err != nil || len(body) > maxResponse {
		return out
	}
	data, err = publicResponse(body)
	if err != nil {
		return out
	}
	return response{Status: "ok", ReqID: req.ReqID, Result: data}
}

func main() {
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	var g *generation
	var ready bool
	var out sync.Mutex
	var inflight sync.WaitGroup
	slots := make(chan struct{}, ninferprofile.Concurrency)
	send := func(r response) {
		out.Lock()
		defer out.Unlock()
		_ = json.NewEncoder(os.Stdout).Encode(r)
	}
	defer func() {
		if g != nil {
			_ = g.stop()
		}
		inflight.Wait()
	}()
	go func() { <-ctx.Done(); _ = os.Stdin.Close() }()
	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 64<<10), maxRecord)
	for scanner.Scan() {
		var req request
		if json.Unmarshal(scanner.Bytes(), &req) != nil {
			send(response{Status: "error", Error: "invalid NInfer request"})
			continue
		}
		res := response{Status: "error", ReqID: req.ReqID, Error: "NInfer command unavailable"}
		switch req.Cmd {
		case "load":
			if g == nil {
				var err error
				g, err = start(ctx, req.Device)
				ready = err == nil
				if ready {
					res = response{Status: "ok", ReqID: req.ReqID}
				}
			}
		case "get_endpoint":
			if ready && g != nil && req.ReqID != "" && !g.exited() && ninferpeer.Verify(g.endpoint, g.witness) == nil {
				data, err := json.Marshal(generationReceipt{Endpoint: g.endpoint, Worker: g.witness, Model: ninferprofile.NativeModelID})
				if err == nil {
					res = response{Status: "ok", ReqID: req.ReqID, Result: data}
				}
			}
		case "infer":
			if ready && g != nil && req.ReqID != "" {
				select {
				case slots <- struct{}{}:
					owned := g
					inflight.Add(1)
					go func() { defer inflight.Done(); defer func() { <-slots }(); send(owned.infer(req)) }()
					continue
				default:
					res.Error = "NInfer managed concurrency exhausted"
				}
			}
		case "unload", "shutdown":
			ready = false
			if g == nil || g.stop() == nil {
				inflight.Wait()
				g = nil
				res = response{Status: "ok", ReqID: req.ReqID}
			}
			send(res)
			if req.Cmd == "shutdown" {
				return
			}
			continue
		case "ping":
			res = response{Status: "ok", ReqID: req.ReqID}
		}
		send(res)
	}
}
