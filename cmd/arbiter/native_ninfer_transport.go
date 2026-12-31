// Dormant native NInfer manager transport. The current vLLM route and
// lifecycle are unchanged; actual NInfer admission must bind authority to
// its independently retained managed unit, launch and reservation.
package main

import (
	"arbiter/internal/ninferpeer"
	"arbiter/internal/ninferprofile"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"mime"
	"net"
	"net/http"
	"strings"
	"time"
)

var errNativeNInferUnavailable = errors.New("native NInfer managed endpoint unavailable")

// This callback must be supplied by the actual Instance owner under its
// launch/ledger and managed cgroup lock, not by a worker receipt or request.
// The concrete NInfer lifecycle binding is intentionally not implemented here.
type nativeNInferCurrent func() (ninferpeer.ManagedWitness, error)

type nativeNInferTarget struct {
	endpoint  ninferpeer.Endpoint
	expected  ninferpeer.ManagedWitness
	authority nativeNInferCurrent
}

func exactNInferObject(raw []byte, fields ...string) (map[string]json.RawMessage, error) {
	d := json.NewDecoder(bytes.NewReader(raw))
	t, err := d.Token()
	if err != nil || t != json.Delim('{') {
		return nil, errNativeNInferUnavailable
	}
	allowed := map[string]bool{}
	for _, f := range fields {
		allowed[f] = true
	}
	m := map[string]json.RawMessage{}
	for d.More() {
		t, err = d.Token()
		name, ok := t.(string)
		if err != nil || !ok || (len(fields) > 0 && !allowed[name]) {
			return nil, errNativeNInferUnavailable
		}
		if _, dup := m[name]; dup {
			return nil, errNativeNInferUnavailable
		}
		var value json.RawMessage
		if d.Decode(&value) != nil {
			return nil, errNativeNInferUnavailable
		}
		m[name] = value
	}
	if t, err = d.Token(); err != nil || t != json.Delim('}') || d.Decode(new(any)) != io.EOF ||
		(len(fields) > 0 && len(m) != len(fields)) {
		return nil, errNativeNInferUnavailable
	}
	return m, nil
}

// Decode the actual worker's get_endpoint response, with exact field names,
// correlation and independent authoritative witness equality. No credential
// is permitted in the response.
func decodeNativeNInferTarget(raw []byte, reqID string, expected ninferpeer.ManagedWitness, current nativeNInferCurrent) (nativeNInferTarget, error) {
	var empty nativeNInferTarget
	if reqID == "" || current == nil || len(raw) > 16<<10 {
		return empty, errNativeNInferUnavailable
	}
	m, err := exactNInferObject(raw, "status", "req_id", "result")
	if err != nil {
		return empty, err
	}
	var status, id string
	if json.Unmarshal(m["status"], &status) != nil || json.Unmarshal(m["req_id"], &id) != nil || status != "ok" || id != reqID {
		return empty, errNativeNInferUnavailable
	}
	result, err := exactNInferObject(m["result"], "endpoint", "worker", "model")
	if err != nil {
		return empty, err
	}
	if _, err = exactNInferObject(result["endpoint"], "socket", "peer_pid", "peer_start", "directory_device", "directory_inode"); err != nil {
		return empty, err
	}
	if _, err = exactNInferObject(result["worker"], "WorkerPID", "WorkerStart", "Cgroup", "CgroupDevice", "CgroupInode"); err != nil {
		return empty, err
	}
	var e ninferpeer.Endpoint
	var reported ninferpeer.ManagedWitness
	var model string
	if json.Unmarshal(result["endpoint"], &e) != nil || json.Unmarshal(result["worker"], &reported) != nil ||
		json.Unmarshal(result["model"], &model) != nil || model != ninferprofile.NativeModelID ||
		reported != expected || e.Validate(expected) != nil {
		return empty, errNativeNInferUnavailable
	}
	t := nativeNInferTarget{endpoint: e, expected: expected, authority: current}
	if err = t.current(); err != nil {
		return empty, err
	}
	return t, nil
}

func (t nativeNInferTarget) current() error {
	if t.authority == nil {
		return errNativeNInferUnavailable
	}
	w, err := t.authority()
	if err != nil || w != t.expected || ninferpeer.Verify(t.endpoint, w) != nil {
		return errNativeNInferUnavailable
	}
	return nil
}

func (t nativeNInferTarget) dial(ctx context.Context, network, address string) (net.Conn, error) {
	if ctx.Err() != nil || network != "tcp" || address != "ninfer-local:80" || t.current() != nil {
		return nil, errNativeNInferUnavailable
	}
	conn, err := ninferpeer.DialContext(ctx, t.endpoint, t.expected)
	if err != nil {
		return nil, errNativeNInferUnavailable
	}
	if ctx.Err() != nil || t.current() != nil {
		_ = conn.Close()
		return nil, errNativeNInferUnavailable
	}
	return conn, nil
}

// The credential never traverses the adapter receipt. First establish an
// actual kernel-verified peer, then read only its retained private file;
// the real HTTP request independently rechecks its own connection again.
func (t nativeNInferTarget) client(ctx context.Context) (*http.Client, string, error) {
	conn, err := t.dial(ctx, "tcp", "ninfer-local:80")
	if err != nil {
		return nil, "", err
	}
	_ = conn.Close()
	key, err := readNativeNInferCredential(t.endpoint, t.expected)
	if err != nil || t.current() != nil || ctx.Err() != nil {
		return nil, "", errNativeNInferUnavailable
	}
	transport := &http.Transport{DialContext: t.dial, DisableCompression: true, DisableKeepAlives: true}
	return &http.Client{Transport: transport, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}, key, nil
}

func (t nativeNInferTarget) ready(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	client, key, err := t.client(ctx)
	if err != nil {
		return err
	}
	defer client.CloseIdleConnections()
	for _, path := range []string{"/health", "/v1/models"} {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, ninferpeer.HTTPOrigin+path, nil)
		if err != nil {
			return errNativeNInferUnavailable
		}
		if path == "/v1/models" {
			req.Header.Set("Authorization", "Bearer "+key)
		}
		resp, err := client.Do(req)
		if err != nil {
			return errNativeNInferUnavailable
		}
		body, readErr := io.ReadAll(io.LimitReader(resp.Body, ninferprofile.MaxDiscoveryBytes+1))
		_ = resp.Body.Close()
		if readErr != nil || resp.StatusCode != http.StatusOK || len(body) > ninferprofile.MaxDiscoveryBytes {
			return errNativeNInferUnavailable
		}
		if path == "/health" {
			m, err := exactNInferObject(body, "status")
			var state string
			if err != nil || json.Unmarshal(m["status"], &state) != nil || state != "ok" {
				return errNativeNInferUnavailable
			}
		} else if ninferprofile.ValidateDiscovery(body) != nil {
			return errNativeNInferUnavailable
		}
	}
	return t.current()
}

// Exact source NInfer support for tool_choice/usage: preserve explicit caller
// values and native defaults, unlike vLLM's special auto-tool workaround.
// Raw nested values preserve large JSON numbers without rounding.
func nativeNInferStreamBody(body []byte) ([]byte, error) {
	if len(body) > maxNativeQwenRequestBytes {
		return nil, errNativeQwenOversize
	}
	m, err := exactNInferObject(body)
	if err != nil {
		return nil, err
	}
	for name := range m {
		if (strings.EqualFold(name, "model") && name != "model") ||
			(strings.EqualFold(name, "stream") && name != "stream") {
			return nil, errNativeNInferUnavailable
		}
	}
	var stream bool
	if json.Unmarshal(m["stream"], &stream) != nil || !stream {
		return nil, errNativeNInferUnavailable
	}
	m["model"], _ = json.Marshal(ninferprofile.NativeModelID)
	out, err := json.Marshal(m)
	if len(out) > maxNativeQwenRequestBytes {
		return nil, errNativeQwenOversize
	}
	return out, err
}

// The actual scheduler must pass its retained job context and release the
// reserved slot only after this returns. A disconnected client and explicit
// job cancellation both cancel the upstream HTTP request. No retries,
// cache, fallback, synthetic events or replay are performed.
func proxyNativeNInferStream(w http.ResponseWriter, r *http.Request, jobCtx context.Context, target nativeNInferTarget, body []byte) error {
	if jobCtx == nil {
		return errNativeNInferUnavailable
	}
	ctx, cancel := context.WithTimeout(jobCtx, 25*time.Minute)
	defer cancel()
	stop := context.AfterFunc(r.Context(), cancel)
	defer stop()
	if r.Context().Err() != nil {
		return context.Canceled
	}
	downstream := nativeQwenDeadlineWriter{w: w, ctrl: http.NewResponseController(w), ctx: ctx}
	if err := downstream.idleDeadline(); err != nil {
		return errNativeNInferUnavailable
	}
	fail := func(status int, err error) error {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if downstream.deadline() == nil {
			writeError(w, status, err.Error())
		}
		return err
	}
	requestBody, err := nativeNInferStreamBody(body)
	if err != nil {
		if errors.Is(err, errNativeQwenOversize) {
			return fail(http.StatusRequestEntityTooLarge, err)
		}
		return fail(http.StatusBadRequest, errNativeNInferUnavailable)
	}
	// Full fresh native readiness prior to dispatch, not a cached flag.
	if err = target.ready(ctx); err != nil {
		return fail(http.StatusBadGateway, errNativeNInferUnavailable)
	}
	client, key, err := target.client(ctx)
	if err != nil {
		return fail(http.StatusBadGateway, errNativeNInferUnavailable)
	}
	defer client.CloseIdleConnections()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, ninferpeer.HTTPOrigin+"/v1/chat/completions", bytes.NewReader(requestBody))
	if err != nil {
		return fail(http.StatusBadGateway, errNativeNInferUnavailable)
	}
	req.Header.Set("Authorization", "Bearer "+key)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	resp, err := client.Do(req)
	if err != nil {
		return fail(http.StatusBadGateway, errNativeNInferUnavailable)
	}
	defer resp.Body.Close()
	media, _, parseErr := mime.ParseMediaType(resp.Header.Get("Content-Type"))
	if resp.StatusCode != http.StatusOK || parseErr != nil || media != "text/event-stream" ||
		(resp.Header.Get("Content-Encoding") != "" && resp.Header.Get("Content-Encoding") != "identity") {
		return fail(http.StatusBadGateway, errNativeNInferUnavailable)
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("X-Accel-Buffering", "no")
	if err = downstream.deadline(); err != nil {
		return err
	}
	w.WriteHeader(http.StatusOK)
	if err = downstream.idleDeadline(); err != nil {
		return err
	}
	// Both pinned native servers emit choices/index/finish_reason plus
	// [DONE]; NInfer usage is a choices:[] event. The existing observer
	// forwards every original byte, including tool/usage deltas.
	if err = copyNativeQwenSSE(downstream, resp.Body, downstream.Flush); err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return errors.New("native NInfer stream interrupted")
	}
	return nil
}
