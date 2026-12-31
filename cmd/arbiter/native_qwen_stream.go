package main

import (
	"arbiter/internal/qwen4peer"
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net"
	"net/http"
	"path/filepath"
	"slices"
	"time"
)

const nativeQwenStreamModel = "llm:qwen4-35b-a3b"

// Keep the native path on one concrete resolved model, not a generic
// cache bypass or a selection of another model/backend.
func requiresNativeQwenStream(modelID string) bool {
	return modelID == nativeQwenStreamModel
}

var (
	errNativeQwenAbandoned    = errors.New("native Qwen client abandoned before handoff")
	errNativeQwenQueueTimeout = errors.New("native Qwen queue wait exceeded")
)

// Exact native caller path uses UseNumber at every pre-worker transform.
// Preserve arbitrary caller numeric literals, including nested schemas and
// tool parameters; legacy cache/canonicalization behavior stays unchanged.
func nativeQwenJSONObject(body []byte) (map[string]any, error) {
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber()
	var obj map[string]any
	if err := dec.Decode(&obj); err != nil {
		return nil, err
	}
	if obj == nil {
		return nil, errors.New("invalid native Qwen JSON object")
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		return nil, errors.New("trailing native Qwen JSON")
	}
	return obj, nil
}
func extractNativeQwenSource(body []byte) (*JobSource, []byte, error) {
	obj, err := nativeQwenJSONObject(body)
	if err != nil {
		return nil, nil, err
	}
	var source JobSource
	for _, key := range []string{"who", "why"} {
		if raw, ok := obj[key]; ok {
			text, ok := raw.(string)
			if !ok {
				return nil, nil, fmt.Errorf("%s must be a string", key)
			}
			if key == "who" {
				source.Who = text
			} else {
				source.Why = text
			}
			delete(obj, key)
		}
	}
	validated, err := validateJobSource(&source)
	if err != nil {
		return nil, nil, err
	}
	stripped, err := json.Marshal(obj)
	return validated, stripped, err
}
func canonicalizeNativeQwenBody(body []byte, modelID string) ([]byte, error) {
	obj, err := nativeQwenJSONObject(body)
	if err != nil {
		return nil, err
	}
	obj["model"] = bareModelName(modelID)
	return json.Marshal(obj)
}
func applyNativeQwenAliasParams(body []byte, params map[string]any) ([]byte, []string, error) {
	if len(params) == 0 {
		return body, nil, nil
	}
	obj, err := nativeQwenJSONObject(body)
	if err != nil {
		return nil, nil, err
	}
	var overridden []string
	for key, value := range params {
		if prev, ok := obj[key]; ok && !jsonEqual(prev, value) {
			overridden = append(overridden, key)
		}
		obj[key] = mergeParamValue(obj[key], value)
	}
	slices.Sort(overridden)
	out, err := json.Marshal(obj)
	return out, overridden, err
}
func (a *API) enforceNativeQwenAliasParams(body []byte, alias, modelID string) ([]byte, error) {
	out, overridden, err := applyNativeQwenAliasParams(body, a.aliasParamsSnapshot(alias))
	if err != nil {
		return nil, err
	}
	if len(overridden) > 0 {
		a.logger.Log("llm.alias_params_overrode", map[string]any{"alias": alias, "model": modelID, "overridden": overridden})
	}
	return out, nil
}

// The exact current launched worker is retained through the UDS request.
// Its correlated get_port receipt identifies the verified direct vLLM
// child; neither a caller model, TCP port nor generic socket can route.
type nativeQwenTarget struct {
	endpoint    qwen4peer.Endpoint
	owner       *Instance
	workerPID   int
	workerStart string
	stdin       io.WriteCloser
	readerDone  <-chan struct{}
	launch      *qwenWorkerLaunch
	managed     *qwenManagedUnit
}

func (t nativeQwenTarget) current() error {
	if t.owner == nil {
		return errors.New("native Qwen owner unavailable")
	}
	inst := t.owner
	inst.mu.Lock()
	defer inst.mu.Unlock()
	if inst.qwenWorkerCurrentLocked() != nil || inst.stdin != t.stdin || inst.readerDone != t.readerDone ||
		inst.qwenLaunched != t.launch || t.launch == nil || t.managed == nil || t.launch.managed != t.managed ||
		t.managed.receipt.mainPID != t.workerPID || t.managed.mainStart != t.workerStart ||
		inst.adapterParams["VLLM_MODEL"] != t.endpoint.Model {
		return errors.New("native Qwen owner changed")
	}
	return verifyNativeQwenManagedChild(t.endpoint, t.managed)
}
func (t nativeQwenTarget) dial(ctx context.Context, network, address string) (net.Conn, error) {
	if network != "tcp" || address != "qwen4-local:80" || ctx.Err() != nil {
		return nil, errors.New("native Qwen unexpected virtual endpoint")
	}
	if err := t.current(); err != nil {
		return nil, err
	}
	conn, err := qwen4peer.DialContext(ctx, t.endpoint)
	if err != nil {
		return nil, err
	}
	if err = t.current(); err != nil || ctx.Err() != nil {
		_ = conn.Close()
		return nil, errors.New("native Qwen owner changed before request")
	}
	return conn, nil
}

func (inst *Instance) nativeQwenStreamTarget(ctx context.Context) (nativeQwenTarget, error) {
	const unavailable = "native Qwen stream worker unavailable"
	var empty nativeQwenTarget
	if inst == nil || inst.ModelID != nativeQwenStreamModel || inst.isRemote() {
		return empty, errors.New(unavailable)
	}
	inst.mu.Lock()
	if inst.qwenWorkerCurrentLocked() != nil || inst.cmd == nil || inst.cmd.Process == nil || inst.stdin == nil || inst.readerDone == nil ||
		inst.qwenLaunched == nil || inst.qwenLaunched.managed == nil {
		inst.mu.Unlock()
		return empty, errors.New(unavailable)
	}
	launch := inst.qwenLaunched
	managed := launch.managed
	target := nativeQwenTarget{owner: inst, launch: launch, managed: managed, workerPID: managed.receipt.mainPID, workerStart: managed.mainStart, stdin: inst.stdin, readerDone: inst.readerDone}
	expectedModel := inst.adapterParams["VLLM_MODEL"]
	inst.mu.Unlock()
	if target.workerPID <= 1 || target.workerStart == "" || !filepath.IsAbs(expectedModel) || ctx.Err() != nil {
		return empty, errors.New(unavailable)
	}

	reqID := "native-qwen-stream-peer-" + genID()
	data, err := json.Marshal(map[string]string{"cmd": "get_port", "req_id": reqID})
	if err != nil {
		return empty, errors.New(unavailable)
	}
	data = append(data, '\n')
	ch := make(chan json.RawMessage, 1)
	inst.pendingMu.Lock()
	if _, exists := inst.pending[reqID]; exists {
		inst.pendingMu.Unlock()
		return empty, errors.New(unavailable)
	}
	inst.pending[reqID] = ch
	inst.pendingMu.Unlock()
	defer func() {
		inst.pendingMu.Lock()
		if inst.pending[reqID] == ch {
			delete(inst.pending, reqID)
		}
		inst.pendingMu.Unlock()
	}()
	portCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	writeErr := target.launch.writeQwenRecord(portCtx, target.stdin, data)
	inst.noteQwenCommandPoison(target.launch)
	if writeErr != nil {
		return empty, errors.New(unavailable)
	}
	var raw json.RawMessage
	select {
	case raw = <-ch:
	case <-portCtx.Done():
		return empty, errors.New(unavailable)
	case <-target.readerDone:
		return empty, errors.New(unavailable)
	}
	if portCtx.Err() != nil {
		return empty, errors.New(unavailable)
	}
	endpoint, err := decodeNativeQwenTarget(raw, reqID, expectedModel)
	if err != nil {
		return empty, err
	}
	target.endpoint = endpoint
	if err := target.current(); err != nil {
		return empty, err
	}
	return target, nil
}

func decodeNativeQwenTarget(raw json.RawMessage, requestID, expectedModel string) (qwen4peer.Endpoint, error) {
	var reply struct {
		Status string             `json:"status"`
		ReqID  string             `json:"req_id"`
		Result qwen4peer.Endpoint `json:"result"`
	}
	if json.Unmarshal(raw, &reply) != nil || requestID == "" || reply.ReqID != requestID ||
		reply.Status != "ok" || reply.Result.Model != expectedModel || reply.Result.Validate() != nil {
		return qwen4peer.Endpoint{}, errors.New("native Qwen stream worker response unavailable")
	}
	return reply.Result, nil
}

// vLLM serves the actual pinned snapshot path, not Arbiter's friendly
// model ID. Preserve exact explicit choices; vLLM 0.36 otherwise disables
// tools by default, so supply auto only when nonempty tools were supplied.
func nativeQwenStreamBody(body []byte, model string) ([]byte, error) {
	var fields map[string]json.RawMessage
	var stream bool
	if len(body) > maxNativeQwenRequestBytes {
		return nil, errNativeQwenOversize
	}
	if !filepath.IsAbs(model) || json.Unmarshal(body, &fields) != nil ||
		fields == nil || json.Unmarshal(fields["stream"], &stream) != nil || !stream {
		return nil, errors.New("invalid native Qwen stream body")
	}
	encoded, err := json.Marshal(model)
	if err != nil {
		return nil, err
	}
	fields["model"] = encoded
	if choice, provided := fields["tool_choice"]; !provided || string(choice) == "null" {
		var tools []json.RawMessage
		if raw, provided := fields["tools"]; provided {
			if err := json.Unmarshal(raw, &tools); err != nil {
				return nil, errors.New("invalid native Qwen tools")
			}
		}
		if len(tools) > 0 {
			fields["tool_choice"] = json.RawMessage(`"auto"`)
		}
	}
	encodedBody, err := json.Marshal(fields)
	if len(encodedBody) > maxNativeQwenRequestBytes {
		return nil, errNativeQwenOversize
	}
	return encodedBody, err
}

// Forward actual native bytes immediately. A bounded, separate SSE
// observer only decides the job result: an actual finish for every observed
// choice plus the terminal event, and no error event or malformed framing.
func copyNativeQwenSSE(dst io.Writer, src io.Reader, flush func() error) error {
	const bound = 4 << 20
	reader := bufio.NewReaderSize(src, 4096)
	var line, event []byte
	dataLines := 0
	failed := false
	choices := make(map[int]bool)
	for {
		chunk, err := reader.ReadSlice('\n')
		if len(chunk) > 0 {
			n, we := dst.Write(chunk)
			if we != nil {
				return we
			}
			if n != len(chunk) {
				return io.ErrShortWrite
			}
			if e := flush(); e != nil {
				return e
			}
			if len(line)+len(chunk) > bound {
				return errors.New("native Qwen event exceeds validation bound")
			}
			line = append(line, chunk...)
		}
		if err == bufio.ErrBufferFull {
			continue
		}
		if err != nil {
			if err == io.EOF {
				return errors.New("native Qwen stream ended without terminal event")
			}
			return err
		}
		text := bytes.TrimSuffix(bytes.TrimSuffix(line, []byte("\n")), []byte("\r"))
		if len(text) == 0 {
			if dataLines != 0 {
				if dataLines == 1 && bytes.Equal(event, []byte("[DONE]")) {
					if failed || len(choices) == 0 {
						return errors.New("native Qwen stream has no valid completion")
					}
					for _, finished := range choices {
						if !finished {
							return errors.New("native Qwen choice did not finish")
						}
					}
					return nil
				}
				var payload struct {
					Error   json.RawMessage `json:"error"`
					Choices []struct {
						Index        *int    `json:"index"`
						FinishReason *string `json:"finish_reason"`
					} `json:"choices"`
				}
				if json.Unmarshal(event, &payload) != nil || payload.Choices == nil ||
					(len(payload.Error) != 0 && !bytes.Equal(payload.Error, []byte("null"))) {
					failed = true
				} else {
					for _, c := range payload.Choices {
						if c.Index == nil || *c.Index < 0 || *c.Index >= 1024 {
							failed = true
							continue
						}
						choices[*c.Index] = choices[*c.Index] || (c.FinishReason != nil && *c.FinishReason != "")
					}
				}
			}
			dataLines = 0
			event = event[:0]
		} else if bytes.Equal(text, []byte("data")) || bytes.HasPrefix(text, []byte("data:")) {
			var value []byte
			if len(text) > 4 {
				value = text[5:]
			}
			if len(value) > 0 && value[0] == ' ' {
				value = value[1:]
			}
			extra := len(value)
			if dataLines != 0 {
				extra++
			}
			if len(event)+extra > bound {
				return errors.New("native Qwen event exceeds validation bound")
			}
			if dataLines != 0 {
				event = append(event, '\n')
			}
			event = append(event, value...)
			dataLines++
		}
		line = line[:0]
	}
}

type nativeQwenDeadlineWriter struct {
	w    http.ResponseWriter
	ctrl *http.ResponseController
	ctx  context.Context
}

func (w nativeQwenDeadlineWriter) deadline() error {
	if err := w.ctx.Err(); err != nil {
		return err
	}
	deadline := time.Now().Add(10 * time.Second)
	if limit, ok := w.ctx.Deadline(); ok && limit.Before(deadline) {
		deadline = limit
	}
	return w.ctrl.SetWriteDeadline(deadline)
}
func (w nativeQwenDeadlineWriter) idleDeadline() error {
	if deadline, ok := w.ctx.Deadline(); ok {
		return w.ctrl.SetWriteDeadline(deadline)
	}
	return w.ctrl.SetWriteDeadline(time.Time{})
}
func (w nativeQwenDeadlineWriter) Write(p []byte) (int, error) {
	if err := w.deadline(); err != nil {
		return 0, err
	}
	n, err := w.w.Write(p)
	if err == nil {
		err = w.idleDeadline()
	}
	return n, err
}
func (w nativeQwenDeadlineWriter) Flush() error {
	if err := w.deadline(); err != nil {
		return err
	}
	if err := w.ctrl.Flush(); err != nil {
		return err
	}
	return w.idleDeadline()
}

func proxyNativeQwenStream(w http.ResponseWriter, r *http.Request, inst *Instance, body []byte) error {
	// The scheduler holds this slot for 30 minutes. Bound native HTTP
	// and the preceding control reply within that existing handoff.
	ctx, cancel := context.WithTimeout(r.Context(), 25*time.Minute)
	defer cancel()
	downstream := nativeQwenDeadlineWriter{w: w, ctrl: http.NewResponseController(w), ctx: ctx}
	if err := downstream.idleDeadline(); err != nil {
		return errors.New("native Qwen streaming writer deadline unavailable")
	}
	// Establish deadline support before inference. Renew the deadline on
	// each actual downstream write or flush, so a stalled client does not
	// hold the scheduler slot.
	fail := func(status int, err error) error {
		if r.Context().Err() != nil {
			return context.Canceled
		}
		if downstream.deadline() == nil {
			writeError(w, status, err.Error())
		}
		return err
	}
	target, err := inst.nativeQwenStreamTarget(ctx)
	if err != nil {
		return fail(502, err)
	}
	requestBody, err := nativeQwenStreamBody(body, target.endpoint.Model)
	if err != nil {
		if errors.Is(err, errNativeQwenOversize) {
			return fail(http.StatusRequestEntityTooLarge, err)
		}
		return fail(400, err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		qwen4peer.HTTPOrigin+"/v1/chat/completions", bytes.NewReader(requestBody))
	if err != nil {
		err = errors.New("cannot create native Qwen stream request")
		return fail(502, err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	// This authenticated Unix endpoint is never a generic proxy, redirect
	// target, remote fallback, or caller-selected URL.
	transport := &http.Transport{DialContext: target.dial, DisableCompression: true, DisableKeepAlives: true}
	defer transport.CloseIdleConnections()
	client := &http.Client{Transport: transport, CheckRedirect: func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}}
	resp, err := client.Do(req)
	if err != nil {
		err = errors.New("native Qwen stream request failed")
		return fail(502, err)
	}
	defer resp.Body.Close()
	media, _, parseErr := mime.ParseMediaType(resp.Header.Get("Content-Type"))
	if resp.StatusCode != http.StatusOK || parseErr != nil || media != "text/event-stream" ||
		(resp.Header.Get("Content-Encoding") != "" && resp.Header.Get("Content-Encoding") != "identity") {
		err = errors.New("native Qwen worker did not return an event stream")
		return fail(502, err)
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("X-Accel-Buffering", "no")
	if err := downstream.deadline(); err != nil {
		return err
	}
	w.WriteHeader(http.StatusOK)
	if err := downstream.idleDeadline(); err != nil {
		return err
	}
	if err := copyNativeQwenSSE(downstream, resp.Body, downstream.Flush); err != nil {
		// Headers/data may already have been written. Never manufacture
		// [DONE], error events, or a second response on an ambiguous stream.
		if r.Context().Err() != nil {
			return context.Canceled
		}
		return errors.New("native Qwen stream interrupted")
	}
	return nil
}
