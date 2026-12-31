package main

import (
	"arbiter/internal/qwen4peer"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"sync/atomic"
	"time"
)

// The worker's command loop owns the launch directory. Concurrent infer
// handlers receive only the immutable endpoint for their original launch.
var qwenEndpoint atomic.Pointer[qwen4peer.Endpoint]
var qwenLaunch *qwenDirectory

type qwenDirectory struct {
	path string
	info os.FileInfo
}

func createQwenDirectory() (*qwenDirectory, error) {
	if runtime.GOOS != "linux" {
		return nil, fmt.Errorf("Qwen4 private native endpoint requires Linux")
	}
	path, err := os.MkdirTemp("/tmp", "arbiter-qwen4-")
	if err != nil {
		return nil, err
	}
	info, err := os.Lstat(path)
	if err != nil || !info.IsDir() || info.Mode().Perm() != 0700 {
		_ = os.Remove(path)
		return nil, fmt.Errorf("Qwen4 private launch directory unavailable")
	}
	resolved, err := filepath.EvalSymlinks(path)
	if err != nil || resolved != path {
		_ = os.Remove(path)
		return nil, fmt.Errorf("Qwen4 private launch directory not canonical")
	}
	return &qwenDirectory{path: path, info: info}, nil
}

func (d *qwenDirectory) socket() string { return filepath.Join(d.path, "api.sock") }

// No recursive removal, arbitrary path, or unlink of someone else's
// directory. Only after the exact spawned child has exited.
func (d *qwenDirectory) cleanup() {
	if d == nil {
		return
	}
	if now, err := os.Lstat(d.path); err != nil || !os.SameFile(now, d.info) || !now.IsDir() {
		return
	}
	if socket, err := os.Lstat(d.socket()); err == nil {
		if socket.Mode()&os.ModeSocket == 0 {
			return
		}
		if err = os.Remove(d.socket()); err != nil {
			return
		}
	} else if !os.IsNotExist(err) {
		return
	}
	_ = os.Remove(d.path)
}

func closeQwenLaunch() {
	qwenEndpoint.Store(nil)
	if qwenLaunch != nil {
		qwenLaunch.cleanup()
		qwenLaunch = nil
	}
}

func qwenSocketResponse(reqID string, e qwen4peer.Endpoint) Response {
	data, err := json.Marshal(e)
	if err != nil {
		return Response{Status: "error", ReqID: reqID, Error: "Qwen4 receipt unavailable"}
	}
	return Response{Status: "ok", ReqID: reqID, Result: data}
}

func verifiedQwenClient(e qwen4peer.Endpoint, timeout time.Duration) *http.Client {
	transport := qwen4peer.Transport(e)
	original := transport.DialContext
	transport.DialContext = func(ctx context.Context, network, address string) (net.Conn, error) {
		parentPID := os.Getpid()
		parentStart, err := qwen4peer.ProcessStart(parentPID)
		if err != nil {
			return nil, err
		}
		if err = qwen4peer.VerifyChild(e, parentPID, parentStart); err != nil {
			return nil, err
		}
		conn, err := original(ctx, network, address)
		if err != nil {
			return nil, err
		}
		if err = qwen4peer.VerifyChild(e, parentPID, parentStart); err != nil {
			_ = conn.Close()
			return nil, err
		}
		return conn, nil
	}
	return &http.Client{Timeout: timeout, Transport: transport, CheckRedirect: refuseHealthRedirect}
}

func verifyQwenEndpoint(e qwen4peer.Endpoint) error {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	parentPID := os.Getpid()
	parentStart, err := qwen4peer.ProcessStart(parentPID)
	if err != nil {
		return err
	}
	if err = qwen4peer.VerifyChild(e, parentPID, parentStart); err != nil {
		return err
	}
	conn, err := qwen4peer.DialContext(ctx, e)
	if err != nil {
		return err
	}
	defer conn.Close()
	return qwen4peer.VerifyChild(e, parentPID, parentStart)
}

// The nonstream native job path has the same fixed retained model as the
// streaming receipt. It never sends an unchecked request or alternate model.
func qwenChatRequest(params json.RawMessage, model string) ([]byte, error) {
	var object map[string]json.RawMessage
	if err := json.Unmarshal(params, &object); err != nil || object == nil {
		return nil, fmt.Errorf("Qwen4 request object required")
	}
	delete(object, "stream")
	delete(object, "stream_options")
	modelJSON, err := json.Marshal(model)
	if err != nil {
		return nil, err
	}
	object["model"] = modelJSON
	// vLLM 0.36 defaults tool_choice to none even with tools. Preserve
	// explicit caller selection; otherwise enable the native parser.
	if choice, provided := object["tool_choice"]; !provided || string(choice) == "null" {
		var tools []json.RawMessage
		if raw, provided := object["tools"]; provided {
			if err := json.Unmarshal(raw, &tools); err != nil {
				return nil, err
			}
		}
		if len(tools) > 0 {
			object["tool_choice"] = json.RawMessage(`"auto"`)
		}
	}
	return json.Marshal(object)
}

// Keep native tool calls, usage and visible text while removing the distinct
// private reasoning field from the nonstream worker result.
func qwenPublicResponse(body []byte) ([]byte, error) {
	var object map[string]json.RawMessage
	if err := json.Unmarshal(body, &object); err != nil || object == nil {
		return nil, fmt.Errorf("Qwen4 response object required")
	}
	var choices []map[string]json.RawMessage
	if err := json.Unmarshal(object["choices"], &choices); err != nil {
		return nil, err
	}
	for _, choice := range choices {
		if choice == nil {
			return nil, fmt.Errorf("Qwen4 choice required")
		}
		var message map[string]json.RawMessage
		if err := json.Unmarshal(choice["message"], &message); err != nil || message == nil {
			return nil, fmt.Errorf("Qwen4 message required")
		}
		delete(message, "reasoning_content")
		delete(message, "reasoning")
		encoded, err := json.Marshal(message)
		if err != nil {
			return nil, err
		}
		choice["message"] = encoded
	}
	encoded, err := json.Marshal(choices)
	if err != nil {
		return nil, err
	}
	object["choices"] = encoded
	return json.Marshal(object)
}
