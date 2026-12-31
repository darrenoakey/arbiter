// vLLM chat worker for Arbiter — wraps plain `vllm serve` as a subprocess.
//
// This is a separate worker from `vllm-worker` (which uses vllm_omni with
// `--omni` for TTS/multimodal). This worker uses stock vLLM from an isolated
// venv (`~/src/arbiter/.venv-vllm`) so the two installs cannot conflict.
//
// Speaks the Arbiter adapter protocol on stdin/stdout:
//
//	{"cmd": "load", "device": "cuda"}       → start vllm serve
//	{"cmd": "infer", "req_id": "x", ...}    → proxy chat completion
//	{"cmd": "get_port"}                      → return vllm server port
//	{"cmd": "unload"}                        → stop vllm serve
//	{"cmd": "shutdown"}                      → exit
//
// Environment:
//
//	VLLM_MODEL       — HuggingFace model ID or GGUF repo:file spec
//	                   (e.g., "Qwen/Qwen3.6-35B-A3B" or
//	                    "unsloth/Qwen3.6-35B-A3B-GGUF:Qwen3.6-35B-A3B-UD-Q4_K_S.gguf")
//	VLLM_MAX_MODEL_LEN, VLLM_QUANTIZATION, VLLM_DTYPE,
//	VLLM_TENSOR_PARALLEL_SIZE, VLLM_GPU_MEMORY_UTILIZATION, VLLM_MAX_NUM_SEQS
//	                   — structured vllm tuning values
//	VLLM_EXTRA_ARGS  — policy-validated legacy tuning for named production models
//	VLLM_BIN         — path to vllm CLI (default: ~/src/arbiter/.venv-vllm/bin/vllm)
//	VLLM_READY_TIMEOUT_SEC — how long to wait for health (default 900)
package main

import (
	"arbiter/internal/qwen4peer"
	"arbiter/internal/qwen4profile"
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

type Request struct {
	Cmd     string          `json:"cmd"`
	ReqID   string          `json:"req_id,omitempty"`
	Device  string          `json:"device,omitempty"`
	Params  json.RawMessage `json:"params,omitempty"`
	JobType string          `json:"job_type,omitempty"`
}

type Response struct {
	Status string          `json:"status"`
	ReqID  string          `json:"req_id,omitempty"`
	Result json.RawMessage `json:"result,omitempty"`
	Error  string          `json:"error,omitempty"`
}

var (
	vllmCmd  *exec.Cmd
	vllmDone chan error
	vllmPort int
	stdoutMu sync.Mutex
)

// respond serialises one Response line on stdout. Multiple in-flight infer
// goroutines call this concurrently; the mutex prevents JSON line interleaving
// from corrupting the arbiter's stdout parser.
func respond(r Response) {
	data, _ := json.Marshal(r)
	stdoutMu.Lock()
	defer stdoutMu.Unlock()
	fmt.Println(string(data))
}

// The exact running model path lets the scheduler rewrite only the model
// selector on native streaming requests; ReqID isolates simultaneous calls.
func portResponse(reqID string, port int, model string) Response {
	result, _ := json.Marshal(map[string]any{"port": port, "model": model})
	return Response{Status: "ok", ReqID: reqID, Result: result}
}

func findFreePort() int {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 18100
	}
	port := l.Addr().(*net.TCPAddr).Port
	if err := l.Close(); err != nil {
		log.Printf("close free-port listener: %v", err)
	}
	return port
}

func findVllmBin() string {
	if v := os.Getenv("VLLM_BIN"); v != "" {
		return v
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, "src", "arbiter", ".venv-vllm", "bin", "vllm")
}

func startVLLM() (startErr error) {
	if vllmCmd != nil {
		return fmt.Errorf("vllm worker already has a child; unload first")
	}
	model := os.Getenv("VLLM_MODEL")
	if model == "" {
		return fmt.Errorf("VLLM_MODEL not set")
	}

	var qwen *qwen4profile.Config
	vllmBin := findVllmBin()
	if os.Getenv(qwen4profile.ProfileKey) != "" {
		reservation, err := strconv.ParseFloat(os.Getenv("ARBITER_MEMORY_GB"), 64)
		if err != nil || !(reservation >= 80 && reservation <= 90) {
			return fmt.Errorf("Qwen4 requires Arbiter reservation of 80..90 GiB")
		}
		profile, err := qwen4profile.Parse(qwen4profile.EnvironmentParams(os.Environ()))
		if err != nil {
			return err
		}
		if err = profile.CheckLocalSnapshot(); err != nil {
			return err
		}
		if err = profile.CheckTokenizerData(); err != nil {
			return err
		}
		root, err := os.Getwd()
		if err != nil {
			return err
		}
		vllmBin, err = qwen4profile.RuntimeBinary(root)
		if err != nil {
			return err
		}
		if err = qwen4profile.VerifyRuntimeImportIdentity(vllmBin); err != nil {
			return err
		}
		qwen = &profile
	}
	if qwen != nil {
		if qwenLaunch != nil {
			return fmt.Errorf("Qwen4 prior launch directory still owned")
		}
		launch, err := createQwenDirectory()
		if err != nil {
			return err
		}
		qwenLaunch = launch
		vllmPort = 0 // Qwen4 never opens a TCP API listener.
		defer func() {
			if startErr != nil && vllmCmd == nil {
				closeQwenLaunch()
			}
		}()
	} else {
		vllmPort = findFreePort()
	}
	if _, err := os.Stat(vllmBin); err != nil {
		return fmt.Errorf("vllm binary not found at %s: %w", vllmBin, err)
	}

	args := []string{"serve", model}
	if qwen != nil {
		// vLLM 0.36.0 binds --uds instead of host/port. A single Python
		// API frontend remains in the launched CLI process, so its kernel
		// peer is the actual retained child, never a guessed descendant.
		args = append(args, "--uds", qwenLaunch.socket(), "--api-server-count", "1")
		args = append(args, qwen.Args()...)
	} else {
		args = append(args, "--port", strconv.Itoa(vllmPort), "--host", "127.0.0.1")
		args = appendVllmTuning(args)
	}

	log.Printf("Starting vllm serve on port %d: %s %s", vllmPort, vllmBin, strings.Join(args, " "))

	if qwen != nil {
		// Explicit isolated interpreter: do not rely on an entrypoint shebang,
		// ambient Python search path, or user site packages.
		vllmCmd = exec.Command(filepath.Join(filepath.Dir(vllmBin), "python"), append([]string{"-I", "-B", vllmBin}, args...)...)
	} else {
		vllmCmd = exec.Command(vllmBin, args...)
	}
	vllmCmd.Stderr = os.Stderr
	vllmCmd.Stdout = os.Stderr

	// Build env: inherit, strip CLAUDECODE, ensure CUDA paths and the vllm
	// venv's bin (so JIT-spawned tools like ninja are on PATH).
	venvBin := filepath.Dir(vllmBin) // e.g. ~/src/arbiter/.venv-vllm/bin
	pathPrefix := venvBin + ":/usr/local/cuda/bin"
	environ := os.Environ()
	if qwen != nil {
		environ = append(qwen4profile.RuntimeEnvironment(environ), "VLLM_USE_RUST_FRONTEND=0")
	}
	filtered := make([]string, 0, len(environ)+4)
	hasCudaPath := false
	hasTorchArch := false
	for _, e := range environ {
		if strings.HasPrefix(e, "CLAUDECODE=") {
			continue
		}
		if strings.HasPrefix(e, "PATH=") {
			e = "PATH=" + pathPrefix + ":" + e[5:]
			hasCudaPath = true
		}
		if strings.HasPrefix(e, "TORCH_CUDA_ARCH_LIST=") {
			hasTorchArch = true
		}
		filtered = append(filtered, e)
	}
	if !hasCudaPath {
		filtered = append(filtered, "PATH="+pathPrefix+":"+os.Getenv("PATH"))
	}
	if !hasTorchArch {
		filtered = append(filtered, "TORCH_CUDA_ARCH_LIST=12.0")
	}
	filtered = append(filtered, "CUDA_HOME=/usr/local/cuda")
	vllmCmd.Env = filtered

	if err := vllmCmd.Start(); err != nil {
		vllmCmd = nil
		return fmt.Errorf("failed to start vllm: %w", err)
	}
	defer func() {
		if startErr != nil && vllmCmd != nil {
			stopVLLM()
		}
	}()
	vllmDone = make(chan error, 1)
	go func(cmd *exec.Cmd, done chan<- error) {
		done <- cmd.Wait()
	}(vllmCmd, vllmDone)

	readySec := 900
	if v := os.Getenv("VLLM_READY_TIMEOUT_SEC"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			readySec = n
		}
	}
	if qwen != nil {
		readySec = int(qwen.ReadySec)
	}
	healthClient := &http.Client{Timeout: 5 * time.Second, Transport: &http.Transport{Proxy: nil},
		CheckRedirect: refuseHealthRedirect}
	origin := fmt.Sprintf("http://127.0.0.1:%d", vllmPort)
	var endpoint *qwen4peer.Endpoint
	if qwen != nil {
		pid := vllmCmd.Process.Pid
		start, err := qwen4peer.ProcessStart(pid)
		if err != nil {
			return err
		}
		endpoint = &qwen4peer.Endpoint{Socket: qwenLaunch.socket(), Model: qwen.Model, PeerPID: pid, PeerStart: start}
		if err = endpoint.Validate(); err != nil {
			return err
		}
		healthClient = verifiedQwenClient(*endpoint, 5*time.Second)
		origin = qwen4peer.HTTPOrigin
	}
	defer healthClient.CloseIdleConnections()
	deadline := time.Now().Add(time.Duration(readySec) * time.Second)
	url := origin + "/health"
	for time.Now().Before(deadline) {
		resp, err := healthClient.Get(url)
		if err == nil {
			if err := resp.Body.Close(); err != nil {
				log.Printf("close health response: %v", err)
			}
			if qwen != nil && resp.StatusCode >= 300 && resp.StatusCode < 400 {
				return fmt.Errorf("Qwen4 native health redirected; refusing")
			}
			if resp.StatusCode == 200 {
				select {
				case childErr := <-vllmDone:
					vllmCmd = nil
					vllmDone = nil
					if childErr != nil {
						return fmt.Errorf("vllm exited prematurely: %w", childErr)
					}
					return fmt.Errorf("vllm exited prematurely")
				default:
				}
				if qwen != nil {
					models, err := healthClient.Get(origin + "/v1/models")
					if err != nil {
						return fmt.Errorf("Qwen4 native model identity: %w", err)
					}
					err = checkNativeModelList(models.StatusCode, models.Body, qwen.Model)
					_ = models.Body.Close()
					if err != nil {
						return err
					}
					// The exact child must have survived the model-list
					// request too, not just the first health response.
					select {
					case childErr := <-vllmDone:
						vllmCmd = nil
						vllmDone = nil
						if childErr != nil {
							return fmt.Errorf("vllm exited prematurely: %w", childErr)
						}
						return fmt.Errorf("vllm exited prematurely")
					default:
					}
				}
				if endpoint != nil {
					qwenEndpoint.Store(endpoint)
					log.Print("Qwen4 native private endpoint ready")
				} else {
					log.Printf("vllm ready on port %d", vllmPort)
				}
				return nil
			}
		}
		select {
		case err := <-vllmDone:
			vllmCmd = nil
			vllmDone = nil
			if err != nil {
				return fmt.Errorf("vllm exited prematurely: %w", err)
			}
			return fmt.Errorf("vllm exited prematurely")
		default:
		}
		time.Sleep(2 * time.Second)
	}
	return fmt.Errorf("vllm did not become ready within %d seconds", readySec)
}

// Neither health nor model metadata requests may follow a redirect;
// the caller sees the original 3xx and rejects it.
func refuseHealthRedirect(_ *http.Request, _ []*http.Request) error {
	return http.ErrUseLastResponse
}

// Confirm the actual native server exposes only the intended canonical
// local model, not another loaded model or alias. No inference is made.
func checkNativeModelList(status int, body io.Reader, model string) error {
	if status != http.StatusOK {
		return fmt.Errorf("Qwen4 native model listing returned HTTP %d", status)
	}
	const maxBytes = 1 << 20
	data, err := io.ReadAll(io.LimitReader(body, maxBytes+1))
	if err != nil || len(data) > maxBytes {
		return fmt.Errorf("Qwen4 native model listing unavailable or too large")
	}
	var response struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if json.Unmarshal(data, &response) != nil || len(response.Data) != 1 || response.Data[0].ID != model {
		return fmt.Errorf("Qwen4 native model listing did not confirm exact pinned model")
	}
	return nil
}

func appendVllmTuning(args []string) []string {
	settings := []struct {
		environment string
		flag        string
	}{
		{environment: "VLLM_MAX_MODEL_LEN", flag: "--max-model-len"},
		{environment: "VLLM_QUANTIZATION", flag: "--quantization"},
		{environment: "VLLM_DTYPE", flag: "--dtype"},
		{environment: "VLLM_TENSOR_PARALLEL_SIZE", flag: "--tensor-parallel-size"},
		{environment: "VLLM_GPU_MEMORY_UTILIZATION", flag: "--gpu-memory-utilization"},
		{environment: "VLLM_MAX_NUM_SEQS", flag: "--max-num-seqs"},
	}
	for _, setting := range settings {
		if value := os.Getenv(setting.environment); value != "" {
			args = append(args, setting.flag, value)
		}
	}
	if legacy := os.Getenv("VLLM_EXTRA_ARGS"); legacy != "" {
		args = append(args, strings.Fields(legacy)...)
	}
	return args
}

func stopVLLM() {
	qwenEndpoint.Store(nil) // revoke before terminating the retained child
	if vllmCmd != nil && vllmCmd.Process != nil {
		if err := vllmCmd.Process.Signal(syscall.SIGTERM); err != nil {
			log.Printf("signal vllm: %v", err)
		}
		done := vllmDone
		if done == nil {
			done = make(chan error, 1)
			go func(cmd *exec.Cmd) { done <- cmd.Wait() }(vllmCmd)
		}
		select {
		case <-done:
		case <-time.After(30 * time.Second):
			if err := vllmCmd.Process.Kill(); err != nil {
				log.Printf("kill vllm: %v", err)
			}
			<-done
		}
		vllmCmd = nil
		vllmDone = nil
		log.Printf("vllm stopped")
	}
	if vllmCmd == nil {
		closeQwenLaunch()
	}
}

// stripStreamAndRewriteModel cleans stream flags AND overwrites params.model
// with the canonical VLLM_MODEL env value. vLLM is strict about the model
// field — it must match the path/HF id passed to `vllm serve`. Callers (the
// arbiter dispatcher) routinely pass friendly names like "gemma4-26b", which
// vllm rejects with 404. llama-server is lenient and ignores model field, so
// the same bug doesn't surface there.
func stripStreamAndRewriteModel(params json.RawMessage) json.RawMessage {
	var m map[string]any
	if err := json.Unmarshal(params, &m); err != nil {
		return params
	}
	delete(m, "stream")
	delete(m, "stream_options")
	if canonical := os.Getenv("VLLM_MODEL"); canonical != "" {
		m["model"] = canonical
	}
	out, _ := json.Marshal(m)
	return out
}

func proxyChat(reqID string, params json.RawMessage, endpoint *qwen4peer.Endpoint) Response {
	var url string
	var client *http.Client
	if os.Getenv(qwen4profile.ProfileKey) != "" {
		if endpoint == nil {
			return Response{Status: "error", ReqID: reqID, Error: "Qwen4 native endpoint unavailable"}
		}
		url = qwen4peer.HTTPOrigin + "/v1/chat/completions"
		client = verifiedQwenClient(*endpoint, 30*time.Minute)
		defer client.CloseIdleConnections()
	} else {
		url = fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", vllmPort)
		client = &http.Client{Timeout: 30 * time.Minute}
	}
	var cleanParams []byte
	if endpoint != nil {
		var err error
		cleanParams, err = qwenChatRequest(params, endpoint.Model)
		if err != nil {
			return Response{Status: "error", ReqID: reqID, Error: "invalid Qwen4 request"}
		}
	} else {
		cleanParams = stripStreamAndRewriteModel(params)
	}
	resp, err := client.Post(url, "application/json", bytes.NewReader(cleanParams))
	if err != nil {
		return Response{Status: "error", ReqID: reqID, Error: fmt.Sprintf("proxy error: %s", err)}
	}
	defer func() {
		if err := resp.Body.Close(); err != nil {
			log.Printf("close chat response: %v", err)
		}
	}()

	var reader io.Reader = resp.Body
	if endpoint != nil {
		if resp.StatusCode != http.StatusOK {
			return Response{Status: "error", ReqID: reqID, Error: fmt.Sprintf("Qwen4 native status %d", resp.StatusCode)}
		}
		reader = io.LimitReader(resp.Body, 16*1024*1024+1)
	}
	body, err := io.ReadAll(reader)
	if endpoint != nil && len(body) > 16*1024*1024 {
		return Response{Status: "error", ReqID: reqID, Error: "Qwen4 native response exceeds limit"}
	}
	if err != nil {
		return Response{Status: "error", ReqID: reqID, Error: fmt.Sprintf("read error: %s", err)}
	}
	if resp.StatusCode != 200 {
		return Response{Status: "error", ReqID: reqID, Error: fmt.Sprintf("vllm %d: %s", resp.StatusCode, string(body))}
	}

	var chatResp struct {
		Choices []struct {
			Message struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
				Role             string `json:"role"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
			TotalTokens      int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(body, &chatResp); err != nil {
		return Response{Status: "error", ReqID: reqID, Error: fmt.Sprintf("decode vllm response: %s", err)}
	}

	if endpoint != nil {
		// Native coding tools stay in the original response; private
		// reasoning is not a substitute for visible assistant text.
		body, err = qwenPublicResponse(body)
		if err != nil {
			return Response{Status: "error", ReqID: reqID, Error: "invalid Qwen4 response"}
		}
	}
	result := map[string]any{
		"format":   "json",
		"response": json.RawMessage(body),
	}
	if len(chatResp.Choices) > 0 {
		text := chatResp.Choices[0].Message.Content
		if endpoint == nil && text == "" && chatResp.Choices[0].Message.ReasoningContent != "" {
			text = chatResp.Choices[0].Message.ReasoningContent
			result["reasoning"] = true
		}
		result["text"] = text
		result["finish_reason"] = chatResp.Choices[0].FinishReason
	}
	result["usage"] = chatResp.Usage

	resultJSON, _ := json.Marshal(result)
	return Response{Status: "ok", ReqID: reqID, Result: resultJSON}
}

func main() {
	log.SetOutput(os.Stderr)
	log.SetPrefix("[vllm-chat-worker] ")

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGUSR1)
	go func() {
		for range sigCh {
			log.Println("Cancel signal received")
		}
	}()

	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 10*1024*1024), 10*1024*1024)

	for scanner.Scan() {
		line := scanner.Text()
		if line == "" {
			continue
		}

		var req Request
		if err := json.Unmarshal([]byte(line), &req); err != nil {
			respond(Response{Status: "error", Error: "invalid JSON"})
			continue
		}

		switch req.Cmd {
		case "load":
			if err := startVLLM(); err != nil {
				respond(Response{Status: "error", Error: err.Error()})
			} else {
				respond(Response{Status: "ok"})
			}

		case "infer":
			// Run inference in a goroutine so the main loop can keep accepting
			// new infer commands. vLLM batches concurrent HTTP requests
			// internally; the worker just needs to not serialise them at the
			// stdin protocol layer.
			reqID := req.ReqID
			params := req.Params
			endpoint := qwenEndpoint.Load() // original launch, never retarget an accepted request
			go func() {
				resp := proxyChat(reqID, params, endpoint)
				respond(resp)
			}()
			continue

		case "get_port":
			if os.Getenv(qwen4profile.ProfileKey) != "" {
				if req.ReqID == "" {
					respond(Response{Status: "error", Error: "Qwen4 endpoint correlation required"})
					continue
				}
				endpoint := qwenEndpoint.Load()
				if vllmCmd == nil || vllmDone == nil || endpoint == nil {
					respond(Response{Status: "error", ReqID: req.ReqID, Error: "Qwen4 vLLM child is not ready"})
					continue
				}
				select {
				case <-vllmDone:
					vllmCmd = nil
					vllmDone = nil
					closeQwenLaunch()
					respond(Response{Status: "error", ReqID: req.ReqID, Error: "Qwen4 vLLM child has exited"})
					continue
				default:
				}
				if err := verifyQwenEndpoint(*endpoint); err != nil {
					respond(Response{Status: "error", ReqID: req.ReqID, Error: "Qwen4 verified peer unavailable"})
					continue
				}
				respond(qwenSocketResponse(req.ReqID, *endpoint))
				continue
			}
			respond(portResponse(req.ReqID, vllmPort, os.Getenv("VLLM_MODEL")))

		case "unload":
			stopVLLM()
			respond(Response{Status: "ok"})

		case "shutdown":
			stopVLLM()
			respond(Response{Status: "ok"})
			return

		case "ping":
			respond(Response{Status: "ok"})

		default:
			respond(Response{Status: "error", Error: fmt.Sprintf("unknown command: %s", req.Cmd)})
		}
	}

	stopVLLM()
}
