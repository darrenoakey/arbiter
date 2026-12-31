package main

import (
	"arbiter/internal/qwen4peer"
	"encoding/json"
	"strings"
	"testing"
)

func TestQwenSocketReceiptNativeToolsAndReasoning(t *testing.T) {
	endpoint := qwen4peer.Endpoint{Socket: "/tmp/arbiter-qwen4-fixture/api.sock", Model: "/models/pinned", PeerPID: 123, PeerStart: "456"}
	receipt := qwenSocketResponse("correlated", endpoint)
	var decoded qwen4peer.Endpoint
	if receipt.Status != "ok" || receipt.ReqID != "correlated" || json.Unmarshal(receipt.Result, &decoded) != nil || decoded != endpoint || strings.Contains(string(receipt.Result), `"port"`) {
		t.Fatal("wrong receipt")
	}
	request, err := qwenChatRequest(json.RawMessage(`{"model":"other","stream":true,"tools":[{"type":"function"}]}`), endpoint.Model)
	if err != nil || !strings.Contains(string(request), `"model":"/models/pinned"`) || !strings.Contains(string(request), `"tool_choice":"auto"`) || strings.Contains(string(request), `"stream"`) {
		t.Fatal("wrong native request")
	}
	request, err = qwenChatRequest(json.RawMessage(`{"tools":[{"type":"function"}],"tool_choice":"none"}`), endpoint.Model)
	if err != nil || !strings.Contains(string(request), `"tool_choice":"none"`) {
		t.Fatal("explicit choice not retained")
	}
	if _, err = qwenChatRequest(json.RawMessage(`null`), endpoint.Model); err == nil {
		t.Fatal("invalid request accepted")
	}
	response, err := qwenPublicResponse([]byte(`{"choices":[{"message":{"content":"public","reasoning":"hidden","reasoning_content":"legacy hidden","tool_calls":[{"id":"tool"}]} }],"usage":{"total_tokens":5}}`))
	if err != nil || strings.Contains(string(response), "hidden") || !strings.Contains(string(response), "tool_calls") || !strings.Contains(string(response), "public") || !strings.Contains(string(response), "usage") {
		t.Fatal("reasoning leaked or native result lost")
	}
}
