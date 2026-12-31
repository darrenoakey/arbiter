// Package qwen4peer carries only the native local Qwen4 worker endpoint.
// A caller must independently obtain this receipt from its retained worker.
package qwen4peer

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"
)

type Endpoint struct {
	Socket    string `json:"socket"`
	Model     string `json:"model"`
	PeerPID   int    `json:"peer_pid"`
	PeerStart string `json:"peer_start"`
}

const HTTPOrigin = "http://qwen4-local"

func validStart(s string) bool {
	ticks, err := strconv.ParseUint(s, 10, 64)
	return err == nil && ticks > 0 && strconv.FormatUint(ticks, 10) == s
}

func (e Endpoint) Validate() error {
	if e.PeerPID <= 0 || !validStart(e.PeerStart) || !filepath.IsAbs(e.Model) || filepath.Clean(e.Model) != e.Model || strings.ContainsAny(e.Model, "\x00\r\n") ||
		!filepath.IsAbs(e.Socket) || filepath.Clean(e.Socket) != e.Socket || len(e.Socket) > 107 || strings.ContainsAny(e.Socket, "\x00\r\n") || filepath.Base(e.Socket) != "api.sock" || filepath.Dir(filepath.Dir(e.Socket)) != "/tmp" || !strings.HasPrefix(filepath.Base(filepath.Dir(e.Socket)), "arbiter-qwen4-") {
		return fmt.Errorf("invalid retained Qwen4 local endpoint")
	}
	return nil
}

// Transport is dedicated to the fixed virtual host and exact verified UDS.
// No proxy, TCP fallback, redirects or pooled connection across operations.
func Transport(endpoint Endpoint) *http.Transport {
	return &http.Transport{DisableKeepAlives: true, DisableCompression: true, DialContext: func(ctx context.Context, network, address string) (net.Conn, error) {
		if network != "tcp" || address != "qwen4-local:80" {
			return nil, fmt.Errorf("unexpected Qwen4 virtual transport endpoint")
		}
		return DialContext(ctx, endpoint)
	}}
}
