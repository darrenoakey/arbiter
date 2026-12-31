// Package ninferpeer verifies the native private NInfer socket. A manager
// must provide an independently retained managed-unit witness; a worker
// receipt is not launch authority. No credential is carried by this receipt.
package ninferpeer

import (
	"context"
	"errors"
	"net"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"
)

const HTTPOrigin = "http://ninfer-local"

type ManagedWitness struct {
	WorkerPID                 int
	WorkerStart               string
	Cgroup                    string
	CgroupDevice, CgroupInode uint64
}

type Endpoint struct {
	Socket          string `json:"socket"`
	PeerPID         int    `json:"peer_pid"`
	PeerStart       string `json:"peer_start"`
	DirectoryDevice uint64 `json:"directory_device"`
	DirectoryInode  uint64 `json:"directory_inode"`
}

func validStart(start string) bool {
	ticks, err := strconv.ParseUint(start, 10, 64)
	return err == nil && ticks > 0 && strconv.FormatUint(ticks, 10) == start
}

func validSocket(path string) bool {
	if !filepath.IsAbs(path) || filepath.Clean(path) != path || len(path) > 107 ||
		filepath.Dir(filepath.Dir(path)) != "/tmp" || filepath.Base(path) != "api.sock" {
		return false
	}
	suffix, ok := strings.CutPrefix(filepath.Base(filepath.Dir(path)), "arbiter-ninfer-")
	if !ok || suffix == "" {
		return false
	}
	for _, c := range suffix {
		if c < '0' || c > '9' {
			return false
		}
	}
	return true
}

func (e Endpoint) Validate(w ManagedWitness) error {
	if !validSocket(e.Socket) || e.PeerPID <= 0 || w.WorkerPID <= 0 || e.PeerPID == w.WorkerPID ||
		!validStart(e.PeerStart) || !validStart(w.WorkerStart) || e.DirectoryInode == 0 ||
		w.CgroupInode == 0 || !filepath.IsAbs(w.Cgroup) || filepath.Clean(w.Cgroup) != w.Cgroup ||
		!strings.HasSuffix(filepath.Base(w.Cgroup), ".service") || strings.ContainsAny(w.Cgroup, "\x00\r\n") {
		return errors.New("invalid native NInfer generation identity")
	}
	return nil
}

// Transport has no proxy, redirects, reusable connection or TCP fallback.
// DialContext validates the actual kernel peer before HTTP can send headers.
func Transport(e Endpoint, w ManagedWitness) *http.Transport {
	return &http.Transport{
		DisableKeepAlives: true, DisableCompression: true,
		DialContext: func(ctx context.Context, network, address string) (net.Conn, error) {
			if network != "tcp" || address != "ninfer-local:80" {
				return nil, errors.New("unexpected native NInfer virtual endpoint")
			}
			return DialContext(ctx, e, w)
		},
	}
}
