//go:build linux

package qwen4peer

import (
	"context"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
)

// ProcessStart is the kernel's process-start time ticks (proc stat field 22),
// not wall-clock time or a caller-generated identity. Reject nonlive processes.
func ProcessStart(pid int) (string, error) {
	start, _, err := processIdentity(pid)
	return start, err
}

func processIdentity(pid int) (string, int, error) {
	if pid <= 0 {
		return "", 0, fmt.Errorf("invalid Qwen4 peer PID")
	}
	data, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat")
	if err != nil {
		return "", 0, fmt.Errorf("Qwen4 peer epoch unavailable")
	}
	return parseIdentity(pid, string(data))
}

func parseIdentity(pid int, stat string) (string, int, error) {
	end := strings.LastIndex(stat, ")")
	if !strings.HasPrefix(stat, strconv.Itoa(pid)+" (") || end < 0 || end+1 >= len(stat) {
		return "", 0, fmt.Errorf("invalid Qwen4 process epoch")
	}
	fields := strings.Fields(stat[end+1:])
	if len(fields) < 20 || len(fields[0]) != 1 || fields[0] == "Z" || fields[0] == "X" || fields[0] == "x" || !validStart(fields[19]) {
		return "", 0, fmt.Errorf("invalid Qwen4 process epoch")
	}
	parent, err := strconv.Atoi(fields[1])
	if err != nil || parent < 0 || strconv.Itoa(parent) != fields[1] {
		return "", 0, fmt.Errorf("invalid Qwen4 process parent")
	}
	return fields[19], parent, nil
}

// VerifyChild binds the receipt to the actual retained live worker as well
// as the native child. Use before and after DialContext while holding the
// caller's existing launch/lease identity; never treat a caller PID as proof.
func VerifyChild(e Endpoint, parentPID int, parentStart string) error {
	if err := e.Validate(); err != nil {
		return err
	}
	if parentPID <= 0 || parentPID == e.PeerPID || !validStart(parentStart) {
		return fmt.Errorf("invalid Qwen4 worker identity")
	}
	current, err := ProcessStart(parentPID)
	if err != nil || current != parentStart {
		return fmt.Errorf("Qwen4 retained worker epoch unavailable")
	}
	start, parent, err := processIdentity(e.PeerPID)
	if err != nil || start != e.PeerStart || parent != parentPID {
		return fmt.Errorf("Qwen4 native child identity mismatch")
	}
	current, err = ProcessStart(parentPID)
	if err != nil || current != parentStart {
		return fmt.Errorf("Qwen4 retained worker epoch changed")
	}
	return nil
}

func owned(info os.FileInfo) bool {
	stat, ok := info.Sys().(*syscall.Stat_t)
	return ok && stat.Uid == uint32(os.Geteuid())
}

// DialContext verifies the connected kernel peer before returning any
// connection to HTTP. Same UID or pathname alone is not identity proof.
func DialContext(ctx context.Context, e Endpoint) (net.Conn, error) {
	if err := e.Validate(); err != nil {
		return nil, err
	}
	dir := filepath.Dir(e.Socket)
	resolved, err := filepath.EvalSymlinks(dir)
	if err != nil || resolved != dir {
		return nil, fmt.Errorf("Qwen4 private socket directory unavailable")
	}
	fi, err := os.Lstat(dir)
	if err != nil || !fi.IsDir() || fi.Mode().Perm() != 0700 || !owned(fi) {
		return nil, fmt.Errorf("Qwen4 private socket directory unavailable")
	}
	si, err := os.Lstat(e.Socket)
	if err != nil || si.Mode()&os.ModeSocket == 0 || !owned(si) {
		return nil, fmt.Errorf("Qwen4 socket unavailable")
	}
	start, err := ProcessStart(e.PeerPID)
	if err != nil || start != e.PeerStart {
		return nil, fmt.Errorf("Qwen4 expected peer epoch unavailable")
	}
	conn, err := (&net.Dialer{}).DialContext(ctx, "unix", e.Socket)
	if err != nil {
		return nil, err
	}
	accepted := false
	defer func() {
		if !accepted {
			_ = conn.Close()
		}
	}()
	unixConn, ok := conn.(*net.UnixConn)
	if !ok {
		return nil, fmt.Errorf("Qwen4 unexpected connection type")
	}
	raw, err := unixConn.SyscallConn()
	if err != nil {
		return nil, err
	}
	var credentials *syscall.Ucred
	var peerErr error
	err = raw.Control(func(fd uintptr) {
		credentials, peerErr = syscall.GetsockoptUcred(int(fd), syscall.SOL_SOCKET, syscall.SO_PEERCRED)
	})
	if err != nil || peerErr != nil || credentials == nil || int(credentials.Pid) != e.PeerPID || credentials.Uid != uint32(os.Geteuid()) {
		return nil, fmt.Errorf("Qwen4 connected peer mismatch")
	}
	start, err = ProcessStart(int(credentials.Pid))
	if err != nil || start != e.PeerStart {
		return nil, fmt.Errorf("Qwen4 connected peer epoch mismatch")
	}
	accepted = true
	return conn, nil
}
