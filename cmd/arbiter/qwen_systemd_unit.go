package main

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
)

// A unit name is generated once per process generation; never caller-selected.
func newQwenUnitName() (string, error) {
	var nonce [16]byte
	if _, err := rand.Read(nonce[:]); err != nil {
		return "", err
	}
	return "arbiter-qwen4-" + hex.EncodeToString(nonce[:]) + ".service", nil
}
func validQwenUnitName(name string) bool {
	const prefix = "arbiter-qwen4-"
	const suffix = ".service"
	if !strings.HasPrefix(name, prefix) || !strings.HasSuffix(name, suffix) {
		return false
	}
	id := strings.TrimSuffix(strings.TrimPrefix(name, prefix), suffix)
	return validQwenInvocation(id)
}
func validQwenInvocation(id string) bool {
	if len(id) != 32 || strings.ToLower(id) != id || id == strings.Repeat("0", 32) {
		return false
	}
	_, err := hex.DecodeString(id)
	return err == nil
}

// No caller-controlled bus address, dynamic loader environment or PATH.
// The actual UID's ordinary systemd user manager is the only authority.
func qwenManagerEnv(uid int) []string {
	runtimeDir := "/run/user/" + strconv.Itoa(uid)
	return []string{"PATH=/usr/bin:/bin", "LANG=C", "LC_ALL=C", "XDG_RUNTIME_DIR=" + runtimeDir, "DBUS_SESSION_BUS_ADDRESS=unix:path=" + runtimeDir + "/bus"}
}

// systemd-run 255 supports disabling its environment substitution. Reject
// percent expansion/control characters explicitly, and use env -i for the
// actual fixed worker, not a shell or a generic command runner.
func qwenSystemdArgs(unit, worker, dir string, env []string) ([]string, error) {
	if !validQwenUnitName(unit) || !filepath.IsAbs(worker) || !filepath.IsAbs(dir) ||
		filepath.Clean(worker) != worker || filepath.Clean(dir) != dir ||
		worker != filepath.Join(dir, "vllm-chat-worker") {
		return nil, fmt.Errorf("invalid Qwen managed unit/worker")
	}
	for _, field := range append([]string{worker, dir}, env...) {
		if strings.ContainsAny(field, "%\x00\r\n") {
			return nil, fmt.Errorf("unsupported systemd argument value")
		}
	}
	args := []string{"--user", "--quiet", "--pipe", "--wait", "--service-type=exec", "--expand-environment=no",
		"--unit=" + unit, "--working-directory=" + dir,
		"--property=ExitType=cgroup", "--property=KillMode=control-group", "--property=Delegate=no",
		"--property=Restart=no", "--property=SendSIGKILL=yes", "--property=TimeoutStopSec=35s",
		"--property=RemainAfterExit=yes", "--property=OOMScoreAdjust=500",
		// User-service manager environment is not the worker environment.
		"--property=UnsetEnvironment=LD_PRELOAD LD_LIBRARY_PATH LD_AUDIT BASH_ENV ENV",
		"--", "/usr/bin/env", "-i"}
	for _, entry := range env {
		key, _, ok := strings.Cut(entry, "=")
		if !ok || key == "" || strings.HasPrefix(key, "-") {
			return nil, fmt.Errorf("invalid worker environment")
		}
		// Qwen is offline; do not place inherited proxy credentials in the
		// managed service's introspectable command line.
		switch strings.ToLower(key) {
		case "http_proxy", "https_proxy", "all_proxy", "no_proxy":
			continue
		}
		args = append(args, entry)
	}
	return append(args, worker), nil
}

type qwenUnitReceipt struct {
	name, invocation, cgroup string
	mainPID                  int
}

var qwenUnitProperties = []string{"Id", "InvocationID", "ControlGroup", "MainPID", "LoadState", "ActiveState", "SubState", "Transient", "Type", "ExitType", "KillMode", "Delegate", "Restart", "SendSIGKILL"}

func validQwenControlGroup(name string, uid int, group string) bool {
	uidText := strconv.Itoa(uid)
	prefix := "/user.slice/user-" + uidText + ".slice/user@" + uidText + ".service/"
	return validQwenUnitName(name) && strings.HasPrefix(group, prefix) && filepath.Clean(group) == group && filepath.Base(group) == name
}

func parseQwenUnitReceipt(unit string, uid int, raw string) (qwenUnitReceipt, error) {
	bad := func() (qwenUnitReceipt, error) {
		return qwenUnitReceipt{}, fmt.Errorf("Qwen managed unit identity/policy not verified")
	}
	if !validQwenUnitName(unit) || len(raw) > 8192 {
		return bad()
	}
	expected := map[string]bool{}
	for _, p := range qwenUnitProperties {
		expected[p] = true
	}
	fields := map[string]string{}
	for _, line := range strings.Split(strings.TrimSuffix(raw, "\n"), "\n") {
		k, v, ok := strings.Cut(line, "=")
		if !ok || !expected[k] {
			return bad()
		}
		if _, dup := fields[k]; dup {
			return bad()
		}
		fields[k] = v
	}
	if len(fields) != len(expected) {
		return bad()
	}
	pid, err := strconv.Atoi(fields["MainPID"])
	group := fields["ControlGroup"]
	if err != nil || pid <= 1 || fields["Id"] != unit || !validQwenInvocation(fields["InvocationID"]) ||
		!validQwenControlGroup(unit, uid, group) ||
		fields["LoadState"] != "loaded" || fields["ActiveState"] != "active" || fields["SubState"] != "running" ||
		fields["Transient"] != "yes" || fields["Type"] != "exec" || fields["ExitType"] != "cgroup" ||
		fields["KillMode"] != "control-group" || fields["Delegate"] != "no" ||
		fields["Restart"] != "no" || fields["SendSIGKILL"] != "yes" {
		return bad()
	}
	return qwenUnitReceipt{unit, fields["InvocationID"], group, pid}, nil
}

// The actual service worker is MainPID, not the systemd-run stdio launcher.
// The native UDS peer validator consumes this exact retained PID and birth.
type qwenManagedUnit struct {
	name                      string
	receipt                   qwenUnitReceipt
	mainStart                 string
	dir                       *os.File
	cgroupDevice, cgroupInode uint64 // exact identity captured from the live pinned cgroup2fs directory
}

func qwenManagedCommand(worker *exec.Cmd) (*exec.Cmd, *qwenManagedUnit, error) {
	if len(worker.Args) != 1 {
		return nil, nil, fmt.Errorf("unexpected Qwen worker arguments")
	}
	if err := checkQwenSystemdRuntime(); err != nil {
		return nil, nil, err
	}
	name, err := newQwenUnitName()
	if err != nil {
		return nil, nil, err
	}
	args, err := qwenSystemdArgs(name, worker.Path, worker.Dir, worker.Env)
	if err != nil {
		return nil, nil, err
	}
	cmd := exec.Command("/usr/bin/systemd-run", args...)
	cmd.Dir = worker.Dir
	cmd.Env = qwenManagerEnv(os.Geteuid())
	return cmd, &qwenManagedUnit{name: name}, nil
}

// Linux's cgroup-v2 node removal requires no live tasks or live children,
// and the dying node cannot accept migrations. kernfs directory link
// counts are synthetic (subdirs+2); nlink is intentionally NOT authority.
// Require the kernel's exact deleted-dentry path for the previously bound
// inode, the same cgroup2fs mount/device, and exact original lookup ENOENT.
func qwenDeletedDirectoryProof(expected, link string, beforeDevice, beforeInode, afterDevice, afterInode, mountDevice uint64, cgroupFS, dir, originalAbsent bool) bool {
	return expected != "" && link == expected+" (deleted)" &&
		beforeDevice != 0 && beforeInode != 0 && afterDevice == beforeDevice && afterInode == beforeInode && mountDevice == beforeDevice &&
		cgroupFS && dir && originalAbsent
}

// Verification-only manager identity after the physical kernel proof. The
// qualified systemd255 service remains active/exited with MainPID=0 and
// the same InvocationID; it clears ControlGroup after removing its node.
var qwenEmptyUnitProperties = []string{"Id", "InvocationID", "ControlGroup", "MainPID", "LoadState", "ActiveState", "SubState", "Transient", "Type", "ExitType", "Restart"}

func qwenEmptyUnitMatches(r qwenUnitReceipt, raw string, deleted bool) bool {
	if len(raw) > 8192 || !validQwenUnitName(r.name) || !validQwenInvocation(r.invocation) {
		return false
	}
	expectedKeys := make(map[string]bool)
	for _, key := range qwenEmptyUnitProperties {
		expectedKeys[key] = true
	}

	fields := map[string]string{}
	for _, line := range strings.Split(strings.TrimSuffix(raw, "\n"), "\n") {
		k, v, ok := strings.Cut(line, "=")
		if !ok || !expectedKeys[k] {
			return false
		}
		if _, dup := fields[k]; dup {
			return false
		}
		fields[k] = v
	}
	expectedGroup := r.cgroup
	if deleted {
		expectedGroup = ""
	}
	return len(fields) == len(qwenEmptyUnitProperties) &&
		fields["Id"] == r.name && fields["InvocationID"] == r.invocation && fields["ControlGroup"] == expectedGroup &&
		fields["MainPID"] == "0" && fields["LoadState"] == "loaded" && fields["ActiveState"] == "active" && fields["SubState"] == "exited" &&
		fields["Transient"] == "yes" && fields["Type"] == "exec" && fields["ExitType"] == "cgroup" && fields["Restart"] == "no"
}
