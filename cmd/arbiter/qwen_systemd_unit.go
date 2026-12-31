package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// A unit name is generated once per process generation; never caller-selected.
const (
	managedQwenWorker   = "vllm-chat-worker"
	managedNInferWorker = "ninfer-chat-worker"
)

// The unit namespace is the durable backend discriminator. Keep the v1
// ledger schema and Qwen names byte-compatible; never accept an arbitrary
// executable or reuse a Qwen identity for NInfer.
func managedWorkerForUnit(name string) string {
	for _, pair := range [...]struct{ prefix, worker string }{
		{"arbiter-qwen4-", managedQwenWorker}, {"arbiter-ninfer-", managedNInferWorker},
	} {
		if strings.HasPrefix(name, pair.prefix) && strings.HasSuffix(name, ".service") &&
			validQwenInvocation(strings.TrimSuffix(strings.TrimPrefix(name, pair.prefix), ".service")) {
			return pair.worker
		}
	}
	return ""
}

func newManagedUnitName(worker string) (string, error) {
	var prefix string
	switch worker {
	case managedQwenWorker:
		prefix = "arbiter-qwen4-"
	case managedNInferWorker:
		prefix = "arbiter-ninfer-"
	default:
		return "", fmt.Errorf("unsupported managed worker")
	}
	var nonce [16]byte
	if _, err := rand.Read(nonce[:]); err != nil {
		return "", err
	}
	return prefix + hex.EncodeToString(nonce[:]) + ".service", nil
}
func newQwenUnitName() (string, error)      { return newManagedUnitName(managedQwenWorker) }
func validQwenUnitName(name string) bool    { return managedWorkerForUnit(name) == managedQwenWorker }
func validManagedUnitName(name string) bool { return managedWorkerForUnit(name) != "" }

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
	if !validManagedUnitName(unit) || !filepath.IsAbs(worker) || !filepath.IsAbs(dir) ||
		filepath.Clean(worker) != worker || filepath.Clean(dir) != dir ||
		worker != filepath.Join(dir, managedWorkerForUnit(unit)) {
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
	return validManagedUnitName(name) && strings.HasPrefix(group, prefix) && filepath.Clean(group) == group && filepath.Base(group) == name
}

func parseQwenUnitReceipt(unit string, uid int, raw string) (qwenUnitReceipt, error) {
	bad := func() (qwenUnitReceipt, error) {
		return qwenUnitReceipt{}, fmt.Errorf("Qwen managed unit identity/policy not verified")
	}
	if !validManagedUnitName(unit) || len(raw) > 8192 {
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
	cgroupDevice, cgroupInode uint64                // exact identity captured from the live pinned cgroup2fs directory
	emptyRecord               *qwenGenerationRecord // only set after exact ledger markEmpty fsync succeeds
}

func qwenManagedCommand(worker *exec.Cmd) (*exec.Cmd, *qwenManagedUnit, error) {
	if len(worker.Args) != 1 {
		return nil, nil, fmt.Errorf("unexpected Qwen worker arguments")
	}
	if err := checkQwenSystemdRuntime(); err != nil {
		return nil, nil, err
	}
	name, err := newManagedUnitName(filepath.Base(worker.Path))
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
var qwenEmptyUnitProperties = []string{"Id", "InvocationID", "ControlGroup", "MainPID", "LoadState", "ActiveState", "SubState", "Transient", "Type", "ExitType", "Restart", "Result"}

func (u *qwenManagedUnit) durableEmptyMatches() bool {
	if u == nil || u.emptyRecord == nil {
		return false
	}
	r := u.emptyRecord
	return qwenRecordValid(*r) && r.Phase == "empty" && r.Name == u.name && r.Name == u.receipt.name &&
		r.Invocation == u.receipt.invocation && r.Cgroup == u.receipt.cgroup &&
		r.MainPID == u.receipt.mainPID && r.MainStart == u.mainStart &&
		r.Device == u.cgroupDevice && r.Inode == u.cgroupInode
}

// Parse exact bounded manager properties; omitted empty-valued fields
// and unexpected/duplicate keys are never equivalent to a receipt.
func qwenParseEmptyUnitFields(raw string) (map[string]string, bool) {
	if len(raw) > 8192 {
		return nil, false
	}
	expectedKeys := make(map[string]bool)
	for _, key := range qwenEmptyUnitProperties {
		expectedKeys[key] = true
	}
	fields := map[string]string{}
	for _, line := range strings.Split(strings.TrimSuffix(raw, "\n"), "\n") {
		k, v, ok := strings.Cut(line, "=")
		if !ok || !expectedKeys[k] {
			return nil, false
		}
		if _, dup := fields[k]; dup {
			return nil, false
		}
		fields[k] = v
	}
	return fields, len(fields) == len(qwenEmptyUnitProperties)
}

func qwenEmptyUnitMatches(r qwenUnitReceipt, raw string, deleted, durableEmpty bool) bool {
	if !validManagedUnitName(r.name) || !validQwenInvocation(r.invocation) {
		return false
	}
	fields, ok := qwenParseEmptyUnitFields(raw)
	if !ok {
		return false
	}

	expectedGroup := r.cgroup
	if deleted {
		expectedGroup = ""
	}
	normalExit := fields["ActiveState"] == "active" && fields["SubState"] == "exited" && fields["Result"] == "success"
	// A killed cgroup's native service may be failed/signal, not
	// active/exited. Accept only the actual qualified terminal state,
	// after the exact kernel deletion and durable empty receipt.
	signalExit := deleted && durableEmpty && fields["ActiveState"] == "failed" && fields["SubState"] == "failed" && fields["Result"] == "signal"
	return len(fields) == len(qwenEmptyUnitProperties) &&
		(normalExit || signalExit) && fields["Id"] == r.name && fields["InvocationID"] == r.invocation && fields["ControlGroup"] == expectedGroup &&
		fields["MainPID"] == "0" && fields["LoadState"] == "loaded" &&
		fields["Transient"] == "yes" && fields["Type"] == "exec" && fields["ExitType"] == "cgroup" && fields["Restart"] == "no"
}

// Actual systemd255 positively reports this exact tuple after the
// transient unit has stopped and been garbage collected. No command
// error, blank output, missing field or another unit is absence proof.
func qwenAbsentUnitMatches(name, raw string) bool {
	if !validManagedUnitName(name) {
		return false
	}
	fields, ok := qwenParseEmptyUnitFields(raw)
	return ok && fields["Id"] == name && fields["LoadState"] == "not-found" &&
		fields["ActiveState"] == "inactive" && fields["SubState"] == "dead" &&
		fields["MainPID"] == "0" && fields["ControlGroup"] == "" && fields["InvocationID"] == "" &&
		fields["Transient"] == "no" && fields["Type"] == "" && fields["ExitType"] == "main" && fields["Restart"] == "no" && fields["Result"] == "success"
}

// Recovery of a previously fsynced empty generation requires an observed
// manager retirement, not merely a successful stop command. Stop at most
// once, then only observe the same generated unit until it is explicitly
// not-found. Caller supplies exact original kernel absence and fixed
// manager operations under a bounded context.
func qwenRecoverEmptyManager(ctx context.Context, r qwenUnitReceipt,
	originalAbsent func() bool, show func(context.Context) (string, error), stop func(context.Context) error) bool {
	stopped := false
	for {
		if ctx.Err() != nil || !originalAbsent() {
			return false
		}
		raw, err := show(ctx)
		if err == nil && qwenAbsentUnitMatches(r.name, raw) {
			return originalAbsent()
		}
		if !stopped && err == nil && qwenEmptyUnitMatches(r, raw, true, true) {
			if !originalAbsent() || ctx.Err() != nil {
				return false
			}
			if stop(ctx) != nil {
				return false
			}
			stopped = true
			continue // fresh manager read; successful stop is not proof of GC
		}
		select {
		case <-ctx.Done():
			return false
		case <-time.After(100 * time.Millisecond):
		}
	}
}
