package main

import (
	"strings"
	"testing"
)

func TestQwen4SystemdUnitExactPolicy(t *testing.T) {
	name, err := newQwenUnitName()
	if err != nil || !validQwenUnitName(name) {
		t.Fatal("unit random identity", err)
	}
	args, err := qwenSystemdArgs(name, "/tmp/arbiter/vllm-chat-worker", "/tmp/arbiter", []string{"HOME=/tmp", "VLLM_MODEL=/tmp/model", "HTTPS_PROXY=secret"})
	if err != nil {
		t.Fatal(err)
	}
	joined := strings.Join(args, "\n")
	for _, want := range []string{"--user", "--pipe", "--wait", "--service-type=exec", "--property=ExitType=cgroup", "--property=KillMode=control-group", "--property=Delegate=no", "--property=Restart=no", "--expand-environment=no", "/usr/bin/env\n-i", "VLLM_MODEL=/tmp/model"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("missing %q", want)
		}
	}
	if strings.Contains(joined, "secret") || strings.Contains(joined, "--scope") {
		t.Fatal("proxy or alternate scope escaped fixed unit")
	}
	if _, err := qwenSystemdArgs(name, "/bin/sleep", "/tmp/arbiter", nil); err == nil {
		t.Fatal("arbitrary executable")
	}
	if _, err := qwenSystemdArgs(name, "/tmp/arbiter/vllm-chat-worker", "/tmp/arbiter", []string{"HOME=%n"}); err == nil {
		t.Fatal("systemd specifier")
	}
}

func TestQwen4SystemdReceiptRejectsUnownedOrChanged(t *testing.T) {
	name, err := newQwenUnitName()
	if err != nil {
		t.Fatal(err)
	}
	raw := "Id=" + name + "\nInvocationID=00112233445566778899aabbccddeeff\nControlGroup=/user.slice/user-1000.slice/user@1000.service/app.slice/" + name + "\nMainPID=1234\nLoadState=loaded\nActiveState=active\nSubState=running\nTransient=yes\nType=exec\nExitType=cgroup\nKillMode=control-group\nDelegate=no\nRestart=no\nSendSIGKILL=yes\n"
	r, err := parseQwenUnitReceipt(name, 1000, raw)
	if err != nil || r.mainPID != 1234 {
		t.Fatal("valid receipt", err)
	}
	for _, bad := range []string{strings.Replace(raw, "Delegate=no", "Delegate=yes", 1), strings.Replace(raw, "ExitType=cgroup", "ExitType=main", 1), strings.Replace(raw, "MainPID=1234", "MainPID=0", 1), strings.Replace(raw, "user-1000.slice", "user-1001.slice", 1), raw + "Id=" + name + "\n", strings.Replace(raw, "app.slice/"+name, "auto.service", 1), strings.Replace(raw, "Restart=no", "Restart=always", 1)} {
		if _, err := parseQwenUnitReceipt(name, 1000, bad); err == nil {
			t.Fatal("unsafe receipt accepted")
		}
	}
}

func TestQwen4PinnedDeletedCgroupProof(t *testing.T) {
	path := "/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/arbiter-qwen4-00112233445566778899aabbccddeeff.service"
	deleted := path + " (deleted)"
	if !qwenDeletedDirectoryProof(path, deleted, 34, 19155, 34, 19155, 34, true, true, true) {
		t.Fatal("qualified kernel deletion refused")
	}
	for _, bad := range []struct {
		link            string
		dev, ino, mount uint64
		fs, dir, absent bool
	}{
		{path, 34, 19155, 34, true, true, true},
		{deleted, 34, 19156, 34, true, true, true},
		{deleted, 35, 19155, 34, true, true, true},
		{deleted, 34, 19155, 35, true, true, true},
		{deleted, 34, 19155, 34, false, true, true},
		{deleted, 34, 19155, 34, true, false, true},
		{deleted, 34, 19155, 34, true, true, false},
		{"/other (deleted)", 34, 19155, 34, true, true, true},
	} {
		if qwenDeletedDirectoryProof(path, bad.link, 34, 19155, bad.dev, bad.ino, bad.mount, bad.fs, bad.dir, bad.absent) {
			t.Fatal("incomplete deletion proof accepted", bad)
		}
	}
}
func TestQwen4ExactDeletedUnitManagerRetirement(t *testing.T) {
	name, err := newQwenUnitName()
	if err != nil {
		t.Fatal(err)
	}
	r := qwenUnitReceipt{name: name, invocation: "dbe3dfcb0c40494c9fb031bec0011662", cgroup: "/user.slice/user-1000.slice/user@1000.service/app.slice/" + name, mainPID: 194143}
	raw := "Id=" + name + "\nInvocationID=" + r.invocation + "\nControlGroup=\nMainPID=0\nLoadState=loaded\nActiveState=active\nSubState=exited\nTransient=yes\nType=exec\nExitType=cgroup\nRestart=no\n"
	if !qwenEmptyUnitMatches(r, raw, true) {
		t.Fatal("qualified exact deleted group state refused")
	}
	if qwenEmptyUnitMatches(r, raw, false) {
		t.Fatal("missing cgroup without positive deletion accepted")
	}
	if !qwenEmptyUnitMatches(r, strings.Replace(raw, "ControlGroup=\n", "ControlGroup="+r.cgroup+"\n", 1), false) {
		t.Fatal("populated=0 same-group unit refused")
	}
	for _, bad := range []string{
		strings.Replace(raw, r.invocation, "00112233445566778899aabbccddeeff", 1),
		strings.Replace(raw, "MainPID=0", "MainPID=123", 1),
		strings.Replace(raw, "Restart=no", "Restart=always", 1),
		strings.Replace(raw, "SubState=exited", "SubState=running", 1),
		strings.Replace(raw, "ControlGroup=\n", "ControlGroup=/foreign\n", 1),
		strings.Replace(raw, "ControlGroup=\n", "Unknown=\n", 1),
	} {
		if qwenEmptyUnitMatches(r, bad, true) {
			t.Fatal("changed unit stop identity accepted")
		}
	}
}
