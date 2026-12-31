package main

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"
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
	if !qwenDeletedDirectoryProof(path, deleted, 34, 12345, 34, 12345, 34, true, true, true) {
		t.Fatal("qualified kernel deletion refused")
	}
	for _, bad := range []struct {
		link            string
		dev, ino, mount uint64
		fs, dir, absent bool
	}{
		{path, 34, 12345, 34, true, true, true},
		{deleted, 34, 12346, 34, true, true, true},
		{deleted, 35, 12345, 34, true, true, true},
		{deleted, 34, 12345, 35, true, true, true},
		{deleted, 34, 12345, 34, false, true, true},
		{deleted, 34, 12345, 34, true, false, true},
		{deleted, 34, 12345, 34, true, true, false},
		{"/other (deleted)", 34, 12345, 34, true, true, true},
	} {
		if qwenDeletedDirectoryProof(path, bad.link, 34, 12345, bad.dev, bad.ino, bad.mount, bad.fs, bad.dir, bad.absent) {
			t.Fatal("incomplete deletion proof accepted", bad)
		}
	}
}
func TestQwen4ExactDeletedUnitManagerRetirement(t *testing.T) {
	name, err := newQwenUnitName()
	if err != nil {
		t.Fatal(err)
	}
	r := qwenUnitReceipt{name: name, invocation: "fedcba9876543210fedcba9876543210", cgroup: "/user.slice/user-1000.slice/user@1000.service/app.slice/" + name, mainPID: 4242}
	raw := "Id=" + name + "\nInvocationID=" + r.invocation + "\nControlGroup=\nMainPID=0\nLoadState=loaded\nActiveState=active\nSubState=exited\nTransient=yes\nType=exec\nExitType=cgroup\nRestart=no\nResult=success\n"
	if !qwenEmptyUnitMatches(r, raw, true, true) {
		t.Fatal("qualified exact deleted group state refused")
	}
	if qwenEmptyUnitMatches(r, raw, false, true) {
		t.Fatal("missing cgroup without positive deletion accepted")
	}
	if !qwenEmptyUnitMatches(r, strings.Replace(raw, "ControlGroup=\n", "ControlGroup="+r.cgroup+"\n", 1), false, true) {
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
		if qwenEmptyUnitMatches(r, bad, true, true) {
			t.Fatal("changed unit stop identity accepted")
		}
	}
}

func TestQwen4ExactSignalFailedUnitRetirement(t *testing.T) {
	name, err := newQwenUnitName()
	if err != nil {
		t.Fatal(err)
	}
	r := qwenUnitReceipt{name: name, invocation: "abcdef0123456789abcdef0123456789", cgroup: "/user.slice/user-1000.slice/user@1000.service/app.slice/" + name, mainPID: 4242}
	raw := "Id=" + name + "\nInvocationID=" + r.invocation + "\nControlGroup=\nMainPID=0\nLoadState=loaded\nActiveState=failed\nSubState=failed\nTransient=yes\nType=exec\nExitType=cgroup\nRestart=no\nResult=signal\n"
	if !qwenEmptyUnitMatches(r, raw, true, true) {
		t.Fatal("actual failed signal owner rejected")
	}
	if qwenEmptyUnitMatches(r, raw, false, true) || qwenEmptyUnitMatches(r, raw, true, false) {
		t.Fatal("failed unit accepted without exact durable deletion")
	}
	for _, bad := range []string{
		strings.Replace(raw, r.invocation, "00112233445566778899aabbccddeeff", 1),
		strings.Replace(raw, "MainPID=0", "MainPID=123", 1),
		strings.Replace(raw, "ControlGroup=\n", "ControlGroup="+r.cgroup+"\n", 1),
		strings.Replace(raw, "ActiveState=failed", "ActiveState=active", 1),
		strings.Replace(raw, "SubState=failed", "SubState=running", 1),
		strings.Replace(raw, "Result=signal", "Result=exit-code", 1),
		strings.Replace(raw, "Result=signal\n", "", 1),
		strings.Replace(raw, "Restart=no", "Restart=always", 1),
	} {
		if qwenEmptyUnitMatches(r, bad, true, true) {
			t.Fatal("unsafe failed service state accepted")
		}
	}
}

func TestQwen4ExactAbsentRetiredUnitReceipt(t *testing.T) {
	name, err := newQwenUnitName()
	if err != nil {
		t.Fatal(err)
	}
	raw := "Type=\nExitType=main\nRestart=no\nMainPID=0\nResult=success\nControlGroup=\nId=" + name + "\nLoadState=not-found\nActiveState=inactive\nSubState=dead\nTransient=no\nInvocationID=\n"
	if !qwenAbsentUnitMatches(name, raw) {
		t.Fatal("actual stopped fixture tuple refused")
	}
	for _, bad := range []string{"", strings.Replace(raw, "InvocationID=\n", "", 1),
		strings.Replace(raw, "LoadState=not-found", "LoadState=loaded", 1),
		strings.Replace(raw, "ActiveState=inactive", "ActiveState=failed", 1),
		strings.Replace(raw, "ControlGroup=\n", "ControlGroup=/foreign\n", 1),
		strings.Replace(raw, "MainPID=0", "MainPID=1", 1),
		strings.Replace(raw, "InvocationID=\n", "InvocationID=00112233445566778899aabbccddeeff\n", 1),
		strings.Replace(raw, "Type=\n", "Unknown=\n", 1),
		strings.Replace(raw, "Id="+name, "Id=another.service", 1),
	} {
		if qwenAbsentUnitMatches(name, bad) {
			t.Fatal("ambiguous unit absence accepted")
		}
	}
}

func TestQwen4RestartStopRequiresObservedManagerRetirement(t *testing.T) {
	name, err := newQwenUnitName()
	if err != nil {
		t.Fatal(err)
	}
	r := qwenUnitReceipt{name: name, invocation: "abcdef0123456789abcdef0123456789", cgroup: "/user.slice/user-1000.slice/user@1000.service/app.slice/" + name, mainPID: 4242}
	terminal := "Id=" + name + "\nInvocationID=" + r.invocation + "\nControlGroup=\nMainPID=0\nLoadState=loaded\nActiveState=failed\nSubState=failed\nTransient=yes\nType=exec\nExitType=cgroup\nRestart=no\nResult=signal\n"
	absent := "Type=\nExitType=main\nRestart=no\nMainPID=0\nResult=success\nControlGroup=\nId=" + name + "\nLoadState=not-found\nActiveState=inactive\nSubState=dead\nTransient=no\nInvocationID=\n"
	t.Run("stop then exact fresh not-found", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		shows, stops := 0, 0
		ok := qwenRecoverEmptyManager(ctx, r, func() bool { return true }, func(context.Context) (string, error) {
			shows++
			if shows == 1 {
				return terminal, nil
			}
			return absent, nil
		}, func(context.Context) error { stops++; return nil })
		if !ok || shows != 2 || stops != 1 {
			t.Fatalf("cleanup not verified: ok=%v shows=%d stops=%d", ok, shows, stops)
		}
	})
	t.Run("stop success without observed GC", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		shows, stops := 0, 0
		ok := qwenRecoverEmptyManager(ctx, r, func() bool { return true }, func(context.Context) (string, error) {
			shows++
			if shows == 2 {
				cancel()
			}
			return terminal, nil
		}, func(context.Context) error { stops++; return nil })
		if ok || shows != 2 || stops != 1 {
			t.Fatalf("stop ack inferred GC: ok=%v shows=%d stops=%d", ok, shows, stops)
		}
	})
	t.Run("manager unavailable", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		ok := qwenRecoverEmptyManager(ctx, r, func() bool { return true }, func(context.Context) (string, error) {
			cancel()
			return "", errors.New("unavailable")
		}, func(context.Context) error { t.Fatal("stop attempted without exact unit"); return nil })
		if ok {
			t.Fatal("manager failure accepted as absence")
		}
	})
	t.Run("already GC without stop", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		ok := qwenRecoverEmptyManager(ctx, r, func() bool { return true }, func(context.Context) (string, error) { return absent, nil },
			func(context.Context) error { t.Fatal("stopped a non-existent unit"); return nil })
		if !ok {
			t.Fatal("explicit not-found not recognized")
		}
	})
	t.Run("kernel path reappeared", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		count := 0
		ok := qwenRecoverEmptyManager(ctx, r, func() bool { count++; return count == 1 }, func(context.Context) (string, error) { return absent, nil },
			func(context.Context) error { t.Fatal("stop attempted after path reappeared"); return nil })
		if ok {
			t.Fatal("manager absence assumed kernel absence")
		}
	})
}
