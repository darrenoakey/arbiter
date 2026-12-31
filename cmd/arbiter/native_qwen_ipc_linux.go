//go:build linux

package main

import (
	"arbiter/internal/qwen4peer"
	"errors"
)

func verifyNativeQwenManagedChild(e qwen4peer.Endpoint, u *qwenManagedUnit) error {
	if u == nil || qwen4peer.VerifyChild(e, u.receipt.mainPID, u.mainStart) != nil {
		return errors.New("native Qwen managed child unavailable")
	}
	group, ok := procCgroup(e.PeerPID)
	if !ok || group != "0::"+u.receipt.cgroup {
		return errors.New("native Qwen child outside retained managed unit")
	}
	return qwen4peer.VerifyChild(e, u.receipt.mainPID, u.mainStart)
}
