//go:build !linux

package main

import (
	"arbiter/internal/qwen4peer"
	"errors"
)

func verifyNativeQwenManagedChild(qwen4peer.Endpoint, *qwenManagedUnit) error {
	return errors.New("native Qwen managed child requires Linux")
}
