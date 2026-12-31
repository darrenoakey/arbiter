//go:build !linux

package qwen4peer

import (
	"context"
	"fmt"
	"net"
)

func ProcessStart(int) (string, error) {
	return "", fmt.Errorf("Qwen4 peer verification requires Linux")
}
func DialContext(context.Context, Endpoint) (net.Conn, error) {
	return nil, fmt.Errorf("Qwen4 peer verification requires Linux")
}

func VerifyChild(Endpoint, int, string) error {
	return fmt.Errorf("Qwen4 peer verification requires Linux")
}
