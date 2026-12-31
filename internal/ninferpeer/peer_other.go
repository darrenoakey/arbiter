//go:build !linux

package ninferpeer

import (
	"context"
	"errors"
	"net"
)

func CaptureWorker() (ManagedWitness, error) {
	return ManagedWitness{}, errors.New("native NInfer managed identity requires Linux")
}

func CaptureEndpoint(string, int, ManagedWitness) (Endpoint, error) {
	return Endpoint{}, errors.New("native NInfer managed identity requires Linux")
}

func Verify(Endpoint, ManagedWitness) error {
	return errors.New("native NInfer managed identity requires Linux")
}

func DialContext(context.Context, Endpoint, ManagedWitness) (net.Conn, error) {
	return nil, errors.New("native NInfer peer verification requires Linux")
}
