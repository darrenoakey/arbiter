//go:build !linux

package main

import "arbiter/internal/ninferpeer"

func readNativeNInferCredential(ninferpeer.Endpoint, ninferpeer.ManagedWitness) (string, error) {
	return "", errNativeNInferUnavailable
}
