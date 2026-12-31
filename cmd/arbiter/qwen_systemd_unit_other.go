//go:build !linux

package main

import "fmt"

func checkQwenSystemdRuntime() error               { return fmt.Errorf("Qwen managed worker requires Linux systemd") }
func (u *qwenManagedUnit) bind(string) error       { return checkQwenSystemdRuntime() }
func (u *qwenManagedUnit) current(string) bool     { return false }
func (u *qwenManagedUnit) killAndProveEmpty() bool { return false }

func (u *qwenManagedUnit) stopEmptyUnit() bool                                       { return false }
func qwenBootID() (string, error)                                                    { return "", checkQwenSystemdRuntime() }
func recoverQwenGeneration(qwenGenerationRecord, string, *qwenGenerationLedger) bool { return false }

func recoverQwenEmptyGeneration(qwenGenerationRecord) bool { return false }
