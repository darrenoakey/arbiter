//go:build !linux

package main

import "fmt"

func (u *qwenManagedUnit) memorySample(string, perProcessVRAMObservation, bool) qwenMemorySample {
	return qwenMemorySample{}
}
func (u *qwenManagedUnit) freshMemorySample(string) qwenMemorySample { return qwenMemorySample{} }

func (u *qwenManagedUnit) members() (map[int]qwenCgroupMember, error) {
	return nil, fmt.Errorf("unsupported cgroup telemetry")
}
