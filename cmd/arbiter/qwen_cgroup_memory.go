package main

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

type qwenCgroupMember struct {
	pid          int
	group, birth string
}

type qwenMemorySample struct {
	pid                 int // actual verified MainPID, or zero when exited/unverified
	vramGB, rssGB       float64
	vramKnown, rssKnown bool
	bound               bool
	members             map[int]qwenCgroupMember
}

// Pure bounded parser; Linux documents cgroup.procs may include duplicate
// PIDs during concurrent movement. Deduplicate, never count one PID twice.
func parseQwenCgroupPIDs(data string, limit int) ([]int, error) {
	seen := map[int]bool{}
	out := make([]int, 0)
	for _, f := range strings.Fields(data) {
		p, e := strconv.Atoi(f)
		if e != nil || p <= 1 {
			return nil, fmt.Errorf("invalid cgroup member PID")
		}
		if !seen[p] {
			if len(out) >= limit {
				return nil, fmt.Errorf("cgroup member limit exceeded")
			}
			seen[p] = true
			out = append(out, p)
		}
	}
	return out, nil
}

func (inst *Instance) qwenMemoryLocked(observation perProcessVRAMObservation, withRSS bool) qwenMemorySample {
	launch := inst.qwenLaunched
	if launch == nil || launch.managed == nil || launch.managed.dir == nil {
		return qwenMemorySample{}
	}
	return launch.managed.memorySample(inst.projectRoot, observation, withRSS)
}

// Do not disclose the systemd-run stdio launcher's PID as the worker.
// A bound engine cgroup can remain meaningful after MainPID disappears.
func (inst *Instance) qwenMainPIDLocked() int {
	launch := inst.qwenLaunched
	if launch == nil || launch.managed == nil || !launch.managed.current(inst.projectRoot+"/"+managedWorkerForModel(inst.ModelID)) {
		return 0
	}
	return launch.managed.receipt.mainPID
}
func qwenBookedFloor(sample qwenMemorySample, held bool, booked float64) float64 {
	floor := 0.0
	if held {
		floor = booked
	}
	if sample.vramKnown || sample.vramGB > 0 {
		return max(floor, sample.vramGB)
	}
	return floor
}

// Capture native kernel membership before the shared NVIDIA query. The
// before/after PID birth sets and actual launch pointer must agree; a reused
// numeric PID cannot turn an unrelated earlier GPU sample into pressure.
type qwenGPUWitness struct {
	launch  *qwenWorkerLaunch
	members map[int]qwenCgroupMember
}
type qwenGPUWitnesses map[*Instance]qwenGPUWitness

func qwenSameMembers(a, b map[int]qwenCgroupMember) bool {
	if len(a) != len(b) {
		return false
	}
	for pid, v := range a {
		if b[pid] != v {
			return false
		}
	}
	return true
}
func (m *InstanceManager) captureQwenGPUWitnesses() qwenGPUWitnesses {
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := qwenGPUWitnesses{}
	for _, inst := range m.instances {
		if !isManagedNativeModel(inst.ModelID) {
			continue
		}
		inst.mu.Lock()
		launch := inst.qwenLaunched
		if launch != nil && launch.managed != nil && launch.managed.dir != nil {
			if members, err := launch.managed.members(); err == nil {
				out[inst] = qwenGPUWitness{launch, members}
			}
		}
		inst.mu.Unlock()
	}
	return out
}
func qwenCheckGPUWitnessLocked(inst *Instance, s qwenMemorySample, witnesses []qwenGPUWitnesses) qwenMemorySample {
	if len(witnesses) == 0 {
		return s
	} // synthetic callers only
	w, ok := witnesses[0][inst]
	if !ok || w.launch != inst.qwenLaunched || !qwenSameMembers(w.members, s.members) {
		s.vramKnown = false
		s.vramGB = 0
	}
	return s
}

// A query is complete only when the command and every row were valid.
// Membership-filtered positive values remain conservative lower bounds
// when an unrelated row is malformed; absent rows are not known zero.
func qwenMemberVRAM(observation perProcessVRAMObservation, members map[int]qwenCgroupMember) (bytes int64, complete bool) {
	complete = observation.complete
	for pid := range members {
		v := observation.bytesByPID[pid]
		if v < 0 {
			complete = false
			continue
		}
		if bytes > math.MaxInt64-v {
			complete = false
			bytes = math.MaxInt64
			continue
		}
		bytes += v
	}
	return
}
