package main

import "testing"

func TestQwen4CgroupTelemetryPureBoundaries(t *testing.T) {
	p, e := parseQwenCgroupPIDs("123\n456\n123\n", 2)
	if e != nil || len(p) != 2 || p[0] != 123 || p[1] != 456 {
		t.Fatal("cgroup duplicate/ordering", p, e)
	}
	for _, bad := range []string{"0", "1", "bad", "2 3 4"} {
		if _, e := parseQwenCgroupPIDs(bad, 2); e == nil {
			t.Fatalf("invalid membership %q accepted", bad)
		}
	}
	if qwenBookedFloor(qwenMemorySample{}, true, 85) != 85 ||
		qwenBookedFloor(qwenMemorySample{vramKnown: true, vramGB: 30}, true, 85) != 85 ||
		qwenBookedFloor(qwenMemorySample{vramKnown: true, vramGB: 95}, true, 85) != 95 {
		t.Fatal("booked floor lost or double counted")
	}
	if _, ok := pickEmergencyVictim([]instanceMemSnapshot{{managed: true, TreeVRAMGB: 0, ConfiguredGB: 85}}); ok {
		t.Fatal("unknown managed telemetry became kill authority")
	}
}
func TestQwen4WrapperPIDNeverAttributed(t *testing.T) {
	m, inst, _ := qwenWarmFixture(t)
	if inst.PID() != 0 {
		t.Fatal("unverified wrapper PID reported")
	}
	if !m.ReserveMemoryFor(inst, inst.memoryGB) {
		t.Fatal("fixture reserve")
	}
	m.mu.RLock()
	actual, pressure, partial := m.vramObservationsLocked(perProcessVRAMObservation{bytesByPID: map[int]int64{1: 123456}})
	m.mu.RUnlock()
	if actual != 0 || pressure != inst.memoryGB || !partial {
		t.Fatal("wrapper/unknown attribution", actual, pressure, partial)
	}
	if freed := m.ShrinkReservationFor(inst, 10); freed != 0 || m.usedGB != inst.memoryGB {
		t.Fatal("telemetry shrank reviewed booked floor")
	}
}

func TestQwen4GPUSampleRejectsChangedPIDBirth(t *testing.T) {
	_, inst, _ := qwenWarmFixture(t)
	members := map[int]qwenCgroupMember{123: {pid: 123, group: "/owned", birth: "100"}}
	witness := qwenGPUWitnesses{inst: {launch: inst.qwenLaunched, members: members}}
	s := qwenMemorySample{vramKnown: true, vramGB: 30, members: members}
	if !qwenCheckGPUWitnessLocked(inst, s, []qwenGPUWitnesses{witness}).vramKnown {
		t.Fatal("matching witness rejected")
	}
	s.members = map[int]qwenCgroupMember{123: {pid: 123, group: "/owned", birth: "101"}}
	if got := qwenCheckGPUWitnessLocked(inst, s, []qwenGPUWitnesses{witness}); got.vramKnown || got.vramGB != 0 {
		t.Fatal("reused PID accepted as old GPU observation")
	}
}
