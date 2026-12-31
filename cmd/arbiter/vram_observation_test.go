package main

import (
	"strconv"
	"testing"
)

func TestQwen4VRAMQueryCompleteness(t *testing.T) {
	const mib = 1024 * 1024
	cases := []struct {
		name, input  string
		ok, complete bool
		want         int64
	}{
		{"success empty", "", true, true, 0},
		{"success valid", "22, 0\n33, 12", true, true, 0},
		{"unrelated valid plus NA", "22, N/A\n33, 12", true, false, 0},
		{"partial positive", "22, 8\n33, N/A", true, false, 8 * mib},
		{"duplicate keep max", "22, 8\n22, 2", true, false, 8 * mib},
		{"duplicate identical still partial", "22, 8\n22, 8", true, false, 8 * mib},
		{"malformed", "22, 8\ninvalid", true, false, 8 * mib},
		{"negative", "22, -1", true, false, 0},
		{"overflow", "22, " + strconv.FormatUint(^uint64(0)>>1, 10), true, false, 0},
		{"command failed", "22, 8", false, false, 0},
	}
	members := map[int]qwenCgroupMember{22: {pid: 22, group: "/owned", birth: "100"}}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			o := parsePerProcessVRAM([]byte(c.input), c.ok)
			b, known := qwenMemberVRAM(o, members)
			if b != c.want || known != c.complete || o.complete != c.complete {
				t.Fatalf("got bytes %d complete %v query %v", b, known, o.complete)
			}
		})
	}
}
func TestQwen4PartialPositiveOnlyGuardianAndFloor(t *testing.T) {
	if qwenBookedFloor(qwenMemorySample{vramKnown: false, vramGB: 95}, true, 85) != 95 {
		t.Fatal("positive lower bound lost")
	}
	if qwenBookedFloor(qwenMemorySample{vramKnown: false}, true, 85) != 85 {
		t.Fatal("unknown lost booked floor")
	}
	if _, ok := pickEmergencyVictim([]instanceMemSnapshot{{managed: true, TreeVRAMGB: 2, ConfiguredGB: 85}}); !ok {
		t.Fatal("verified positive lower bound unavailable to emergency selection")
	}
	if _, ok := pickEmergencyVictim([]instanceMemSnapshot{{managed: true, ConfiguredGB: 85}}); ok {
		t.Fatal("unknown zero became kill authority")
	}
}
