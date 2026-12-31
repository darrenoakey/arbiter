package main

import (
	"context"
	"math"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

// nvidiaSMITimeout bounds every nvidia-smi exec. A driver lock makes the
// query block with no output (observed 14 minutes on 2026-09-22 while
// ltx25-denoise1 job 633b27a52464 had already finished). Callers treat a
// timeout like any other query failure: utilization -1, empty process map.
const nvidiaSMITimeout = 8 * time.Second

func runNvidiaSMI(args ...string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), nvidiaSMITimeout)
	defer cancel()
	return exec.CommandContext(ctx, "nvidia-smi", args...).Output()
}

// perProcessVRAMObservation distinguishes a complete successful device
// query (including a genuinely empty result) from a partial lower bound.
// Missing/invalid rows never establish zero usage for a particular PID.
type perProcessVRAMObservation struct {
	bytesByPID map[int]int64
	complete   bool
}

func parsePerProcessVRAM(out []byte, querySucceeded bool) perProcessVRAMObservation {
	result := perProcessVRAMObservation{bytesByPID: make(map[int]int64), complete: querySucceeded}
	if !querySucceeded || len(out) > 4*1024*1024 {
		result.complete = false
		return result
	}
	if len(strings.TrimSpace(string(out))) == 0 {
		return result
	}
	seen := make(map[int]bool)
	for idx, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		if idx >= 16384 {
			result.complete = false
			break
		}
		parts := strings.Split(line, ",")
		if len(parts) != 2 {
			result.complete = false
			continue
		}
		pid, err := strconv.Atoi(strings.TrimSpace(parts[0]))
		if err != nil || pid <= 0 {
			result.complete = false
			continue
		}
		if seen[pid] {
			result.complete = false
		}
		seen[pid] = true
		mib, err := strconv.ParseInt(strings.TrimSpace(parts[1]), 10, 64)
		if err != nil || mib < 0 || mib > math.MaxInt64/(1024*1024) {
			result.complete = false
			continue
		}
		bytes := mib * 1024 * 1024
		// Duplicate PID rows can represent separate devices or ambiguous
		// output. Without a device identity, max of valid observations is
		// a conservative lower bound, never a sum or last-row overwrite.
		if old, ok := result.bytesByPID[pid]; !ok || bytes > old {
			result.bytesByPID[pid] = bytes
		}
	}
	return result
}

func observePerProcessVRAM() perProcessVRAMObservation {
	out, err := runNvidiaSMI("--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits")
	return parsePerProcessVRAM(out, err == nil)
}

// Legacy callers receive only valid per-PID lower bounds. Authority to
// assert zero/completeness must use the typed observation above.
func GetPerProcessVRAM() map[int]int64 {
	return observePerProcessVRAM().bytesByPID
}

// GetGPUUtilization returns GPU compute utilization as a percentage (0-100).
func GetGPUUtilization() int {
	out, err := runNvidiaSMI(
		"--query-gpu=utilization.gpu",
		"--format=csv,noheader,nounits",
	)
	if err != nil {
		return -1
	}
	line := strings.TrimSpace(string(out))
	// Multi-GPU: take first line
	if idx := strings.IndexByte(line, '\n'); idx >= 0 {
		line = line[:idx]
	}
	pct, err := strconv.Atoi(strings.TrimSpace(line))
	if err != nil {
		return -1
	}
	return pct
}

// GetGPUStatusLine returns a one-line nvidia-smi snapshot for diagnostics.
func GetGPUStatusLine() string {
	out, err := runNvidiaSMI(
		"--query-gpu=utilization.gpu,power.draw,temperature.gpu",
		"--format=csv,noheader",
	)
	if err != nil {
		return ""
	}
	line := strings.TrimSpace(string(out))
	if idx := strings.IndexByte(line, '\n'); idx >= 0 {
		line = line[:idx]
	}
	return line
}
