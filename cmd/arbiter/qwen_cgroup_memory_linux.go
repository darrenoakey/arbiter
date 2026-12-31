//go:build linux

package main

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"golang.org/x/sys/unix"
)

const qwenCgroupPIDLimit = 4096
const qwenCgroupDirLimit = 128

func qwenReadSmallAt(dir int, name string, maxBytes int) ([]byte, error) {
	fd, err := unix.Openat(dir, name, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	f := os.NewFile(uintptr(fd), name)
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, int64(maxBytes+1)))
	if err != nil || len(data) > maxBytes {
		return nil, fmt.Errorf("bounded cgroup read failed")
	}
	return data, nil
}

// Start at the retained kernel directory, never reopen a caller-specified
// path. Recursively include nested cgroups; reparenting does not change
// cgroup membership. Directory/PID limits are hard; any incomplete
// snapshot is unknown, rather than a zero memory reading.
func (u *qwenManagedUnit) members() (map[int]qwenCgroupMember, error) {
	if u == nil || u.dir == nil {
		return nil, fmt.Errorf("unbound Qwen cgroup")
	}
	root := int(u.dir.Fd())
	var fs unix.Statfs_t
	if unix.Fstatfs(root, &fs) != nil || fs.Type != unix.CGROUP2_SUPER_MAGIC {
		return nil, fmt.Errorf("invalid retained cgroup")
	}
	out := map[int]qwenCgroupMember{}
	dirs := 0
	var walk func(int, string) error
	walk = func(fd int, group string) error {
		dirs++
		if dirs > qwenCgroupDirLimit {
			return fmt.Errorf("too many Qwen cgroups")
		}
		raw, e := qwenReadSmallAt(fd, "cgroup.procs", 128*1024)
		if e != nil {
			return e
		}
		pids, e := parseQwenCgroupPIDs(string(raw), qwenCgroupPIDLimit)
		if e != nil {
			return e
		}
		for _, pid := range pids {
			if len(out) >= qwenCgroupPIDLimit {
				return fmt.Errorf("too many Qwen members")
			}
			cg, ok := procCgroup(pid)
			birth, e := qwenProcessStart(pid)
			if !ok || e != nil || cg != "0::"+group {
				return fmt.Errorf("Qwen membership changed")
			}
			member := qwenCgroupMember{pid, group, birth}
			if other, ok := out[pid]; ok && other != member {
				return fmt.Errorf("inconsistent Qwen member")
			}
			out[pid] = member
		}
		// Reopen "." relative to pinned fd for an independent directory
		// cursor (dup would share the existing getdents offset).
		scanFD, e := unix.Openat(fd, ".", unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
		if e != nil {
			return e
		}
		scan := os.NewFile(uintptr(scanFD), "qwen-cgroup-directory")
		defer scan.Close()
		for {
			entries, e := scan.ReadDir(64)
			for _, entry := range entries {
				if !entry.IsDir() {
					continue
				}
				name := entry.Name()
				child, e := unix.Openat(fd, name, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
				if e != nil {
					return e
				}
				e = walk(child, group+"/"+name)
				unix.Close(child)
				if e != nil {
					return e
				}
			}
			if e == io.EOF {
				return nil
			}
			if e != nil {
				return e
			}
		}
	}
	if e := walk(root, u.receipt.cgroup); e != nil {
		return nil, e
	}
	return out, nil
}

func qwenReadMemberRSS(m qwenCgroupMember) (float64, error) {
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", m.pid))
	if err != nil || len(data) > 128*1024 {
		return 0, fmt.Errorf("member RSS unreadable")
	}
	for _, line := range strings.Split(string(data), "\n") {
		if !strings.HasPrefix(line, "RssAnon:") {
			continue
		}
		fields := strings.Fields(strings.TrimPrefix(line, "RssAnon:"))
		if len(fields) != 2 || fields[1] != "kB" {
			return 0, fmt.Errorf("invalid member RSS")
		}
		kb, err := strconv.ParseUint(fields[0], 10, 64)
		if err != nil {
			return 0, err
		}
		return float64(kb) / (1024 * 1024), nil
	}
	return 0, fmt.Errorf("missing member RSS")
}

func (u *qwenManagedUnit) memorySample(project string, observation perProcessVRAMObservation, withRSS bool) qwenMemorySample {
	s := qwenMemorySample{bound: u != nil && u.dir != nil}
	if !s.bound {
		return s
	}
	before, e := u.members()
	if e != nil {
		return s
	}
	if m, ok := before[u.receipt.mainPID]; ok && m.birth == u.mainStart && u.current(filepath.Join(project, managedWorkerForUnit(u.name))) {
		s.pid = m.pid
	}
	gpu, complete := qwenMemberVRAM(observation, before)
	s.vramKnown = complete
	s.rssKnown = withRSS
	for _, m := range before {
		if withRSS {
			rss, e := qwenReadMemberRSS(m)
			if e != nil {
				s.rssKnown = false
			} else {
				s.rssGB += rss
			}
		}
	}
	after, e := u.members()
	if e != nil || !qwenSameMembers(before, after) {
		s.vramKnown = false
		s.rssKnown = false
		s.pid = 0
	}
	if e == nil && qwenSameMembers(before, after) {
		s.members = before
		s.vramGB = float64(gpu) / (1024 * 1024 * 1024) // exact or positive lower bound
	}
	if !s.rssKnown {
		s.rssGB = 0
	}
	return s
}

// For destructive guardian revalidation sample GPU while stable exact
// members bracket the query, not before acquiring any membership witness.
func (u *qwenManagedUnit) freshMemorySample(project string) qwenMemorySample {
	before, e := u.members()
	if e != nil {
		return qwenMemorySample{}
	}
	gpu := observePerProcessVRAM()
	s := u.memorySample(project, gpu, true)
	after, e := u.members()
	if e != nil || !qwenSameMembers(before, after) {
		s.vramKnown = false
		s.vramGB = 0
		s.rssKnown = false
		s.rssGB = 0
	}
	return s
}
