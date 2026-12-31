//go:build linux

package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"golang.org/x/sys/unix"
)

const qwenCgroupRoot = "/sys/fs/cgroup"

func checkQwenSystemdRuntime() error {
	var fs unix.Statfs_t
	if err := unix.Statfs(qwenCgroupRoot, &fs); err != nil || fs.Type != unix.CGROUP2_SUPER_MAGIC {
		return fmt.Errorf("Qwen requires cgroup v2")
	}
	bus := "/run/user/" + strconv.Itoa(os.Geteuid()) + "/bus"
	info, err := os.Lstat(bus)
	if err != nil || info.Mode()&os.ModeSocket == 0 {
		return fmt.Errorf("Qwen user manager unavailable")
	}
	return nil
}

func qwenShowUnit(ctx context.Context, name string) (qwenUnitReceipt, error) {
	if !validManagedUnitName(name) {
		return qwenUnitReceipt{}, fmt.Errorf("invalid Qwen unit identity")
	}
	args := []string{"--user", "show", "--no-pager", "--property=" + strings.Join(qwenUnitProperties, ","), "--", name}
	cmd := exec.CommandContext(ctx, "/usr/bin/systemctl", args...)
	cmd.Env = qwenManagerEnv(os.Geteuid())
	out, err := cmd.Output()
	if err != nil {
		return qwenUnitReceipt{}, fmt.Errorf("Qwen unit not observable: %w", err)
	}
	return parseQwenUnitReceipt(name, os.Geteuid(), string(out))
}

func qwenProcessStart(pid int) (string, error) {
	b, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return "", err
	}
	i := strings.LastIndexByte(string(b), ')')
	if i < 0 {
		return "", fmt.Errorf("invalid process stat")
	}
	fields := strings.Fields(string(b[i+1:]))
	if len(fields) < 20 {
		return "", fmt.Errorf("short process stat")
	}
	v, err := strconv.ParseUint(fields[19], 10, 64)
	if err != nil || v == 0 {
		return "", fmt.Errorf("invalid process birth")
	}
	return fields[19], nil
}

func qwenCheckProcess(r qwenUnitReceipt, worker string) (string, error) {
	pidfd, err := unix.PidfdOpen(r.mainPID, 0)
	if err != nil {
		return "", err
	}
	defer unix.Close(pidfd)
	start, err := qwenProcessStart(r.mainPID)
	if err != nil {
		return "", err
	}
	exe, err := os.Readlink(fmt.Sprintf("/proc/%d/exe", r.mainPID))
	if err != nil || exe != worker {
		return "", fmt.Errorf("Qwen MainPID is not exact worker")
	}
	group, ok := procCgroup(r.mainPID)
	if !ok || group != "0::"+r.cgroup {
		return "", fmt.Errorf("Qwen MainPID is not in exact unit cgroup")
	}
	poll := []unix.PollFd{{Fd: int32(pidfd), Events: unix.POLLIN}}
	n, err := unix.Poll(poll, 0)
	if err != nil || n != 0 {
		return "", fmt.Errorf("Qwen MainPID exited during verification")
	}
	return start, nil
}

// Acquire exact kernel cgroup directory identity before any model command.
// Open the kill control for permission only, without writing; runtime owner
// must first qualify a harmless managed service before production activation.
func (u *qwenManagedUnit) bind(worker string) error {
	if !validManagedUnitName(u.name) || filepath.Base(worker) != managedWorkerForUnit(u.name) {
		return fmt.Errorf("managed worker/unit mismatch")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
	defer cancel()
	for {
		r, err := qwenShowUnit(ctx, u.name)
		if err == nil {
			start, e := qwenCheckProcess(r, worker)
			if e == nil {
				path := filepath.Join(qwenCgroupRoot, strings.TrimPrefix(r.cgroup, "/"))
				fd, e := unix.Open(path, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
				if e == nil {
					dir := os.NewFile(uintptr(fd), "qwen-cgroup")
					var fs unix.Statfs_t
					var identity, atPath, mount unix.Stat_t
					kill, e := unix.Openat(fd, "cgroup.kill", unix.O_WRONLY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
					if e == nil {
						unix.Close(kill)
					}
					if e == nil && unix.Fstatfs(fd, &fs) == nil && fs.Type == unix.CGROUP2_SUPER_MAGIC &&
						unix.Fstat(fd, &identity) == nil && identity.Mode&unix.S_IFMT == unix.S_IFDIR &&
						unix.Lstat(path, &atPath) == nil && atPath.Dev == identity.Dev && atPath.Ino == identity.Ino &&
						unix.Stat(qwenCgroupRoot, &mount) == nil && mount.Dev == identity.Dev {
						link, linkErr := os.Readlink(fmt.Sprintf("/proc/self/fd/%d", fd))
						// Recheck exact invocation, MainPID and birth after
						// the kernel directory was pinned.
						again, e := qwenShowUnit(ctx, u.name)
						birth, e2 := qwenCheckProcess(r, worker)
						if e == nil && e2 == nil && again == r && birth == start && linkErr == nil && link == path {
							u.receipt = r
							u.mainStart = start
							u.dir = dir
							u.cgroupDevice = uint64(identity.Dev)
							u.cgroupInode = identity.Ino
							return nil
						}
					}
					dir.Close()
				}
			}
		}
		select {
		case <-ctx.Done():
			return fmt.Errorf("Qwen managed worker/cgroup unverified")
		case <-time.After(100 * time.Millisecond):
		}
	}
}

func (u *qwenManagedUnit) current(worker string) bool {
	if u == nil || u.dir == nil || !validManagedUnitName(u.name) || filepath.Base(worker) != managedWorkerForUnit(u.name) {
		return false
	}
	start, err := qwenCheckProcess(u.receipt, worker)
	if err != nil || start != u.mainStart {
		return false
	}
	old, e1 := u.dir.Stat()
	now, e2 := os.Stat(filepath.Join(qwenCgroupRoot, strings.TrimPrefix(u.receipt.cgroup, "/")))
	return e1 == nil && e2 == nil && os.SameFile(old, now)
}

// Kernel cgroup-v2 directory removal is a positive empty witness, even
// when systemd trims the cgroup before populated=0 can be read. See
// docs.kernel.org/admin-guide/cgroup-v2.html (Organization), and Linux
// kernel/cgroup/cgroup.c cgroup_destroy_locked (rejects populated/online
// children, marks offline before kernfs_remove). cgroup-v2 has no rename
// syscall op. fs/d_path.c appends the deleted marker for an unlinked
// dentry; the exact generated unit path removes its string ambiguity.
func (u *qwenManagedUnit) deletedDirectory() bool {
	if u == nil || u.dir == nil || !validQwenControlGroup(u.name, os.Geteuid(), u.receipt.cgroup) {
		return false
	}
	fd := int(u.dir.Fd())
	expected := filepath.Join(qwenCgroupRoot, strings.TrimPrefix(u.receipt.cgroup, "/"))
	var pinned, mount, atPath unix.Stat_t
	var fs unix.Statfs_t
	if unix.Fstat(fd, &pinned) != nil || unix.Stat(qwenCgroupRoot, &mount) != nil || unix.Fstatfs(fd, &fs) != nil {
		return false
	}
	// Trigger exact VFS lookup before reading the held dentry path; ENOENT
	// alone is never proof and no other path is opened or modified.
	absent := unix.Lstat(expected, &atPath) == unix.ENOENT
	link, err := os.Readlink(fmt.Sprintf("/proc/self/fd/%d", fd))
	if err != nil {
		return false
	}
	return qwenDeletedDirectoryProof(expected, link, u.cgroupDevice, u.cgroupInode, uint64(pinned.Dev), pinned.Ino, uint64(mount.Dev),
		fs.Type == unix.CGROUP2_SUPER_MAGIC, pinned.Mode&unix.S_IFMT == unix.S_IFDIR, absent)
}

// Exact kernel identity, not a fresh path or unit name. A failed observation
// is unknown, never empty. cgroup.events populated=0 includes descendants.
func (u *qwenManagedUnit) empty() (bool, error) {
	if u == nil || u.dir == nil {
		return false, fmt.Errorf("Qwen cgroup not bound")
	}
	if u.deletedDirectory() {
		return true, nil
	}
	fd, err := unix.Openat(int(u.dir.Fd()), "cgroup.events", unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		if u.deletedDirectory() {
			return true, nil
		}
		return false, err
	}
	f := os.NewFile(uintptr(fd), "qwen-cgroup-events")
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, 4097))
	if err != nil || len(data) > 4096 {
		if u.deletedDirectory() {
			return true, nil
		}
		return false, fmt.Errorf("invalid cgroup events")
	}
	seen := false
	empty := false
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) == 2 && fields[0] == "populated" {
			if seen || (fields[1] != "0" && fields[1] != "1") {
				return false, fmt.Errorf("invalid populated event")
			}
			seen = true
			empty = fields[1] == "0"
		}
	}
	if !seen {
		return false, fmt.Errorf("missing populated event")
	}
	return empty, nil
}

// cgroup.kill is scoped to the pinned kernel cgroup and recursively signals
// only that generation, including any reparented engines. No path reopen,
// broad process sweep, numerical PID signal, or unit-name replacement race.
func (u *qwenManagedUnit) killAndProveEmpty() bool {
	if u == nil || u.dir == nil {
		return false
	}
	if empty, e := u.empty(); e == nil && empty {
		return true
	}
	fd, err := unix.Openat(int(u.dir.Fd()), "cgroup.kill", unix.O_WRONLY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		return u.deletedDirectory()
	}
	n, err := unix.Write(fd, []byte("1"))
	unix.Close(fd)
	if err != nil || n != 1 {
		return u.deletedDirectory()
	}
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		if empty, e := u.empty(); e == nil && empty {
			return true
		}
		time.Sleep(100 * time.Millisecond)
	}
	return false
}

// Stop only our still-matching generated unit after the exact pinned kernel
// cgroup is already empty; this retires RemainAfterExit's manager object,
// not a process discovered by name. Never issue stop on an unbound unit.
func (u *qwenManagedUnit) stopEmptyUnit() bool {
	if u == nil || u.dir == nil {
		return false
	}
	empty, err := u.empty()
	if err != nil || !empty {
		return false
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	for {
		deleted := u.deletedDirectory()
		cmd := exec.CommandContext(ctx, "/usr/bin/systemctl", "--user", "show", "--no-pager", "--property="+strings.Join(qwenEmptyUnitProperties, ","), "--", u.name)
		cmd.Env = qwenManagerEnv(os.Geteuid())
		raw, err := cmd.Output()
		if err == nil && qwenEmptyUnitMatches(u.receipt, string(raw), deleted, u.durableEmptyMatches()) {
			// Ensure the same physical proof is still valid at the
			// transition. No manager stop if the generation was replaced
			// or the cgroup lookup/identity became uncertain.
			empty, err = u.empty()
			if err != nil || !empty {
				return false
			}
			if !qwenEmptyUnitMatches(u.receipt, string(raw), u.deletedDirectory(), u.durableEmptyMatches()) {
				// A just-removed cgroup requires fresh manager metadata,
				// never reuse the pre-removal ControlGroup receipt.
				continue
			}
			cmd = exec.CommandContext(ctx, "/usr/bin/systemctl", "--user", "stop", "--", u.name)
			cmd.Env = qwenManagerEnv(os.Geteuid())
			return cmd.Run() == nil
		}
		select {
		case <-ctx.Done():
			return false
		case <-time.After(100 * time.Millisecond):
		}
	}
}

func qwenBootID() (string, error) {
	data, err := os.ReadFile("/proc/sys/kernel/random/boot_id")
	if err != nil {
		return "", err
	}
	id := strings.TrimSpace(string(data))
	if !qwenValidBootID(id) {
		return "", fmt.Errorf("invalid kernel boot identity")
	}
	return id, nil
}

// A same-boot persisted Phase=empty is the previous daemon's successful
// fsynced exact kernel-empty proof. The original FD is gone on restart;
// only this already-certified generation may use a fresh lookup to prove
// its original path absent on the same kernel cgroup2fs mount/device.
func qwenEmptyOriginalCgroupAbsent(r qwenGenerationRecord) bool {
	if !qwenRecordValid(r) || r.Phase != "empty" || !validQwenControlGroup(r.Name, r.OwnerUID, r.Cgroup) {
		return false
	}
	boot, e := qwenBootID()
	if e != nil || boot != r.Boot {
		return false
	}
	var fs unix.Statfs_t
	var mount, atPath unix.Stat_t
	if unix.Statfs(qwenCgroupRoot, &fs) != nil || fs.Type != unix.CGROUP2_SUPER_MAGIC ||
		unix.Stat(qwenCgroupRoot, &mount) != nil || uint64(mount.Dev) != r.Device {
		return false
	}
	path := filepath.Join(qwenCgroupRoot, strings.TrimPrefix(r.Cgroup, "/"))
	return unix.Lstat(path, &atPath) == unix.ENOENT
}

func recoverQwenEmptyGeneration(r qwenGenerationRecord) bool {
	if !qwenEmptyOriginalCgroupAbsent(r) {
		return false
	}
	receipt := qwenUnitReceipt{r.Name, r.Invocation, r.Cgroup, r.MainPID}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	return qwenRecoverEmptyManager(ctx, receipt, func() bool { return qwenEmptyOriginalCgroupAbsent(r) },
		func(ctx context.Context) (string, error) {
			cmd := exec.CommandContext(ctx, "/usr/bin/systemctl", "--user", "show", "--no-pager",
				"--property="+strings.Join(qwenEmptyUnitProperties, ","), "--", r.Name)
			cmd.Env = qwenManagerEnv(os.Geteuid())
			raw, err := cmd.Output()
			return string(raw), err
		}, func(ctx context.Context) error {
			cmd := exec.CommandContext(ctx, "/usr/bin/systemctl", "--user", "stop", "--", r.Name)
			cmd.Env = qwenManagerEnv(os.Geteuid())
			return cmd.Run()
		})
}

// Recovery targets exclusively the ledger's exact unpredictable unit. A
// missing/unobservable same-boot unit does not establish that an old
// systemd-run submission couldn't still complete. Preserve the charge.
func recoverQwenGeneration(r qwenGenerationRecord, project string, ledger *qwenGenerationLedger) bool {
	u := &qwenManagedUnit{name: r.Name}
	if r.Phase == "pending" {
		if err := u.bind(filepath.Join(project, managedWorkerForUnit(r.Name))); err != nil {
			return false
		}
		if err := ledger.bind(u); err != nil {
			u.dir.Close()
			return false
		}
	} else {
		// A bound generation may outlive its native root. Validate the
		// persisted immutable unit invocation and kernel directory identity,
		// independently of MainPID's current existence or PPID topology.
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		props := "Id,InvocationID,ControlGroup,Transient,Type,ExitType,KillMode,Delegate,Restart,SendSIGKILL"
		cmd := exec.CommandContext(ctx, "/usr/bin/systemctl", "--user", "show", "--no-pager", "--property="+props, "--", r.Name)
		cmd.Env = qwenManagerEnv(os.Geteuid())
		out, err := cmd.Output()
		if err != nil || len(out) > 8192 {
			return false
		}
		expected := map[string]string{"Id": r.Name, "InvocationID": r.Invocation, "ControlGroup": r.Cgroup, "Transient": "yes", "Type": "exec", "ExitType": "cgroup", "KillMode": "control-group", "Delegate": "no", "Restart": "no", "SendSIGKILL": "yes"}
		seen := map[string]bool{}
		for _, line := range strings.Split(strings.TrimSuffix(string(out), "\n"), "\n") {
			k, v, ok := strings.Cut(line, "=")
			want, known := expected[k]
			if !ok || !known || seen[k] || want != v {
				return false
			}
			seen[k] = true
		}
		if len(seen) != len(expected) {
			return false
		}
		fd, err := unix.Open(filepath.Join(qwenCgroupRoot, strings.TrimPrefix(r.Cgroup, "/")), unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
		if err != nil {
			return false
		}
		dir := os.NewFile(uintptr(fd), "recovered-qwen-cgroup")
		var st unix.Stat_t
		var fs unix.Statfs_t
		link, linkErr := os.Readlink(fmt.Sprintf("/proc/self/fd/%d", fd))
		if unix.Fstat(fd, &st) != nil || unix.Fstatfs(fd, &fs) != nil || fs.Type != unix.CGROUP2_SUPER_MAGIC || st.Mode&unix.S_IFMT != unix.S_IFDIR || uint64(st.Dev) != r.Device || st.Ino != r.Inode ||
			linkErr != nil || link != filepath.Join(qwenCgroupRoot, strings.TrimPrefix(r.Cgroup, "/")) {
			dir.Close()
			return false
		}
		u.dir = dir
		u.cgroupDevice = r.Device
		u.cgroupInode = r.Inode
		u.receipt = qwenUnitReceipt{r.Name, r.Invocation, r.Cgroup, r.MainPID}
		u.mainStart = r.MainStart
	}
	defer u.dir.Close()
	return u.killAndProveEmpty() && ledger.markEmpty(u) == nil && u.stopEmptyUnit()
}

// The generic orphan reaper has no authority over per-generation managed
// service cgroups. Preserve their contents even after PPID reparenting.
func qwenManagedCgroupMember(group string) bool {
	if !strings.HasPrefix(group, "0::/user.slice/") {
		return false
	}
	parts := strings.Split(strings.TrimPrefix(group, "0::/"), "/")
	for _, part := range parts {
		if validManagedUnitName(part) {
			return true
		}
	}
	return false
}
