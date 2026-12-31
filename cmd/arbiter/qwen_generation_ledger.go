package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"syscall"

	"golang.org/x/sys/unix"
)

// Only one Qwen hardware generation may exist under this owner. The record
// is written before spawning and upgraded before load, and never contains
// prompts, credentials or arbitrary executable paths.
type qwenGenerationRecord struct {
	Version    int
	OwnerUID   int
	Boot       string
	Name       string
	MemoryGB   float64
	Phase      string
	Invocation string
	Cgroup     string
	MainPID    int
	MainStart  string
	Device     uint64
	Inode      uint64
}

type qwenGenerationLedger struct {
	mu     sync.Mutex
	dir    *os.File
	lock   *os.File
	path   string
	record *qwenGenerationRecord
	boot   string
}

func qwenValidBootID(id string) bool {
	if len(id) != 36 || id[8] != '-' || id[13] != '-' || id[18] != '-' || id[23] != '-' {
		return false
	}
	return validQwenInvocation(strings.ReplaceAll(id, "-", ""))
}

func qwenRecordValid(r qwenGenerationRecord) bool {
	if r.Version != 1 || r.OwnerUID != os.Geteuid() || !qwenValidBootID(r.Boot) || !validManagedUnitName(r.Name) || r.MemoryGB < 80 || r.MemoryGB > 90 {
		return false
	}
	if managedWorkerForUnit(r.Name) == managedNInferWorker && r.MemoryGB != 90 {
		return false
	}
	if r.Phase == "pending" {
		return r.Invocation == "" && r.Cgroup == "" && r.MainPID == 0 && r.MainStart == "" && r.Device == 0 && r.Inode == 0
	}
	return (r.Phase == "bound" || r.Phase == "empty") && validQwenInvocation(r.Invocation) && validQwenControlGroup(r.Name, r.OwnerUID, r.Cgroup) && r.MainPID > 1 && r.MainStart != "" && r.Device != 0 && r.Inode != 0
}

func qwenOwnedMode(info os.FileInfo, mode os.FileMode) bool {
	st, ok := info.Sys().(*syscall.Stat_t)
	return ok && int(st.Uid) == os.Geteuid() && info.Mode().Perm() == mode
}

func openQwenGenerationLedger(project, boot string) (*qwenGenerationLedger, error) {
	if !qwenValidBootID(boot) {
		return nil, fmt.Errorf("invalid running boot identity")
	}
	parentPath := filepath.Join(project, "output")
	parentFD, err := unix.Open(parentPath, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	parent := os.NewFile(uintptr(parentFD), "qwen-output")
	defer parent.Close()
	parentInfo, err := parent.Stat()
	if err != nil {
		return nil, err
	}
	owner, ok := parentInfo.Sys().(*syscall.Stat_t)
	if !ok || int(owner.Uid) != os.Geteuid() || parentInfo.Mode().Perm()&0022 != 0 {
		return nil, fmt.Errorf("Qwen local output not trusted owner directory")
	}

	dirPath := filepath.Join(project, "output", "qwen-managed")
	if err := unix.Mkdirat(parentFD, "qwen-managed", 0700); err != nil && err != unix.EEXIST {
		return nil, err
	}
	if err := parent.Sync(); err != nil {
		return nil, err
	}
	fd, err := unix.Openat(parentFD, "qwen-managed", unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	dir := os.NewFile(uintptr(fd), "qwen-generation-ledger")
	fail := func(e error) (*qwenGenerationLedger, error) { dir.Close(); return nil, e }
	info, err := dir.Stat()
	if err != nil || !info.IsDir() || !qwenOwnedMode(info, 0700) {
		return fail(fmt.Errorf("Qwen generation ledger directory not private owner-owned"))
	}
	lockFD, err := unix.Openat(fd, "owner.lock", unix.O_RDWR|unix.O_CREAT|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0600)
	if err != nil {
		return fail(err)
	}
	lock := os.NewFile(uintptr(lockFD), "qwen-generation-owner")
	info, err = lock.Stat()
	if err != nil || !info.Mode().IsRegular() || !qwenOwnedMode(info, 0600) {
		lock.Close()
		return fail(fmt.Errorf("Qwen ledger lock not private owner-owned"))
	}
	if err = unix.Flock(lockFD, unix.LOCK_EX|unix.LOCK_NB); err != nil {
		lock.Close()
		return fail(fmt.Errorf("another Arbiter owns Qwen generation ledger: %w", err))
	}
	l := &qwenGenerationLedger{dir: dir, lock: lock, path: dirPath, boot: boot}
	if err = l.read(); err != nil {
		l.Close()
		return nil, err
	}
	return l, nil
}

func (l *qwenGenerationLedger) Close() {
	if l.lock != nil {
		l.lock.Close()
	}
	if l.dir != nil {
		l.dir.Close()
	}
}
func (l *qwenGenerationLedger) read() error {
	fd, err := unix.Openat(int(l.dir.Fd()), "generation.json", unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err == unix.ENOENT {
		return nil
	}
	if err != nil {
		return err
	}
	f := os.NewFile(uintptr(fd), "qwen-generation")
	defer f.Close()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() || !qwenOwnedMode(info, 0600) {
		return fmt.Errorf("Qwen generation record not private owner-owned")
	}
	data, err := io.ReadAll(io.LimitReader(f, 8193))
	if err != nil || len(data) > 8192 {
		return fmt.Errorf("invalid Qwen generation record size")
	}
	var r qwenGenerationRecord
	if err = json.Unmarshal(data, &r); err != nil || !qwenRecordValid(r) {
		return fmt.Errorf("invalid Qwen generation record")
	}
	canonical, err := json.Marshal(r)
	if err != nil || !bytes.Equal(data, append(canonical, '\n')) {
		return fmt.Errorf("noncanonical Qwen generation record")
	}
	l.record = &r
	return nil
}

// Must hold ledger.mu. Atomic private replacement and directory fsync make
// the generation durable before any external launch or model dispatch.
func (l *qwenGenerationLedger) write(r qwenGenerationRecord) error {
	if !qwenRecordValid(r) {
		return fmt.Errorf("invalid Qwen generation transition")
	}
	data, err := json.Marshal(r)
	if err != nil {
		return err
	}
	const scratch = ".generation-write"
	dirFD := int(l.dir.Fd())
	// A previous crash can leave this pre-rename file. It never represents
	// an admitted generation; the old durable record remains authoritative.
	if oldFD, e := unix.Openat(dirFD, scratch, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0); e == nil {
		old := os.NewFile(uintptr(oldFD), scratch)
		info, statErr := old.Stat()
		old.Close()
		if statErr != nil || !info.Mode().IsRegular() || !qwenOwnedMode(info, 0600) {
			return fmt.Errorf("unexpected Qwen generation scratch file")
		}
		if err = unix.Unlinkat(dirFD, scratch, 0); err != nil {
			return err
		}
	} else if e != unix.ENOENT {
		return e
	}
	fd, err := unix.Openat(dirFD, scratch, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0600)
	if err != nil {
		return err
	}
	f := os.NewFile(uintptr(fd), scratch)
	defer unix.Unlinkat(dirFD, scratch, 0)
	if err = f.Chmod(0600); err == nil {
		_, err = f.Write(append(data, '\n'))
	}
	if err == nil {
		err = f.Sync()
	}
	closeErr := f.Close()
	if err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	// Mark uncertain in memory before rename/sync, never admit another
	// generation if a write might already have reached stable storage.
	l.record = &r
	if err = unix.Renameat(dirFD, scratch, dirFD, "generation.json"); err != nil {
		return err
	}
	return l.dir.Sync()
}
func (l *qwenGenerationLedger) begin(name string, memory float64) error {
	_, err := l.beginAdmission(name, memory)
	return err
}

// Return whether this attempt owns (including uncertain write durability)
// the new record. A different incumbent's reservation is not this attempt's.
func (l *qwenGenerationLedger) beginAdmission(name string, memory float64) (bool, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.record != nil {
		return false, fmt.Errorf("prior Qwen generation not retired")
	}
	r := qwenGenerationRecord{Version: 1, OwnerUID: os.Geteuid(), Boot: l.boot, Name: name, MemoryGB: memory, Phase: "pending"}
	err := l.write(r)
	return l.record != nil && *l.record == r, err
}

// The caller's retained instance marker proves Start was never successful.
// This is not a recovery route for an arbitrary pending record.
func (l *qwenGenerationLedger) retireUnstarted(name string) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.record == nil || l.record.Name != name || l.record.Phase != "pending" || l.record.Boot != l.boot {
		return fmt.Errorf("unstarted managed generation ownership mismatch")
	}
	return l.retireLocked(name)
}

func (l *qwenGenerationLedger) bind(u *qwenManagedUnit) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.record == nil || l.record.Name != u.name || l.record.Phase != "pending" || u.dir == nil {
		return fmt.Errorf("Qwen pending ownership mismatch")
	}
	info, err := u.dir.Stat()
	if err != nil {
		return err
	}
	st, ok := info.Sys().(*syscall.Stat_t)
	if !ok {
		return fmt.Errorf("Qwen kernel cgroup identity unreadable")
	}
	r := *l.record
	r.Phase = "bound"
	r.Invocation = u.receipt.invocation
	r.Cgroup = u.receipt.cgroup
	r.MainPID = u.receipt.mainPID
	r.MainStart = u.mainStart
	r.Device = uint64(st.Dev)
	r.Inode = uint64(st.Ino)
	return l.write(r)
}

// Caller has just verified the exact pinned cgroup is empty. Persist that
// proof before manager cleanup can discard the kernel cgroup object.
func (l *qwenGenerationLedger) markEmpty(u *qwenManagedUnit) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	u.emptyRecord = nil
	if l.record == nil || l.record.Name != u.name || (l.record.Phase != "bound" && l.record.Phase != "empty") ||
		l.record.Invocation != u.receipt.invocation || l.record.Cgroup != u.receipt.cgroup {
		return fmt.Errorf("Qwen empty proof does not match durable owner")
	}
	r := *l.record
	r.Phase = "empty"
	// Do not expose a durable receipt on an uncertain rename/fsync.
	if err := l.write(r); err != nil {
		return err
	}
	u.emptyRecord = &r
	return nil
}

func (l *qwenGenerationLedger) retire(name string) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.retireLocked(name)
}
func (l *qwenGenerationLedger) retireLocked(name string) error {
	if l.record == nil || l.record.Name != name {
		return fmt.Errorf("Qwen retirement ownership mismatch")
	}
	if err := unix.Unlinkat(int(l.dir.Fd()), "generation.json", 0); err != nil && err != unix.ENOENT {
		return err
	}
	if err := l.dir.Sync(); err != nil {
		return err
	}
	l.record = nil
	return nil
}

// Startup happens under the lifetime owner lock, before GPU reservations.
// An unresolved record is charged at its exact prior configured memory.
func (l *qwenGenerationLedger) recoverPrior() float64 {
	return l.recoverPriorWith(recoverQwenEmptyGeneration, recoverQwenGeneration)
}

// Tests inject only explicit synthetic manager recovery outcomes, never
// probe a production service. Production uses the exact Linux authority.
func (l *qwenGenerationLedger) recoverPriorWith(
	recoverEmpty func(qwenGenerationRecord) bool,
	recoverLive func(qwenGenerationRecord, string, *qwenGenerationLedger) bool,
) float64 {
	if l.record == nil {
		return 0
	}
	r := *l.record
	retired := false
	switch {
	case r.Boot != l.boot:
		// A different kernel boot cannot contain the old process/manager unit.
		retired = true
	case r.Phase == "empty":
		// Prior fsynced kernel proof authorizes recovery of this exact
		// completed generation, not inference about any other service.
		retired = recoverEmpty(r)
	default:
		retired = recoverLive(r, filepath.Dir(filepath.Dir(l.path)), l)
	}
	if retired && l.retire(r.Name) == nil {
		return 0
	}
	return r.MemoryGB
}
