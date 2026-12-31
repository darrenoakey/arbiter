//go:build linux

package ninferpeer

import (
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"

	"golang.org/x/sys/unix"
)

var errIdentity = errors.New("native NInfer generation identity unavailable")

func identity(pid int) (start string, parent int, err error) {
	if pid <= 0 {
		return "", 0, errIdentity
	}
	raw, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return "", 0, errIdentity
	}
	return parseIdentity(pid, string(raw))
}

func parseIdentity(pid int, raw string) (string, int, error) {
	end := strings.LastIndex(raw, ")")
	if !strings.HasPrefix(raw, strconv.Itoa(pid)+" (") || end < 0 {
		return "", 0, errIdentity
	}
	fields := strings.Fields(raw[end+1:])
	if len(fields) < 20 || len(fields[0]) != 1 || strings.Contains("ZXx", fields[0]) || !validStart(fields[19]) {
		return "", 0, errIdentity
	}
	parent, err := strconv.Atoi(fields[1])
	if err != nil || parent < 0 || strconv.Itoa(parent) != fields[1] {
		return "", 0, errIdentity
	}
	return fields[19], parent, nil
}

func cgroup(pid int) (string, error) {
	raw, err := os.ReadFile(fmt.Sprintf("/proc/%d/cgroup", pid))
	if err != nil {
		return "", errIdentity
	}
	// Only the single unified membership record is accepted.
	text := strings.TrimSuffix(string(raw), "\n")
	group, ok := strings.CutPrefix(text, "0::")
	if !ok || strings.ContainsAny(group, "\x00\r\n") || !filepath.IsAbs(group) ||
		filepath.Clean(group) != group || !strings.HasSuffix(filepath.Base(group), ".service") {
		return "", errIdentity
	}
	return group, nil
}

func cgroupIdentity(group string) (uint64, uint64, error) {
	if !filepath.IsAbs(group) || filepath.Clean(group) != group || group == "/" {
		return 0, 0, errIdentity
	}
	root := "/sys/fs/cgroup"
	path := filepath.Join(root, strings.TrimPrefix(group, "/"))
	fd, err := unix.Open(path, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		return 0, 0, errIdentity
	}
	defer unix.Close(fd)
	var fs unix.Statfs_t
	var retained, current, mount unix.Stat_t
	link, err := os.Readlink(fmt.Sprintf("/proc/self/fd/%d", fd))
	if err != nil || link != path || unix.Fstatfs(fd, &fs) != nil || fs.Type != unix.CGROUP2_SUPER_MAGIC ||
		unix.Fstat(fd, &retained) != nil || retained.Mode&unix.S_IFMT != unix.S_IFDIR ||
		unix.Lstat(path, &current) != nil || retained.Dev != current.Dev || retained.Ino != current.Ino ||
		unix.Stat(root, &mount) != nil || retained.Dev != mount.Dev {
		return 0, 0, errIdentity
	}
	return uint64(retained.Dev), retained.Ino, nil
}

func directory(socket string) (os.FileInfo, uint64, uint64, error) {
	if !validSocket(socket) {
		return nil, 0, 0, errIdentity
	}
	dir := filepath.Dir(socket)
	resolved, err := filepath.EvalSymlinks(dir)
	if err != nil || resolved != dir {
		return nil, 0, 0, errIdentity
	}
	info, err := os.Lstat(dir)
	if err != nil || !info.IsDir() || info.Mode().Perm() != 0700 ||
		info.Mode()&(os.ModeSetuid|os.ModeSetgid|os.ModeSticky) != 0 {
		return nil, 0, 0, errIdentity
	}
	stat, ok := info.Sys().(*syscall.Stat_t)
	if !ok || stat.Uid != uint32(os.Geteuid()) {
		return nil, 0, 0, errIdentity
	}
	return info, uint64(stat.Dev), stat.Ino, nil
}

// CaptureWorker obtains the worker's own kernel facts. This is not
// independent manager admission; a manager must match its own unit witness.
func CaptureWorker() (ManagedWitness, error) {
	pid := os.Getpid()
	start, _, err := identity(pid)
	if err != nil {
		return ManagedWitness{}, errIdentity
	}
	group, err := cgroup(pid)
	if err != nil {
		return ManagedWitness{}, errIdentity
	}
	dev, ino, err := cgroupIdentity(group)
	if err != nil {
		return ManagedWitness{}, errIdentity
	}
	again, _, err := identity(pid)
	if err != nil || again != start {
		return ManagedWitness{}, errIdentity
	}
	return ManagedWitness{WorkerPID: pid, WorkerStart: start, Cgroup: group, CgroupDevice: dev, CgroupInode: ino}, nil
}

// CaptureEndpoint is for the worker only, immediately after its owned Start.
// It requires its own PID to match the retained witness and a direct child.
func CaptureEndpoint(socket string, childPID int, w ManagedWitness) (Endpoint, error) {
	if w.WorkerPID != os.Getpid() {
		return Endpoint{}, errIdentity
	}
	start, parent, err := identity(childPID)
	if err != nil || parent != w.WorkerPID {
		return Endpoint{}, errIdentity
	}
	_, dev, ino, err := directory(socket)
	if err != nil {
		return Endpoint{}, errIdentity
	}
	e := Endpoint{Socket: socket, PeerPID: childPID, PeerStart: start, DirectoryDevice: dev, DirectoryInode: ino}
	if err = Verify(e, w); err != nil {
		return Endpoint{}, err
	}
	return e, nil
}

func openLive(pid int) (int, error) {
	fd, err := unix.PidfdOpen(pid, 0)
	if err != nil {
		return -1, errIdentity
	}
	if !live(fd) {
		unix.Close(fd)
		return -1, errIdentity
	}
	return fd, nil
}

func live(fd int) bool {
	poll := []unix.PollFd{{Fd: int32(fd), Events: unix.POLLIN}}
	n, err := unix.Poll(poll, 0)
	return err == nil && n == 0
}

// verifyKernel requires the exact membership (no descendants, ancestors or
// merely common UID), both process epochs, and the retained cgroup inode.
func verifyKernel(e Endpoint, w ManagedWitness) error {
	workerStart, _, err := identity(w.WorkerPID)
	if err != nil || workerStart != w.WorkerStart {
		return errIdentity
	}
	peerStart, parent, err := identity(e.PeerPID)
	if err != nil || peerStart != e.PeerStart || parent != w.WorkerPID {
		return errIdentity
	}
	wg, err := cgroup(w.WorkerPID)
	if err != nil || wg != w.Cgroup {
		return errIdentity
	}
	cg, err := cgroup(e.PeerPID)
	if err != nil || cg != w.Cgroup {
		return errIdentity
	}
	dev, ino, err := cgroupIdentity(w.Cgroup)
	if err != nil || dev != w.CgroupDevice || ino != w.CgroupInode {
		return errIdentity
	}
	_, dirDev, dirIno, err := directory(e.Socket)
	if err != nil || dirDev != e.DirectoryDevice || dirIno != e.DirectoryInode {
		return errIdentity
	}
	return nil
}

func retained(e Endpoint, w ManagedWitness) (int, int, error) {
	if err := e.Validate(w); err != nil {
		return -1, -1, err
	}
	worker, err := openLive(w.WorkerPID)
	if err != nil {
		return -1, -1, err
	}
	child, err := openLive(e.PeerPID)
	if err != nil {
		unix.Close(worker)
		return -1, -1, err
	}
	if err = verifyKernel(e, w); err != nil || !live(worker) || !live(child) {
		unix.Close(child)
		unix.Close(worker)
		return -1, -1, errIdentity
	}
	return worker, child, nil
}

func Verify(e Endpoint, w ManagedWitness) error {
	worker, child, err := retained(e, w)
	if err != nil {
		return err
	}
	defer unix.Close(worker)
	defer unix.Close(child)
	return nil
}

func socketInfo(path string) (os.FileInfo, error) {
	info, err := os.Lstat(path)
	if err != nil || info.Mode()&os.ModeSocket == 0 || info.Mode().Perm() != 0700 {
		return nil, errIdentity
	}
	stat, ok := info.Sys().(*syscall.Stat_t)
	if !ok || stat.Uid != uint32(os.Geteuid()) {
		return nil, errIdentity
	}
	return info, nil
}

// DialContext holds both pidfds across the connection and repeats the actual
// generation checks after the kernel reports SO_PEERCRED. Authentication data
// must only be added by the HTTP caller after this function succeeds.
func DialContext(ctx context.Context, e Endpoint, w ManagedWitness) (net.Conn, error) {
	worker, child, err := retained(e, w)
	if err != nil {
		return nil, err
	}
	defer unix.Close(worker)
	defer unix.Close(child)
	before, err := socketInfo(e.Socket)
	if err != nil {
		return nil, err
	}
	conn, err := (&net.Dialer{}).DialContext(ctx, "unix", e.Socket)
	if err != nil {
		return nil, errIdentity
	}
	ok := false
	defer func() {
		if !ok {
			_ = conn.Close()
		}
	}()
	uc, isUnix := conn.(*net.UnixConn)
	if !isUnix {
		return nil, errIdentity
	}
	raw, err := uc.SyscallConn()
	if err != nil {
		return nil, errIdentity
	}
	var credentials *unix.Ucred
	var peerErr error
	err = raw.Control(func(fd uintptr) {
		credentials, peerErr = unix.GetsockoptUcred(int(fd), unix.SOL_SOCKET, unix.SO_PEERCRED)
	})
	if err != nil || peerErr != nil || credentials == nil || int(credentials.Pid) != e.PeerPID ||
		credentials.Uid != uint32(os.Geteuid()) {
		return nil, errIdentity
	}
	after, err := socketInfo(e.Socket)
	if err != nil || !os.SameFile(before, after) || verifyKernel(e, w) != nil ||
		!live(worker) || !live(child) {
		return nil, errIdentity
	}
	ok = true
	return conn, nil
}
