//go:build linux

package main

import (
	"arbiter/internal/ninferpeer"
	"encoding/hex"
	"io"
	"os"
	"path/filepath"

	"golang.org/x/sys/unix"
)

// Only used after the target has verified a real Unix peer. Pin the retained
// generation directory inode; open credential relative to that fd, never
// a caller-selected path or symlink. No raw credential leaves the transport.
func readNativeNInferCredential(e ninferpeer.Endpoint, w ninferpeer.ManagedWitness) (string, error) {
	if e.Validate(w) != nil {
		return "", errNativeNInferUnavailable
	}
	dirPath := filepath.Dir(e.Socket)
	fd, err := unix.Open(dirPath, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		return "", errNativeNInferUnavailable
	}
	defer unix.Close(fd)
	var d, again unix.Stat_t
	if unix.Fstat(fd, &d) != nil || d.Mode&unix.S_IFMT != unix.S_IFDIR || d.Mode&07777 != 0700 ||
		d.Uid != uint32(os.Geteuid()) || uint64(d.Dev) != e.DirectoryDevice || d.Ino != e.DirectoryInode {
		return "", errNativeNInferUnavailable
	}
	credFD, err := unix.Openat(fd, "credential", unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		return "", errNativeNInferUnavailable
	}
	f := os.NewFile(uintptr(credFD), "native-ninfer-credential")
	defer f.Close()
	var before, after, atPath unix.Stat_t
	if unix.Fstat(credFD, &before) != nil || before.Mode&unix.S_IFMT != unix.S_IFREG || before.Mode&07777 != 0600 ||
		before.Uid != uint32(os.Geteuid()) || before.Nlink != 1 || before.Size != 64 {
		return "", errNativeNInferUnavailable
	}
	data, err := io.ReadAll(io.LimitReader(f, 65))
	if err != nil || len(data) != 64 {
		return "", errNativeNInferUnavailable
	}
	if unix.Fstat(credFD, &after) != nil || before.Dev != after.Dev || before.Ino != after.Ino ||
		before.Mtim != after.Mtim || after.Mode != before.Mode || after.Size != before.Size || after.Nlink != 1 || after.Uid != before.Uid ||
		unix.Fstatat(fd, "credential", &atPath, unix.AT_SYMLINK_NOFOLLOW) != nil || atPath.Dev != before.Dev || atPath.Ino != before.Ino ||
		unix.Lstat(dirPath, &again) != nil || again.Dev != d.Dev || again.Ino != d.Ino || again.Mode != d.Mode || again.Uid != d.Uid {
		return "", errNativeNInferUnavailable
	}
	key := string(data)
	decoded, err := hex.DecodeString(key)
	if err != nil || hex.EncodeToString(decoded) != key {
		return "", errNativeNInferUnavailable
	}
	return key, nil
}
