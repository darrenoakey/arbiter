//go:build linux

package main

import (
	"arbiter/internal/ninferprofile"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"path/filepath"
	"syscall"
)

var errArtifact = errors.New("NInfer pinned runtime or artifact provenance unavailable")

// Every lexical ancestor must be canonical and controlled only by root or
// the current service account. The current private build must be explicitly
// provisioned to satisfy this; do not weaken this rule for a writable parent.
func controlled(info os.FileInfo) bool {
	st, ok := info.Sys().(*syscall.Stat_t)
	return ok && (st.Uid == 0 || st.Uid == uint32(os.Geteuid())) &&
		info.Mode().Perm()&0022 == 0 &&
		info.Mode()&(os.ModeSetuid|os.ModeSetgid|os.ModeSticky) == 0
}

func canonicalDir(path string) bool {
	if !filepath.IsAbs(path) || filepath.Clean(path) != path {
		return false
	}
	for cur := path; ; cur = filepath.Dir(cur) {
		info, err := os.Lstat(cur)
		if err != nil || !info.IsDir() || !controlled(info) {
			return false
		}
		if cur == "/" {
			return true
		}
	}
}

// hashContext checks cancellation before and after each bounded read,
// including before returning the final digest. No model runtime is invoked.
func hashContext(ctx context.Context, r io.Reader) (string, int64, error) {
	h := sha256.New()
	buf := make([]byte, 1<<20)
	var total int64
	for {
		if err := ctx.Err(); err != nil {
			return "", 0, err
		}
		n, err := r.Read(buf)
		if ctxErr := ctx.Err(); ctxErr != nil {
			return "", 0, ctxErr
		}
		if n > 0 {
			_, _ = h.Write(buf[:n])
			total += int64(n)
		}
		if err == io.EOF {
			return hex.EncodeToString(h.Sum(nil)), total, nil
		}
		if err != nil {
			return "", 0, err
		}
		if n == 0 {
			return "", 0, io.ErrNoProgress
		}
	}
}

func verifyFile(ctx context.Context, path, sha string, bytes int64, executable bool) error {
	if ctx.Err() != nil || !canonicalDir(filepath.Dir(path)) {
		return errArtifact
	}
	before, err := os.Lstat(path)
	if err != nil || !before.Mode().IsRegular() || !controlled(before) ||
		(bytes > 0 && before.Size() != bytes) || (executable && before.Mode().Perm()&0111 == 0) {
		return errArtifact
	}
	f, err := os.Open(path)
	if err != nil {
		return errArtifact
	}
	defer f.Close()
	actual, err := f.Stat()
	if err != nil || !os.SameFile(before, actual) {
		return errArtifact
	}
	digest, n, err := hashContext(ctx, f)
	after, statErr := os.Lstat(path)
	if err != nil || n != before.Size() || digest != sha || ctx.Err() != nil ||
		statErr != nil || !os.SameFile(before, after) || !before.ModTime().Equal(after.ModTime()) ||
		after.Size() != before.Size() || !controlled(after) {
		return errArtifact
	}
	return nil
}

// Verify only the exact private native files that readelf resolves via their
// pinned RUNPATH. System-owned libraries are a separate host qualification.
func exactRuntime(ctx context.Context, root string) (string, error) {
	// The native binary contains this exact absolute RUNPATH. Do not
	// pretend that moving the executable changes its runtime resolution.
	if ctx.Err() != nil || root != "/home/darren/src/arbiter" || !canonicalDir(root) {
		return "", errArtifact
	}
	executable := filepath.Join(root, ninferprofile.RuntimeRelative)
	build := filepath.Dir(filepath.Dir(executable))
	base := filepath.Dir(build)
	privateLib := filepath.Join(base, "root/usr/lib/aarch64-linux-gnu")
	cudaLib := filepath.Join(base, "toolchain-13.4/root/usr/local/cuda-13.4/targets/sbsa-linux/lib")
	artifacts := []struct {
		path, hash string
		size       int64
		executable bool
	}{
		{executable, ninferprofile.ServerSHA256, 19943576, true},
		{filepath.Join(build, "lib/libninfer_ops.so"), ninferprofile.OpsSHA256, 762099640, false},
		{filepath.Join(build, "lib/libninfer_core.so"), "941ca0462b4fd22c6690cba43f56334df5e45ffd0e33ca47faa57a9bcb4092d7", 537656, false},
		{filepath.Join(build, "lib/libninfer_cpu.so"), "8956cb7f8ffec7f366b6b3972fcc54b8ce39a866983091c77b247f85677212f4", 83152, false},
		{filepath.Join(privateLib, "libcurl.so.4.8.0"), "7dbfdcfc7477543a8faef77905ff203107824c4a7cbc8b84c2f26635695ffa0c", 798104, false},
		{filepath.Join(privateLib, "libhwloc.so.15.7.0"), "43db4b0fdcb5052559c3c478ac6435e402679f2c54c77eb9080da5f458726450", 396320, false},
		{filepath.Join(privateLib, "libjpeg.so.8.2.2"), "d45014b67ae6df2f15c8fb3e86d37b78375deede47ef73b7c61e8b6b28c8223f", 395264, false},
		{filepath.Join(privateLib, "liburing.so.2.5"), "db3cef1cea7d0011476e4270321a77d25f43ff422c347883098005ead0b55655", 67592, false},
		{filepath.Join(cudaLib, "libcudart.so.13.4.92"), "5787a422ae23e45ab2f38f687f44b21b4d8aa0428fc3171cab80566211710967", 793872, false},
	}
	for _, a := range artifacts {
		if err := verifyFile(ctx, a.path, a.hash, a.size, a.executable); err != nil {
			return "", err
		}
	}
	for _, link := range []struct{ dir, name, target string }{
		{privateLib, "libcurl.so.4", "libcurl.so.4.8.0"},
		{privateLib, "libhwloc.so.15", "libhwloc.so.15.7.0"},
		{privateLib, "libjpeg.so.8", "libjpeg.so.8.2.2"},
		{privateLib, "liburing.so.2", "liburing.so.2.5"},
		{cudaLib, "libcudart.so.13", "libcudart.so.13.4.92"},
	} {
		got, err := os.Readlink(filepath.Join(link.dir, link.name))
		if err != nil || got != link.target {
			return "", errArtifact
		}
	}
	// Private RUNPATH directories are searched before the system cache.
	// Reject shadowing of any direct system SONAME or an alternate earlier
	// private dependency. The system loader/driver remain host-qualified.
	privateDirs := []string{privateLib, cudaLib, filepath.Join(build, "lib")}
	expected := map[string]string{
		"libninfer_ops.so":  filepath.Join(build, "lib/libninfer_ops.so"),
		"libninfer_core.so": filepath.Join(build, "lib/libninfer_core.so"),
		"libninfer_cpu.so":  filepath.Join(build, "lib/libninfer_cpu.so"),
		"libjpeg.so.8":      filepath.Join(privateLib, "libjpeg.so.8"),
		"libcurl.so.4":      filepath.Join(privateLib, "libcurl.so.4"),
		"libhwloc.so.15":    filepath.Join(privateLib, "libhwloc.so.15"),
		"liburing.so.2":     filepath.Join(privateLib, "liburing.so.2"),
		"libcudart.so.13":   filepath.Join(cudaLib, "libcudart.so.13"),
		"libavformat.so.60": "", "libavcodec.so.60": "", "libavutil.so.58": "",
		"libswscale.so.7": "", "libstdc++.so.6": "", "libm.so.6": "",
		"libgcc_s.so.1": "", "libc.so.6": "", "ld-linux-aarch64.so.1": "", "libcuda.so.1": "",
	}
	for _, dir := range privateDirs {
		if !canonicalDir(dir) {
			return "", errArtifact
		}
		for name, path := range expected {
			candidate := filepath.Join(dir, name)
			if candidate == path {
				continue
			}
			if _, err := os.Lstat(candidate); !os.IsNotExist(err) {
				return "", errArtifact
			}
		}
	}
	// The final CUDA lib64 RUNPATH is an exact alias, not a new search tree.
	cudaAlias := filepath.Join(base, "toolchain-13.4/root/usr/local/cuda-13.4/lib64")
	if target, err := os.Readlink(cudaAlias); err != nil || target != "targets/sbsa-linux/lib" {
		return "", errArtifact
	}
	if err := verifyFile(ctx, ninferprofile.CheckpointPath, ninferprofile.CheckpointSHA256, ninferprofile.CheckpointBytes, false); err != nil {
		return "", err
	}
	if ctx.Err() != nil {
		return "", errArtifact
	}
	return executable, nil
}
