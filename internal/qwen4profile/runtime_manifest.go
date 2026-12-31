package qwen4profile

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

const nativeRuntimeRoot = "/home/darren/src/arbiter/" + RuntimeDir
const runtimeManifestName = ".arbiter-runtime-manifest.jsonl"
const runtimeManifestSHA = "0d35e6b278fbc41dd74b06694795fa310a42558791a3d97ed1600c8e20885f85"

type runtimeEntry struct {
	Path   string `json:"path"`
	Kind   string `json:"kind"`
	Mode   uint32 `json:"mode"`
	Size   int64  `json:"size"`
	SHA    string `json:"sha256"`
	Target string `json:"target"`
}

// The approved manifest is a closed set, not an authority supplied by the
// runtime. Verify its compiled digest and all owned bytes once per generation.
func verifyRuntimeManifest(root, expected string) error {
	const bound = 32 << 20
	p := filepath.Join(root, runtimeManifestName)
	info, err := os.Lstat(p)
	if err != nil || !info.Mode().IsRegular() || !ownerControlled(info) || info.Mode().Perm() != 0600 || info.Size() > bound {
		return fmt.Errorf("Qwen4 runtime manifest missing or untrusted")
	}
	f, err := os.Open(p)
	if err != nil {
		return err
	}
	opened, err := f.Stat()
	if err != nil || !os.SameFile(info, opened) {
		f.Close()
		return fmt.Errorf("Qwen4 runtime manifest changed at open")
	}
	raw, readErr := io.ReadAll(io.LimitReader(f, bound+1))
	closeErr := f.Close()
	if readErr != nil || closeErr != nil || len(raw) > bound || int64(len(raw)) != info.Size() {
		return fmt.Errorf("Qwen4 runtime manifest unreadable")
	}
	sum := sha256.Sum256(raw)
	if hex.EncodeToString(sum[:]) != expected {
		return fmt.Errorf("Qwen4 runtime manifest SHA mismatch")
	}
	entries := map[string]runtimeEntry{}
	scanner := bufio.NewScanner(bytes.NewReader(raw))
	previous := ""
	for scanner.Scan() {
		var e runtimeEntry
		if err := json.Unmarshal(scanner.Bytes(), &e); err != nil {
			return err
		}
		if e.Path == "" || e.Path <= previous || e.Path == runtimeManifestName || filepath.IsAbs(e.Path) || filepath.Clean(e.Path) != e.Path || e.Path == ".." || strings.HasPrefix(e.Path, "../") {
			return fmt.Errorf("invalid Qwen4 runtime manifest path")
		}
		if e.Kind != "dir" && e.Kind != "file" && e.Kind != "link" {
			return fmt.Errorf("invalid Qwen4 runtime manifest type")
		}
		if e.Kind == "link" && (e.Path != "lib64" || e.Target != "lib") {
			return fmt.Errorf("unknown Qwen4 runtime link")
		}
		if e.Kind == "file" && (e.Size < 0 || len(e.SHA) != 64) {
			return fmt.Errorf("invalid Qwen4 runtime file record")
		}
		if e.Mode&^uint32(0777) != 0 || e.Mode&0022 != 0 {
			return fmt.Errorf("invalid Qwen4 runtime mode")
		}
		entries[e.Path] = e
		previous = e.Path
	}
	if err := scanner.Err(); err != nil {
		return err
	}
	if len(entries) == 0 {
		return fmt.Errorf("empty Qwen4 runtime manifest")
	}
	err = filepath.WalkDir(root, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if path == root || path == p {
			return nil
		}
		rel, e := filepath.Rel(root, path)
		if e != nil {
			return e
		}
		v, ok := entries[rel]
		if !ok {
			return fmt.Errorf("unreviewed Qwen4 runtime entry: %s", rel)
		}
		actual, e := d.Info()
		if e != nil {
			return e
		}
		switch v.Kind {
		case "dir":
			if !actual.IsDir() || !ownerControlled(actual) || uint32(actual.Mode().Perm()) != v.Mode {
				return fmt.Errorf("Qwen4 runtime directory mismatch: %s", rel)
			}
		case "link":
			target, e := os.Readlink(path)
			if e != nil || target != v.Target {
				return fmt.Errorf("Qwen4 runtime link mismatch: %s", rel)
			}
		case "file":
			if e := verifyRuntimeFile(path, actual, v); e != nil {
				return e
			}
		}
		delete(entries, rel)
		return nil
	})
	if err != nil {
		return err
	}
	if len(entries) != 0 {
		return fmt.Errorf("missing Qwen4 runtime entries")
	}
	return nil
}

func verifyRuntimeFile(path string, before os.FileInfo, entry runtimeEntry) error {
	s, ok := before.Sys().(*syscall.Stat_t)
	if !ok || s.Nlink != 1 || !before.Mode().IsRegular() || !ownerControlled(before) || uint32(before.Mode().Perm()) != entry.Mode || before.Size() != entry.Size {
		return fmt.Errorf("Qwen4 runtime file identity mismatch: %s", entry.Path)
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	opened, openErr := f.Stat()
	if openErr != nil || !os.SameFile(before, opened) {
		f.Close()
		return fmt.Errorf("Qwen4 runtime file changed at open: %s", entry.Path)
	}
	h := sha256.New()
	n, readErr := io.Copy(h, io.LimitReader(f, entry.Size+1))
	after, statErr := f.Stat()
	closeErr := f.Close()
	current, lstatErr := os.Lstat(path)
	if readErr != nil || statErr != nil || closeErr != nil || lstatErr != nil || !os.SameFile(before, after) || !os.SameFile(before, current) || before.Size() != after.Size() || before.Size() != current.Size() || before.ModTime() != after.ModTime() || before.ModTime() != current.ModTime() || before.Mode() != after.Mode() || before.Mode() != current.Mode() || n != entry.Size || hex.EncodeToString(h.Sum(nil)) != entry.SHA {
		return fmt.Errorf("Qwen4 runtime file digest mismatch: %s", entry.Path)
	}
	return nil
}

// Ubuntu's reviewed root-owned distro hook is the only system startup hook;
// the two approved venv .pth files are fixed by the full runtime manifest.
func verifySystemPython() error {
	// The reviewed Ubuntu sys.path has a nonexistent zip slot. Do not
	// allow it to become an unreviewed executable import source.
	if _, err := os.Lstat("/usr/lib/python312.zip"); !os.IsNotExist(err) {
		return fmt.Errorf("unexpected system Python zip import source")
	}
	for _, path := range []string{"/usr/lib/python3.12", "/usr/lib/python3.12/lib-dynload", "/etc/python3.12"} {
		info, err := os.Lstat(path)
		if err != nil || !info.IsDir() || info.Mode().Perm()&0022 != 0 {
			return fmt.Errorf("untrusted system Python root")
		}
		owner, ok := info.Sys().(*syscall.Stat_t)
		if !ok || owner.Uid != 0 {
			return fmt.Errorf("untrusted system Python owner")
		}
	}
	const hook = "/usr/lib/python3.12/sitecustomize.py"
	resolved, err := filepath.EvalSymlinks(hook)
	if err != nil || resolved != "/etc/python3.12/sitecustomize.py" {
		return fmt.Errorf("Qwen4 system Python hook redirected")
	}
	for _, item := range []struct {
		path, sha string
		size      int64
		mode      uint32
	}{
		{resolved, "43d81125d92376b1a69d53a71126a041cc9a18d8080e92dea0a2ae23be138b1e", 155, 0644},
		{"/usr/bin/python3.12", "77832184a9edb53ff4ad1610b22239791a593307586fce3594daaf748f74ad66", 7846264, 0755},
	} {
		info, e := os.Lstat(item.path)
		if e != nil || !info.Mode().IsRegular() {
			return fmt.Errorf("Qwen4 system Python identity unavailable")
		}
		s, ok := info.Sys().(*syscall.Stat_t)
		if !ok || s.Uid != 0 || info.Size() != item.size || uint32(info.Mode().Perm()) != item.mode {
			return fmt.Errorf("Qwen4 system Python identity mismatch")
		}
		data, e := os.ReadFile(item.path)
		if e != nil {
			return e
		}
		sum := sha256.Sum256(data)
		if hex.EncodeToString(sum[:]) != item.sha {
			return fmt.Errorf("Qwen4 system Python digest mismatch")
		}
	}
	return nil
}

// Check actual isolated import roots before launching the native model. This
// Python snippet imports only stdlib modules; no model code or GPU libraries.
func VerifyRuntimeImportIdentity(executable string) error {
	interpreter := filepath.Join(filepath.Dir(executable), "python")
	const check = `import sys,importlib.util,os
root=sys.argv[1]
site=root+'/lib/python3.12/site-packages'
cutlass=site+'/nvidia_cutlass_dsl/dsl_packages'
assert sys.prefix==root and sys.base_prefix=='/usr' and sys.executable==root+'/bin/python'
assert sys.flags.isolated and sys.flags.safe_path and sys.dont_write_bytecode and sys.flags.no_user_site
assert sys.path==[cutlass,cutlass,'/usr/lib/python312.zip','/usr/lib/python3.12','/usr/lib/python3.12/lib-dynload',site]
for module in ('vllm','transformers','tiktoken'):
    assert importlib.util.find_spec(module).origin==site+'/'+module+'/__init__.py'
assert importlib.util.find_spec('usercustomize') is None
assert importlib.util.find_spec('apport_python_hook') is None
assert os.path.realpath(importlib.util.find_spec('sitecustomize').origin)=='/etc/python3.12/sitecustomize.py'
print('QWEN4_RUNTIME_IMPORT_IDENTITY_OK')`
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, interpreter, "-I", "-B", "-c", check, filepath.Dir(filepath.Dir(executable)))
	cmd.Env = RuntimeEnvironment(os.Environ())
	out, err := cmd.Output()
	if err != nil || string(out) != "QWEN4_RUNTIME_IMPORT_IDENTITY_OK\n" {
		return fmt.Errorf("Qwen4 native runtime import identity failed")
	}
	return nil
}
