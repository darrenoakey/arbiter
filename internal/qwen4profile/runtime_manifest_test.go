package qwen4profile

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestRuntimeManifestClosedAndIndependent(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	data := []byte("synthetic runtime data")
	sum := sha256.Sum256(data)
	if err := os.Mkdir(filepath.Join(root, "lib"), 0700); err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(root, "lib", "fixture")
	if err := os.WriteFile(file, data, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("lib", filepath.Join(root, "lib64")); err != nil {
		t.Fatal(err)
	}
	entries := []runtimeEntry{{Path: "lib", Kind: "dir", Mode: 0700}, {Path: "lib/fixture", Kind: "file", Mode: 0600, Size: int64(len(data)), SHA: hex.EncodeToString(sum[:])}, {Path: "lib64", Kind: "link", Target: "lib"}}
	var manifest []byte
	for _, e := range entries {
		raw, err := json.Marshal(e)
		if err != nil {
			t.Fatal(err)
		}
		manifest = append(manifest, raw...)
		manifest = append(manifest, '\n')
	}
	h := sha256.Sum256(manifest)
	expected := hex.EncodeToString(h[:])
	if err := os.WriteFile(filepath.Join(root, runtimeManifestName), manifest, 0600); err != nil {
		t.Fatal(err)
	}
	if err := verifyRuntimeManifest(root, expected); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "extra.pth"), []byte("synthetic"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := verifyRuntimeManifest(root, expected); err == nil {
		t.Fatal("extra startup hook accepted")
	}
	if err := os.Remove(filepath.Join(root, "extra.pth")); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(file, filepath.Join(root, "outside-copy")); err != nil {
		t.Fatal(err)
	}
	if err := verifyRuntimeManifest(root, expected); err == nil {
		t.Fatal("hard-linked file accepted")
	}
	if err := os.Remove(filepath.Join(root, "outside-copy")); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file, []byte("changed runtime data"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := verifyRuntimeManifest(root, expected); err == nil {
		t.Fatal("changed file accepted")
	}
	if err := os.WriteFile(file, data, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(file); err != nil {
		t.Fatal(err)
	}
	if err := verifyRuntimeManifest(root, expected); err == nil {
		t.Fatal("missing file accepted")
	}
}
