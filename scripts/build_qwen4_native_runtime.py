#!/usr/bin/env python3
"""Build the approved independent Qwen4 native-tokenizer runtime from local bytes.

No installation, model repository code, package download, hardlinks to the
base, or generic source/destination override. The exact private manifests
are required inputs; the new runtime is unused until independently verified
and the normal Arbiter profile lands.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile

ROOT = Path("/home/darren/src/arbiter")
BASE = ROOT / ".venv-vllm-qwen4-0.36"
TARGET = ROOT / ".venv-vllm-qwen4-0.36-native-6874bfb4"
MANIFEST_NAME = ".arbiter-runtime-manifest.jsonl"
BASE_SHA = "49383f1cdb545e2946e8578e2f8ee08859f84386e7094b5edc6a35c833bde0f3"
TARGET_SHA = "0d35e6b278fbc41dd74b06694795fa310a42558791a3d97ed1600c8e20885f85"
CAP = 200_000_000_000
RESERVE = 2_000_000_000
PATCH = {
    "lib/python3.12/site-packages/vllm/tokenizers/registry.py": "vllm/tokenizers/registry.py",
    "lib/python3.12/site-packages/vllm/config/model.py": "vllm/config/model.py",
    "lib/python3.12/site-packages/vllm/tokenizers/qwen4.py": "vllm/tokenizers/qwen4.py",
    "lib/python3.12/site-packages/vllm/tokenizers/qwen4_encoding.py": "vllm/tokenizers/qwen4_encoding.py",
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def fp(s):
    return (s.st_dev, s.st_ino, s.st_uid, s.st_mode, s.st_size, s.st_mtime_ns)

def read_manifest(path, expected):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_size < 32 << 20, "untrusted runtime manifest input")
    raw = path.read_bytes()
    require(len(raw) == info.st_size and sha(raw) == expected, "wrong exact runtime manifest")
    listed = {}
    previous = ""
    for line in raw.splitlines():
        v = json.loads(line)
        rel = v["path"]
        p = Path(rel)
        require(rel > previous and not p.is_absolute() and ".." not in p.parts
                and p.as_posix() == rel and rel != MANIFEST_NAME,
                "invalid runtime manifest path")
        previous = rel
        require(v["kind"] in {"dir", "file", "link"}, "invalid entry")
        if v["kind"] == "link":
            require(rel == "lib64" and v["target"] == "lib", "unknown runtime link")
        else:
            require(0 <= v["mode"] <= 0o777, "unknown mode")
        if v["kind"] == "file":
            require(v["size"] >= 0 and len(v["sha256"]) == 64, "unknown file identity")
        listed[rel] = v
    return raw, listed

def tree_names(root, old=False):
    result = set()
    for current, dirs, files in os.walk(root, followlinks=False):
        current = Path(current)
        if old:
            dirs[:] = [x for x in dirs if x != "__pycache__"]
        for name in dirs + files:
            p = current / name
            rel = p.relative_to(root).as_posix()
            if old and rel.endswith(".pyc"):
                continue
            if not old and rel == MANIFEST_NAME:
                continue
            result.add(rel)
    return result

def checked_stat(p, v):
    s = p.lstat()
    require(s.st_uid in {0, os.geteuid()}, "unexpected owner")
    if v["kind"] == "link":
        require(stat.S_ISLNK(s.st_mode) and os.readlink(p) == v["target"], "link changed")
    else:
        require(stat.S_IMODE(s.st_mode) == v["mode"], "mode changed")
        if v["kind"] == "dir":
            require(stat.S_ISDIR(s.st_mode), "directory changed")
        else:
            require(stat.S_ISREG(s.st_mode) and s.st_size == v["size"], "file changed")
    return s

def read_exact(p, v):
    s = checked_stat(p, v)
    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as f:
        require(fp(os.fstat(f.fileno())) == fp(s), "source changed opening")
        data = f.read(v["size"] + 1)
        require(fp(os.fstat(f.fileno())) == fp(s), "source changed reading")
    require(fp(p.lstat()) == fp(s) and len(data) == v["size"]
            and sha(data) == v["sha256"], "source SHA mismatch")
    return data

def copy_exact(source, dest, old, expected):
    s = checked_stat(source, old)
    rd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
    wr = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    h = hashlib.sha256()
    with os.fdopen(rd, "rb") as inp, os.fdopen(wr, "wb") as out:
        require(fp(os.fstat(inp.fileno())) == fp(s), "source changed opening")
        count = 0
        for block in iter(lambda: inp.read(1 << 20), b""):
            count += len(block)
            require(count <= old["size"], "source grew")
            h.update(block)
            out.write(block)
        require(fp(os.fstat(inp.fileno())) == fp(s), "source changed copying")
        require(count == old["size"] == expected["size"]
                and h.hexdigest() == old["sha256"] == expected["sha256"], "copy digest mismatch")
        os.fchmod(out.fileno(), expected["mode"])
        out.flush()
        os.fsync(out.fileno())
    require(fp(source.lstat()) == fp(s), "source changed after copy")

def write_exact(dest, data, expected):
    require(len(data) == expected["size"] and sha(data) == expected["sha256"],
            "transformed bytes do not match reviewed manifest")
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        os.fchmod(f.fileno(), expected["mode"])
        f.flush()
        os.fsync(f.fileno())

def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def used_root():
    x = os.statvfs(ROOT)
    return (x.f_blocks - x.f_bfree) * x.f_frsize

def verify_tree(root, expected):
    require(tree_names(root) == set(expected), "runtime entries mismatch")
    for rel, v in expected.items():
        p = root / rel
        s = checked_stat(p, v)
        if v["kind"] == "file":
            require(s.st_nlink == 1, "runtime file is not an independent copy")
            with p.open("rb") as f:
                require(hashlib.file_digest(f, "sha256").hexdigest() == v["sha256"], "runtime hash mismatch")
            require(fp(p.lstat()) == fp(s), "runtime changed while verifying")

def publish(stage, native_manifest):
    _, after = read_manifest(native_manifest, TARGET_SHA)
    require(stage.parent == ROOT and stage.name.startswith(TARGET.name + ".staging-")
            and stage.resolve() == stage and stage.is_dir(), "wrong staging directory")
    identity = stage.lstat()
    require(identity.st_uid == os.geteuid() and stat.S_IMODE(identity.st_mode) == 0o700,
            "untrusted staging owner")
    verify_tree(stage, after)
    require(sha((stage / MANIFEST_NAME).read_bytes()) == TARGET_SHA, "missing stage manifest")
    require(fp(stage.lstat()) == fp(identity), "staging directory changed")
    require(used_root() + RESERVE < CAP, "runtime copy exceeds policy headroom")
    # Linux renameat2 guarantees a concurrent existing target is never replaced.
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = libc.renameat2
    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    renameat2.restype = ctypes.c_int
    if renameat2(-100, os.fsencode(stage), -100, os.fsencode(TARGET), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    # Once renamed, never delete the published target, including upon fsync failure.
    sync_dir(ROOT)
    print("Verified native runtime source copy", TARGET, TARGET_SHA, flush=True)


def build(base_manifest, native_manifest, donor):
    _, before = read_manifest(base_manifest, BASE_SHA)
    target_bytes, after = read_manifest(native_manifest, TARGET_SHA)
    require(ROOT.resolve() == ROOT and BASE.resolve() == BASE and BASE.is_dir()
            and BASE.stat().st_dev == ROOT.stat().st_dev and not os.path.lexists(TARGET),
            "wrong base or target already exists")
    require(tree_names(BASE, old=True) == set(before), "base tree changed")
    require(set(after) - set(before) == set(PATCH) - set(before)
            and not set(before) - set(after), "unexpected manifest change")
    allocated_estimate = sum(((v["size"] + 4095) // 4096) * 4096
                             for v in after.values() if v["kind"] == "file")
    require(used_root() + allocated_estimate + RESERVE < CAP, "insufficient policy headroom")
    stage = Path(tempfile.mkdtemp(prefix=TARGET.name + ".staging-", dir=ROOT))
    stage_identity = stage.lstat()
    try:
        for rel, v in after.items():
            p = stage / rel
            old = before.get(rel)
            if old is not None:
                checked_stat(BASE / rel, old)
                require(old["kind"] == v["kind"], "entry type changed")
            if v["kind"] == "dir":
                p.mkdir(mode=0o700)
            elif v["kind"] == "link":
                os.symlink(v["target"], p)
            elif rel in PATCH:
                if old is not None:
                    read_exact(BASE / rel, old)
                write_exact(p, (donor / PATCH[rel]).read_bytes(), v)
            elif old is not None and old["sha256"] == v["sha256"]:
                copy_exact(BASE / rel, p, old, v)
            else:
                require(old is not None and (rel == "pyvenv.cfg" or rel.startswith("bin/"))
                        and old["size"] <= 1 << 20, "unexpected runtime relocation")
                data = read_exact(BASE / rel, old)
                data.decode("utf-8")
                require(str(BASE).encode() in data, "relocation preimage changed")
                write_exact(p, data.replace(str(BASE).encode(), str(TARGET).encode()), v)
        # Set final directory permissions after their children exist.
        for rel, v in reversed(list(after.items())):
            if v["kind"] == "dir":
                os.chmod(stage / rel, v["mode"])
                sync_dir(stage / rel)
        write_exact(stage / MANIFEST_NAME, target_bytes,
                    {"size": len(target_bytes), "sha256": TARGET_SHA, "mode": 0o600})
        verify_tree(stage, after)
        require(used_root() + RESERVE < CAP, "runtime copy exceeds policy headroom")
        sync_dir(stage)
        sync_dir(ROOT)
        print("Verified private staging copy", stage, TARGET_SHA, flush=True)
    except BaseException:
        if stage.is_dir() and not stage.is_symlink():
            current = stage.lstat()
            if (current.st_dev, current.st_ino) == (stage_identity.st_dev, stage_identity.st_ino):
                shutil.rmtree(stage)
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-manifest", type=Path)
    parser.add_argument("--native-manifest", type=Path, required=True)
    parser.add_argument("--backport-dir", type=Path)
    parser.add_argument("--publish-stage", type=Path)
    args = parser.parse_args()
    if args.publish_stage is not None:
        require(args.base_manifest is None and args.backport_dir is None, "publication is separate")
        publish(args.publish_stage, args.native_manifest)
    else:
        require(args.base_manifest is not None and args.backport_dir is not None, "missing build inputs")
        build(args.base_manifest, args.native_manifest, args.backport_dir)
