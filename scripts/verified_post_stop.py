#!/usr/bin/env python3
# Deliberately Spark-specific. Configure this script's absolute argv in the
# existing post_stop_command only for an authorized maintenance deployment.
import argparse
import hashlib
import json
import os
import secrets
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SSH = ("/usr/bin/ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
       "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3",
       "darren@10.0.0.254")
REMOTE_BINARY = "/home/darren/src/arbiter/arbiter-go"
WORK = "/home/darren/storage-repair-20261104/"
FINALIZER = (*SSH, WORK + "run-final-log-layout")
STORAGE_PREFLIGHT = (*SSH, "/home/darren/bin/spark-storage-check.py", "full")
STARTUP_VERIFY = (*SSH, "/usr/bin/python3", WORK + "finalize-log-layout.py", "--check-ready")
AUTO_START = (*SSH, "/home/darren/local/auto/run", "start", "arbiter")
HEALTH = (*SSH, "/usr/bin/curl", "-fsS", "--max-time", "5", "http://127.0.0.1:8400/v1/health")


def output(command, timeout=5):
    # Inherit the generic hook's process group: its 120s kill includes SSH.
    # Never start a detached session that could outlive the outer hook.
    return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, check=True, timeout=timeout, shell=False).stdout


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_hex(value, length):
    if not isinstance(value, str) or not re.fullmatch(f"[0-9a-f]{{{length}}}", value):
        raise ValueError(f"invalid {length}-digit hexadecimal identity: {value!r}")
    return value


def revision_from_metadata(metadata, revision, expected_path="arbiter/cmd/arbiter"):
    require_hex(revision, 40)
    fields = {}
    for line in metadata.splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 2 and parts[0] == "build" and "=" in parts[1]:
            key, value = parts[1].split("=", 1)
            if key in fields:
                raise ValueError(f"duplicate Go build field: {key}")
            fields[key] = value
    required = {"GOOS": "linux", "GOARCH": "arm64", "vcs": "git",
                "vcs.revision": revision, "vcs.modified": "false"}
    if any(fields.get(key) != value for key, value in required.items()):
        raise ValueError(f"artifact is not a clean Linux ARM64 build of {revision}: {fields}")
    if "\tpath\t" + expected_path not in metadata.splitlines():
        raise ValueError("artifact is not arbiter/cmd/arbiter")
    return revision


def local_candidate(root=ROOT):
    artifact = root / "arbiter-linux-arm64"
    if artifact.is_symlink() or not artifact.is_file():
        raise ValueError(f"candidate must be a regular artifact: {artifact}")
    revision = output(["git", "-C", str(root), "rev-parse", "HEAD"]).strip()
    if output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"]):
        raise ValueError(f"tracked candidate sources are dirty: {root}")
    tracked = output(["git", "-C", str(root), "ls-files", "-z"]).split("\0")
    if any((root / name).stat().st_mtime_ns > artifact.stat().st_mtime_ns
           for name in tracked if name):
        raise ValueError(f"candidate predates checked-out sources; rebuild {artifact}")
    metadata = output(["go", "version", "-m", str(artifact)])
    revision_from_metadata(metadata, revision)
    return digest(artifact), revision



def local_workers(revision,root=ROOT):
    result=[]
    for name in ("llm-worker","vllm-chat-worker","vllm-worker","ninfer-chat-worker"):
        artifact=root/(name+"-linux-arm64")
        if artifact.is_symlink() or not artifact.is_file():
            raise ValueError("worker must be regular artifact")
        revision_from_metadata(output(["go","version","-m",str(artifact)]),revision,"arbiter/cmd/"+name)
        result.append(digest(artifact))
    return result

def remote_digest():
    result = output([*SSH, "/usr/bin/sha256sum", "--", REMOTE_BINARY], timeout=10)
    match = re.fullmatch(r"([0-9a-f]{64})  " + re.escape(REMOTE_BINARY) + r"\n", result)
    if not match:
        raise ValueError(f"unexpected remote SHA256 response: {result!r}")
    return match[1]


def prove_installed(expected):
    require_hex(expected, 64)
    actual = remote_digest()
    if actual != expected:
        raise ValueError(f"installed candidate SHA256 mismatch: expected {expected}, got {actual}")


def approval_command(sha, revision):
    require_hex(sha, 64)
    require_hex(revision, 40)
    return [*SSH, "/usr/bin/sudo", "-n", "/usr/bin/timeout", "--signal=TERM",
            "--kill-after=2s", "5s", "/usr/bin/python3", WORK + "finalize-log-layout.py",
            "--approve-candidate", sha, revision]


def validate_approval(text, sha, revision):
    response = json.loads(text)
    expected = {"status": "approved", "sha256": sha, "source_revision": revision,
                "approval": "explicit greenline post-stop candidate"}
    if response != expected:
        raise ValueError(f"candidate approval did not attest exact identity: {response!r}")


def rollback_parts(receipt):
    parts = receipt.split(":")
    if len(parts) != 3:
        raise ValueError("invalid approved-prior rollback receipt")
    return require_hex(parts[0], 32), require_hex(parts[1], 64), require_hex(parts[2], 64)


def remote_rollback(action, *args):
    if action not in {"prepare", "verify-before-stop", "install", "restore", "verify-running", "verify-prior-running", "start-ready", "discard", "install-workers", "verify-deployed", "verify-stopped", "acquire-deploy", "verify-deploy", "release-deploy"}:
        raise ValueError("invalid rollback action")
    # Exact identities only; never interpolate user text into a remote shell.
    for arg in args:
        if len(arg) not in (32, 64):
            raise ValueError("invalid rollback argument")
        require_hex(arg, len(arg))
    lock=os.environ.get("ARBITER_DEPLOY_EXCLUSIVE")
    if lock and action not in {"acquire-deploy","verify-deploy","release-deploy"}:
        args=(*args,"--lock",require_hex(lock,32))
    source = (ROOT / "scripts/spark_deploy_rollback.py").read_text()
    try:
        return subprocess.run([*SSH, "/usr/bin/python3", "-", action, *args],
                              input=source, capture_output=True, text=True,
                              check=True, timeout=10 if action in {"verify-running","start-ready","discard","verify-before-stop"} else 30, shell=False).stdout.strip()
    except subprocess.CalledProcessError as exc:
        print((exc.stderr or "")[:1024],file=sys.stderr)
        raise


def verify_existing_approval():
    # Existing Auto startup policy, not an approval grant.
    output(STARTUP_VERIFY, timeout=20)


def prepare_rollback():
    # The full storage check must succeed while the old approved service
    # still runs. The stopped-window finalizer repeats its own checks.
    try:
        sys.stderr.write(output(STORAGE_PREFLIGHT, timeout=30))
    except subprocess.CalledProcessError as exc:
        # Preserve the actual pre-stop guard diagnostics without any
        # mutation or retry of the stopped-window maintenance operation.
        sys.stderr.write((exc.stdout or "")[:4096])
        sys.stderr.write((exc.stderr or "")[:4096])
        raise
    candidate, revision = local_candidate()
    workers=local_workers(revision)
    prior = remote_digest()
    verify_existing_approval()
    token = require_hex(remote_rollback("prepare", prior, candidate,*workers), 32)
    try:
        prove_installed(prior)
        verify_existing_approval()
    except (ValueError, OSError, subprocess.SubprocessError):
        # No stop has happened; retain only if exact discard itself fails.
        remote_rollback("discard", token, prior)
        raise
    return ":".join((token, prior, candidate))


def verify_before_stop(receipt):
    token,prior,candidate=rollback_parts(receipt)
    remote_rollback("verify-before-stop",token,prior,candidate)


def install_candidate(receipt):
    token,prior,candidate=rollback_parts(receipt)
    remote_rollback("install",token,prior,candidate)
    prove_installed(candidate)



def install_workers(receipt):
    remote_rollback("install-workers",*rollback_parts(receipt))


def verify_deployed():
    sha,revision=local_candidate()
    remote_rollback("verify-deployed",sha,*local_workers(revision))
    verify_existing_approval()

def restore_rollback(receipt):
    token, prior, candidate = rollback_parts(receipt)
    remote_rollback("restore", token, prior, candidate)
    prove_installed(prior)
    verify_existing_approval()
    # Auto owns startup and still checks its approved hash. A racing
    # listener is never killed; only exact prior identity can be accepted.
    start_error = None
    readiness = remote_rollback("start-ready", token,prior,candidate)
    if readiness == "stopped":
        try:
            output(AUTO_START, timeout=35)
        except subprocess.SubprocessError as exc:
            start_error = exc
    elif readiness != "prior-running":
        raise ValueError("unexpected prior startup readiness")
    deadline=time.monotonic()+30
    for _ in range(6):
        if time.monotonic()>=deadline:
            break
        try:
            remote_rollback("verify-prior-running", token,prior,candidate)
            health = json.loads(output(HEALTH, timeout=10))
            if isinstance(health, dict) and health.get("status") == "ok":
                remote_rollback("verify-prior-running",token,prior,candidate)
                remote_rollback("discard", token, prior)
                print(f"restored exact approved prior Arbiter: {prior}", flush=True)
                return
        except (ValueError, OSError, subprocess.SubprocessError):
            pass
        time.sleep(1)
    if start_error is not None:
        raise start_error
    raise ValueError("prior Arbiter identity/health not verified after Auto startup")


def discard_rollback(receipt):
    token, prior, _ = rollback_parts(receipt)
    remote_rollback("discard", token, prior)


def execute(receipt=None):
    sha, revision = local_candidate()
    if receipt:
        token,prior,candidate=rollback_parts(receipt)
        if sha!=candidate:raise ValueError("configured hook candidate differs from retained receipt")
        remote_rollback("verify-stopped",token,prior,candidate)
    prove_installed(sha)
    # The prepared remote launcher independently bounds finalization + recovery.
    # Stream its diagnostics; never hide a recovery failure or substitute a binary.
    subprocess.run(FINALIZER, stdin=subprocess.DEVNULL, check=True, timeout=110, shell=False)
    prove_installed(sha)
    if receipt:remote_rollback("verify-stopped",*rollback_parts(receipt))
    validate_approval(output(approval_command(sha, revision), timeout=10), sha, revision)
    print(f"verified installed candidate approved: {sha} ({revision})", flush=True)



def exclusive_deploy():
    # Existing Greenline/owner maintenance must exclude manual Auto starts
    # and other out-of-protocol mutators throughout this transaction. This
    # cooperative lock serializes this exact deployment across hosts only.
    if os.environ.get("ARBITER_DEPLOY_EXCLUSIVE"):
        raise ValueError("nested deploy lock acquisition")
    token=secrets.token_hex(16)
    remote_rollback("acquire-deploy",token)
    env={**os.environ,"ARBITER_DEPLOY_EXCLUSIVE":token}
    # Same checkout, no arbitrary argument or executable selection. If
    # forcibly killed or unable to prove child exit, leave the receipt for
    # the maintenance owner; don't let another deployment steal it.
    result=subprocess.run(["/bin/bash",str(ROOT/"deploy-to-spark.sh")],env=env,check=False)
    if result.returncode==0:
        remote_rollback("release-deploy",token)
    else:
        # A nonzero shell exit does not prove any remote in-flight helper
        # has stopped, nor that rollback reached its terminal verified state.
        # Keep the private receipt for the maintenance owner to reconcile.
        print("deployment failed or interrupted; exclusive receipt retained pending exact owner reconciliation",file=sys.stderr)
    return result.returncode if result.returncode>=0 else 128-result.returncode

def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify installed candidate, finalize storage, approve exact SHA")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--prepare-rollback", action="store_true")
    mode.add_argument("--restore-rollback")
    mode.add_argument("--install-candidate")
    mode.add_argument("--verify-before-stop")
    mode.add_argument("--discard-rollback")
    mode.add_argument("--install-workers")
    mode.add_argument("--verify-deployed",action="store_true")
    mode.add_argument("--verify-stopped")
    mode.add_argument("--deploy-exclusive",action="store_true")
    mode.add_argument("--verify-deploy-lock")
    parser.add_argument("--receipt")
    args=parser.parse_args(argv)
    try:
        if args.deploy_exclusive:
            return exclusive_deploy()
        elif args.verify_deploy_lock:
            remote_rollback("verify-deploy",args.verify_deploy_lock)
        elif args.execute:
            execute(args.receipt)
        elif args.prepare_rollback:
            print(prepare_rollback(), flush=True)
        elif args.restore_rollback:
            restore_rollback(args.restore_rollback)
        elif args.install_candidate:
            install_candidate(args.install_candidate)
        elif args.verify_before_stop:
            verify_before_stop(args.verify_before_stop)
        elif args.install_workers:
            install_workers(args.install_workers)
        elif args.verify_stopped:
            remote_rollback("verify-stopped",*rollback_parts(args.verify_stopped))
        elif args.verify_deployed:
            verify_deployed()
        else:
            discard_rollback(args.discard_rollback)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"verified post-stop failed closed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
