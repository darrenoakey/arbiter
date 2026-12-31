#!/usr/bin/env python3
"""Exact prior Spark binary custody during an owned, drained deployment.

Runs remotely only through the verified local hook. No approval mutation,
process signals, arbitrary paths or generic service operations here.
"""
import hashlib
import grp
import pwd
import json
import os
import re
import secrets
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/darren/src/arbiter")
LIVE = ROOT / "arbiter-go"
LOCAL = ROOT  # retention must be on the same filesystem as LIVE
PORT = "8400"
WORKER_NAMES=("llm-worker","vllm-chat-worker","vllm-worker","ninfer-chat-worker")
OPTIONAL_PRIOR_WORKER="ninfer-chat-worker"
CONFIG_NAMES=("config.json","config.toml")
AUTO_STATE=Path("/home/darren/local/auto/local/state.json")
AUTO_RUN="/home/darren/local/auto/run"
WATCH_VERSION="serialized-explicit-stop-v2"
AUTO_RUNTIME_HASHES={
    "run":"70b93ee3dbd26d36ce529dc7a6152197f682b72ee2da697457fb8c7c48678e5a",
    "src/daemon_manager.py":"8bda49f74840a8df1f4ac9dccc35080d53d48da4eb16fc9372b0b8d006c52572",
    "src/installer.py":"48cfb7f00fab5a0e54fd46436d09aa6e9159564a23045f39ad15080bb855ffd9",
}
APPROVED_HISTORY=Path("/home/darren/storage-repair-20261104/rollback-artifacts/approved-history")



def exact_hex(text, size):
    if not isinstance(text,str) or not re.fullmatch(r"[0-9a-f]{" + str(size) + r"}", text):
        raise ValueError("invalid rollback identity")
    return text


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def owner_regular(path):
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o022:
        raise ValueError("rollback operand is not a trusted owner regular file")
    return st


def owner_private_primary_group(gid):
    # Spark's existing repository is 0775 in Darren's own primary
    # group. Accept group write only when the actual owner is the sole
    # primary account and there are no other listed supplemental members.
    try:
        user=pwd.getpwuid(os.geteuid())
        group=grp.getgrgid(gid)
        primary_users={entry.pw_uid for entry in pwd.getpwall() if entry.pw_gid==gid}
        return (gid==user.pw_gid==os.getegid() and primary_users=={user.pw_uid}
                and set(group.gr_mem)<={user.pw_name})
    except (KeyError,OSError):
        return False


def owner_directory(path, private=False):
    st = path.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o002:
        raise ValueError("rollback directory is not trusted owner directory")
    if private:
        if stat.S_IMODE(st.st_mode) != 0o700:
            raise ValueError("rollback directory is not private")
    elif st.st_mode & 0o020 and not owner_private_primary_group(st.st_gid):
        raise ValueError("rollback root writable by another group member")
    return st


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def listener_pid():
    result = subprocess.run(["/usr/bin/lsof", "-t", "-nP", "-iTCP:" + PORT, "-sTCP:LISTEN"],
                            capture_output=True, text=True, timeout=5, check=False)
    # lsof returns status 1 and no output when no matching listener exists.
    # Warnings or multiple owners are not evidence that the port is free.
    if result.returncode == 1 and not result.stdout and not result.stderr:
        # /proc/lsof visibility can omit another UID's listener. The
        # kernel socket census must independently report no TCP listener.
        sockets = subprocess.run(["/usr/bin/ss", "-H", "-ltn", "sport = :" + PORT],
                                 capture_output=True,text=True,timeout=5,check=False)
        if sockets.returncode != 0 or sockets.stderr or sockets.stdout.strip():
            raise ValueError("kernel socket census did not prove port free")
        return None
    if result.returncode != 0 or result.stderr:
        raise ValueError("cannot prove exclusive Arbiter listener state")
    pids = result.stdout.splitlines()
    if len(pids) != 1 or not re.fullmatch(r"[1-9][0-9]*", pids[0]):
        raise ValueError("unexpected or multiple listener owners")
    return int(pids[0])


def prove_running(sha):
    pid = listener_pid()
    if pid is None:
        raise ValueError("expected approved Arbiter listener is absent")
    proc = Path("/proc") / str(pid)
    exe = proc / "exe"
    def birth():
        fields=(proc/"stat").read_text().rsplit(")",1)[1].split()
        if len(fields)<20 or not fields[19].isdigit():
            raise ValueError("invalid listener process birth")
        return fields[19]
    started=birth()
    if os.readlink(exe) != str(LIVE):
        raise ValueError("listener executable is not the installed Arbiter")
    before = owner_regular(LIVE)
    proc_stat = exe.stat()
    if (proc_stat.st_dev, proc_stat.st_ino) != (before.st_dev, before.st_ino):
        raise ValueError("listener and installed binary are not same inode")
    if digest(exe) != sha or digest(LIVE) != sha or listener_pid() != pid:
        raise ValueError("listener binary changed during rollback preparation")
    after = owner_regular(LIVE)
    if (after.st_dev, after.st_ino) != (before.st_dev, before.st_ino) or os.readlink(exe) != str(LIVE) or birth()!=started:
        raise ValueError("listener identity changed")
    return (pid,started)


def no_duplicate_json(pairs):
    result={}
    for k,v in pairs:
        if k in result: raise ValueError("duplicate JSON field")
        result[k]=v
    return result


def trusted_owner_file(path, allow_private_group=False):
    st=path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.geteuid() or st.st_mode&0o002:
        raise ValueError("untrusted owner file")
    if st.st_mode&0o020 and not (allow_private_group and owner_private_primary_group(st.st_gid)):
        raise ValueError("owner file writable by another group member")
    return st


def auto_state():
    info=trusted_owner_file(AUTO_STATE,allow_private_group=True)
    if info.st_size>1024*1024:raise ValueError("Auto state exceeds bounded parser")
    fd=os.open(AUTO_STATE,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,"rb") as stream:
        data=stream.read(1024*1024+1)
    if len(data)>1024*1024:raise ValueError("Auto state exceeds bounded parser")
    return json.loads(data,object_pairs_hook=no_duplicate_json)


def kernel_birth(pid):
    fields=(Path("/proc")/str(pid)/"stat").read_text().rsplit(")",1)[1].split()
    if len(fields)<20 or not fields[19].isdigit():raise ValueError("native process birth unavailable")
    return fields[19]



def sole_watcher(pid):
    # Census only current uid processes, do not disclose their command lines.
    result=subprocess.run(["/usr/bin/ps","-u",str(os.geteuid()),"-o","pid="],capture_output=True,text=True,timeout=5,check=True)
    ids=result.stdout.split()
    if result.stderr or len(ids)>32768 or any(not v.isdigit() for v in ids):
        raise ValueError("Auto watcher census incomplete")
    matches=[]
    for value in ids:
        proc=Path("/proc")/value
        try:
            argv=proc.joinpath("cmdline").read_bytes().rstrip(b"\0").split(b"\0")
            if len(argv)<2 or argv[-1]!=b"watch":continue
            script=Path(os.fsdecode(argv[-2]))
            if not script.is_absolute():script=proc.joinpath("cwd").resolve()/script
            if script.resolve()==Path(AUTO_RUN):matches.append(int(value))
        except FileNotFoundError:
            if int(value)==pid:raise
            continue
    if matches!=[pid]:raise ValueError("exactly one current Auto watcher was not proven")

def verify_live_auto_watcher():
    for name,expected in AUTO_RUNTIME_HASHES.items():
        path=Path(AUTO_RUN).parent/name
        trusted_owner_file(path)
        if digest(path)!=expected:raise ValueError("Auto runtime source differs from reviewed v2 lifecycle")
    proof=auto_state().get("lifecycle_watch")
    if not isinstance(proof,dict) or set(proof)!={"version","pid","start_time","birth_ticks","boot_id"} or proof["version"]!=WATCH_VERSION:
        raise ValueError("live Auto watcher lifecycle attestation absent or unsupported")
    pid=proof["pid"]
    if type(pid) is not int or pid<=1 or not isinstance(proof["start_time"],str) or not isinstance(proof["birth_ticks"],str):
        raise ValueError("invalid Auto watcher attestation")
    result=subprocess.run(["/usr/bin/systemctl","--user","show","auto.service","--property=MainPID,ActiveState,SubState,InvocationID"],
                          capture_output=True,text=True,timeout=5,check=True)
    if result.stderr:raise ValueError("Auto watcher state not observable")
    fields={}
    for line in result.stdout.splitlines():
        k,v=line.split("=",1)
        if k in fields:raise ValueError("duplicate Auto unit field")
        fields[k]=v
    invocation=fields.pop("InvocationID",None)
    exact_hex(invocation,32)
    if fields!={"MainPID":str(pid),"ActiveState":"active","SubState":"running"}:
        raise ValueError("Auto attestation is not the current live watcher")
    proc=Path("/proc")/str(pid)
    argv=proc.joinpath("cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    if len(argv)!=3 or argv[1:]!=[AUTO_RUN.encode(),b"watch"] or kernel_birth(pid)!=proof["birth_ticks"] or Path("/proc/sys/kernel/random/boot_id").read_text().strip()!=proof["boot_id"]:
        raise ValueError("Auto attestation does not match native watcher process")
    start=subprocess.run(["/usr/bin/ps","-p",str(pid),"-o","lstart="],capture_output=True,text=True,timeout=5,check=True)
    if start.stdout.strip()!=proof["start_time"]:raise ValueError("Auto watcher start identity changed")
    sole_watcher(pid)
    if kernel_birth(pid)!=proof["birth_ticks"]:raise ValueError("Auto watcher changed during census")
    return {**proof,"invocation":invocation}


def verify_explicit_stop(record):
    if verify_live_auto_watcher()!=record["watcher"]:
        raise ValueError("Auto watcher changed during deployment")
    service=auto_state().get("processes",{}).get("arbiter")
    if not isinstance(service,dict) or service.get("port")!=8400 or service.get("explicitly_stopped") is not True:
        raise ValueError("Auto has not durably explicitly stopped primary Arbiter")
    oldpid=service.get("pid")
    if oldpid is not None:
        if oldpid!=record["prior_pid"] or (Path("/proc")/str(oldpid)).exists():
            raise ValueError("Auto still has an ambiguous primary process identity")
    if listener_pid() is not None:
        raise ValueError("primary listener remains present")


def artifact_hash(path, *, absent_allowed=False):
    # A first installation may positively observe absence of the one new
    # fixed worker. A broken symlink or any other invalid node is not absent.
    try:
        owner_regular(path)
    except FileNotFoundError:
        if absent_allowed:return None
        raise
    return digest(path)


def worker_hashes(names=WORKER_NAMES,staged=False):
    return {name:artifact_hash(ROOT/(name+(".new" if staged else "")),
                              absent_allowed=(not staged and name==OPTIONAL_PRIOR_WORKER))
            for name in names}


def config_snapshot(directory):
    hashes={}
    for name in CONFIG_NAMES:
        source=ROOT/"local"/name
        st=trusted_owner_file(source,allow_private_group=True)
        if st.st_size>16*1024*1024:raise ValueError("config exceeds bounded rollback snapshot")
        target=directory/name
        fd=os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with source.open("rb") as original,os.fdopen(fd,"wb") as copy:
            data=original.read(16*1024*1024+1)
            if len(data)>16*1024*1024:raise ValueError("config exceeds bounded rollback snapshot")
            copy.write(data);copy.flush();os.fsync(copy.fileno())
        hashes[name]=digest(target)
        if digest(source)!=hashes[name]:raise ValueError("config changed during pre-stop snapshot")
    return hashes


def configs_unchanged(record):
    for name,expected in record["prior_configs"].items():
        path=ROOT/"local"/name
        trusted_owner_file(path,allow_private_group=True)
        if digest(path)!=expected:raise ValueError("prior runtime config changed; refusing incompatible restart")


def backup_dir(token):
    exact_hex(token, 32)
    return LOCAL / (".deploy-approved-prior-" + token)



def prior_approval(prior):
    exact_hex(prior,64)
    path=APPROVED_HISTORY/(prior+".json")
    st=path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_uid!=0 or st.st_mode&0o022:
        raise ValueError("prior approval is not a trusted root-owned immutable record")
    if st.st_size>8192:raise ValueError("invalid prior history record size")
    data=path.read_bytes()
    record=json.loads(data,object_pairs_hook=no_duplicate_json)
    if set(record)!={"status","sha256","source_revision","approval"} or record["status"]!="approved" or record["sha256"]!=prior or record["approval"]!="explicit greenline post-stop candidate":
        raise ValueError("prior immutable approval not established")
    exact_hex(record["source_revision"],40)
    return hashlib.sha256(data).hexdigest()

def prepare(prior, candidate, *worker_candidates):
    exact_hex(prior, 64)
    exact_hex(candidate, 64)
    if len(worker_candidates)!=len(WORKER_NAMES):raise ValueError("incomplete worker artifact set")
    candidate_workers=dict(zip(WORKER_NAMES,(exact_hex(v,64) for v in worker_candidates)))
    watcher=verify_live_auto_watcher()
    approval=prior_approval(prior)
    prior_workers=worker_hashes()
    if worker_hashes(staged=True)!=candidate_workers:raise ValueError("staged candidate workers changed before stop")
    owner_directory(LOCAL)
    stage = LIVE.with_name("arbiter-go.new")
    owner_regular(stage)
    if digest(stage) != candidate:
        raise ValueError("staged candidate hash mismatch before stop")
    previous_pid,previous_birth=prove_running(prior)
    token = secrets.token_hex(16)
    directory = backup_dir(token)
    directory.mkdir(mode=0o700)
    backup = directory / "arbiter-go"
    receipt=directory/"receipt.json"
    try:
        os.link(LIVE, backup, follow_symlinks=False)
        for name,sha in prior_workers.items():
            if sha is None:continue
            target=directory/name
            os.link(ROOT/name,target,follow_symlinks=False)
            owner_regular(target)
            if digest(target)!=sha:raise ValueError("retained worker hash mismatch")
        prior_configs=config_snapshot(directory)
        owner_regular(backup)
        if digest(backup) != prior:
            raise ValueError("retained prior binary hash mismatch")
        if prove_running(prior)!=(previous_pid,previous_birth):
            raise ValueError("drained prior listener changed during retention")
        fd=os.open(receipt,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,"w") as stream:
            json.dump({"token":token,"prior_sha256":prior,"candidate_sha256":candidate,"prior_pid":previous_pid,"prior_birth":previous_birth,"watcher":watcher,"prior_workers":prior_workers,"candidate_workers":candidate_workers,"prior_configs":prior_configs,"prior_approval":approval},stream,sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        sync_dir(directory)
        sync_dir(LOCAL)
    except BaseException:
        receipt.unlink(missing_ok=True)
        backup.unlink(missing_ok=True)
        for name in (*WORKER_NAMES,*CONFIG_NAMES):
            (directory/name).unlink(missing_ok=True)
        directory.rmdir()
        raise
    return token


def verified_backup(token, prior, candidate=None):
    exact_hex(prior, 64)
    directory = backup_dir(token)
    owner_directory(directory, private=True)
    receipt=directory/"receipt.json"
    info=owner_regular(receipt)
    if stat.S_IMODE(info.st_mode)!=0o600 or info.st_size>8192:
        raise ValueError("invalid private rollback receipt")
    record=json.loads(receipt.read_text(),object_pairs_hook=no_duplicate_json)
    if not isinstance(record,dict) or set(record)!={"token","prior_sha256","candidate_sha256","prior_pid","prior_birth","watcher","prior_workers","candidate_workers","prior_configs","prior_approval"} or record["token"]!=token or record["prior_sha256"]!=prior:
        raise ValueError("rollback receipt identity mismatch")
    if type(record["prior_pid"]) is not int or record["prior_pid"]<=1 or not isinstance(record["prior_birth"],str) or not record["prior_birth"].isdigit():
        raise ValueError("invalid retained listener birth")
    exact_hex(record["prior_approval"],64)
    recorded_candidate=exact_hex(record["candidate_sha256"],64)
    if candidate is not None and candidate!=recorded_candidate:
        raise ValueError("rollback candidate does not match retained receipt")
    backup = directory / "arbiter-go"
    owner_regular(backup)
    if digest(backup) != prior:
        raise ValueError("retained approved prior binary hash changed")
    for key,names in (("prior_workers",WORKER_NAMES),("candidate_workers",WORKER_NAMES),("prior_configs",CONFIG_NAMES)):
        values=record[key]
        if not isinstance(values,dict) or set(values)!=set(names):raise ValueError("incomplete retained artifact map")
        for name,value in values.items():
            if key=="prior_workers" and name==OPTIONAL_PRIOR_WORKER and value is None:continue
            exact_hex(value,64)
    for name,sha in {**record["prior_workers"],**record["prior_configs"]}.items():
        file=directory/name
        if sha is None:
            if artifact_hash(file,absent_allowed=True) is not None:raise ValueError("unexpected retained absent worker")
            continue
        owner_regular(file)
        if digest(file)!=sha:raise ValueError("retained runtime artifact hash mismatch")
    return directory, backup,record


def verify_before_stop(token,prior,candidate):
    directory,_,record=verified_backup(token,prior,candidate)
    if verify_live_auto_watcher()!=record["watcher"]:raise ValueError("live Auto watcher changed before stop")
    configs_unchanged(record)
    if worker_hashes()!=record["prior_workers"] or worker_hashes(staged=True)!=record["candidate_workers"]:raise ValueError("worker identities changed before stop")
    if prove_running(prior)!=(record["prior_pid"],record["prior_birth"]):
        raise ValueError("prior listener changed after drain preflight")


def install(token, prior, candidate):
    exact_hex(candidate,64)
    _,_,record=verified_backup(token,prior,candidate)
    verify_explicit_stop(record)
    configs_unchanged(record)
    if listener_pid() is not None:
        raise ValueError("refusing candidate install: replacement listener")
    owner_regular(LIVE)
    stage=LIVE.with_name("arbiter-go.new")
    owner_regular(stage)
    if digest(LIVE)!=prior or digest(stage)!=candidate:
        raise ValueError("candidate/staged or prior identity changed")
    fd=os.open(stage,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        os.fchmod(fd,0o755)
    finally:
        os.close(fd)
    if listener_pid() is not None or digest(LIVE)!=prior or digest(stage)!=candidate:
        raise ValueError("candidate install boundary changed")
    os.replace(stage,LIVE)
    sync_dir(ROOT)
    if digest(LIVE)!=candidate:
        raise ValueError("installed candidate identity changed")


def install_workers(token,prior,candidate):
    _,_,record=verified_backup(token,prior,candidate)
    verify_explicit_stop(record)
    configs_unchanged(record)
    if digest(LIVE)!=candidate or worker_hashes()!=record["prior_workers"] or worker_hashes(staged=True)!=record["candidate_workers"]:
        raise ValueError("complete worker activation preimages changed")
    for name in WORKER_NAMES:
        verify_explicit_stop(record)
        stage=ROOT/(name+".new")
        live=ROOT/name
        if artifact_hash(stage)!=record["candidate_workers"][name] or artifact_hash(live,absent_allowed=(name==OPTIONAL_PRIOR_WORKER))!=record["prior_workers"][name]:
            raise ValueError("worker identity changed during activation")
        fd=os.open(stage,os.O_RDONLY|os.O_NOFOLLOW)
        try:os.fchmod(fd,0o755)
        finally:os.close(fd)
        os.replace(stage,live)
        sync_dir(ROOT)
    if digest(LIVE)!=candidate or worker_hashes()!=record["candidate_workers"]:
        raise ValueError("complete candidate binary set not installed")


def verify_deployed(candidate,*worker_candidates):
    verify_live_auto_watcher()
    exact_hex(candidate,64)
    if len(worker_candidates)!=len(WORKER_NAMES):raise ValueError("incomplete deployed worker set")
    expected=dict(zip(WORKER_NAMES,(exact_hex(v,64) for v in worker_candidates)))
    if digest(LIVE)!=candidate or worker_hashes()!=expected:
        raise ValueError("installed binary set differs from candidate")
    prove_running(candidate)


def restore(token, prior, candidate):
    exact_hex(candidate, 64)
    directory,backup,record=verified_backup(token,prior,candidate)
    verify_explicit_stop(record)
    configs_unchanged(record)
    if prior_approval(prior)!=record["prior_approval"]:raise ValueError("prior retained approval changed")
    expected_old={"arbiter-go":prior,**record["prior_workers"]}
    expected_new={"arbiter-go":candidate,**record["candidate_workers"]}
    # Preflight every live path before ANY swap. Unknown third-party bytes
    # or changed prior configuration prohibit all automatic restoration.
    for name in expected_old:
        path=ROOT/name
        if artifact_hash(path,absent_allowed=(name==OPTIONAL_PRIOR_WORKER)) not in (expected_old[name],expected_new[name]):
            raise ValueError("refusing restore: unexpected installed binary identity")
    for name,sha in expected_old.items():
        verify_explicit_stop(record)
        live=ROOT/name
        current=artifact_hash(live,absent_allowed=(name==OPTIONAL_PRIOR_WORKER))
        if current==sha:continue
        if current!=expected_new[name]:raise ValueError("binary changed during restore")
        if sha is None:
            # Only the exact staged NInfer artifact may be uninstalled on
            # rollback to proven prior absence, and only while explicitly
            # stopped under the existing cooperative deploy transaction.
            if name!=OPTIONAL_PRIOR_WORKER:raise ValueError("unexpected absent prior")
            verify_explicit_stop(record)
            if artifact_hash(live)!=expected_new[name]:raise ValueError("new worker changed before rollback")
            live.unlink()
            sync_dir(ROOT)
            if artifact_hash(live,absent_allowed=True) is not None:raise ValueError("new worker rollback not absent")
            continue
        stage=directory/("restore-"+name)
        os.link(directory/name,stage,follow_symlinks=False)
        try:
            verify_explicit_stop(record)
            if digest(live)!=expected_new[name] or digest(stage)!=sha:
                raise ValueError("binary or listener changed during restore")
            os.replace(stage,live)
            sync_dir(ROOT)
        finally:
            stage.unlink(missing_ok=True)
    verify_explicit_stop(record)
    configs_unchanged(record)
    if digest(LIVE)!=prior or worker_hashes()!=record["prior_workers"]:
        raise ValueError("restored approved prior binary set not verified")


def discard(token, prior):
    directory, backup,record = verified_backup(token, prior)
    # Only this exact recorded file; never recursively delete.
    (directory/"receipt.json").unlink()
    backup.unlink()
    for name in (*WORKER_NAMES,*CONFIG_NAMES):
        if name==OPTIONAL_PRIOR_WORKER and record["prior_workers"][name] is None:continue
        (directory/name).unlink()
    directory.rmdir()
    sync_dir(LOCAL)



def deploy_lock(token,action):
    # Durable cooperative lock across all deploying hosts. A killed wrapper
    # intentionally leaves a receipt; do not steal or automatically expire.
    exact_hex(token,32)
    owner_directory(ROOT)
    directory=ROOT/".deploy-exclusive"
    marker=directory/"token"
    if action=="acquire-deploy":
        directory.mkdir(mode=0o700)
        try:
            fd=os.open(marker,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            with os.fdopen(fd,"w") as stream:
                stream.write(token+"\n");stream.flush();os.fsync(stream.fileno())
            sync_dir(directory);sync_dir(ROOT)
        except BaseException:
            # Retain ambiguous ownership rather than accidentally unlock.
            raise
        return
    owner_directory(directory,private=True)
    st=owner_regular(marker)
    if stat.S_IMODE(st.st_mode)!=0o600 or st.st_size!=33 or marker.read_text()!=token+"\n":
        raise ValueError("deployment exclusive receipt mismatch")
    if action=="release-deploy":
        marker.unlink();directory.rmdir();sync_dir(ROOT)

def main(argv):
    action,*args=argv
    if action in {"acquire-deploy","verify-deploy","release-deploy"} and len(args)==1:
        deploy_lock(args[0],action)
        return
    locked=False
    if len(args)>=2 and args[-2]=="--lock":
        deploy_lock(args[-1],"verify-deploy")
        args=args[:-2]
        locked=True
    if not locked and action in {"prepare","restore","install","install-workers","discard","start-ready","verify-stopped","verify-before-stop","verify-prior-running"}:
        raise ValueError("exclusive deployment receipt required")
    if action == "prepare" and len(args) == 2+len(WORKER_NAMES):
        print(prepare(*args))
    elif action == "restore" and len(args) == 3:
        restore(*args)
    elif action == "install" and len(args) == 3:
        install(*args)
    elif action == "install-workers" and len(args) == 3:
        install_workers(*args)
    elif action == "verify-deployed" and len(args)==1+len(WORKER_NAMES):
        verify_deployed(*args)
    elif action == "verify-stopped" and len(args)==3:
        _,_,record=verified_backup(*args)
        verify_explicit_stop(record)
    elif action == "verify-before-stop" and len(args) == 3:
        verify_before_stop(*args)
    elif action == "verify-running" and len(args) == 1:
        prove_running(exact_hex(args[0], 64))
    elif action in {"start-ready","verify-prior-running"} and len(args)==3:
        token,prior,candidate=args
        _,_,record=verified_backup(token,prior,candidate)
        configs_unchanged(record)
        if prior_approval(prior)!=record["prior_approval"]:raise ValueError("prior retained approval changed")
        if digest(LIVE)!=prior or worker_hashes()!=record["prior_workers"]:
            raise ValueError("prior binary set changed before Auto start")
        if action=="start-ready" and listener_pid() is None:
            verify_explicit_stop(record)
            print("stopped")
        else:
            prove_running(prior)
            if action=="start-ready":print("prior-running")
    elif action == "discard" and len(args) == 2:
        discard(*args)
    else:
        raise ValueError("invalid rollback command")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"approved-prior rollback refused: {exc}", file=sys.stderr)
        raise SystemExit(1)
