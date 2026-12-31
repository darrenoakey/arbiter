import hashlib
import os
from types import SimpleNamespace
import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def remote(tmp_path, monkeypatch):
    helper = load("spark_deploy_rollback")
    monkeypatch.setattr(helper, "ROOT", tmp_path)
    monkeypatch.setattr(helper, "LOCAL", tmp_path)
    live = tmp_path / "arbiter-go"
    monkeypatch.setattr(helper, "LIVE", live)
    live.write_bytes(b"old-approved")
    live.chmod(0o755)
    stage=live.with_name("arbiter-go.new")
    stage.write_bytes(b"new-candidate")
    stage.chmod(0o755)
    old = hashlib.sha256(b"old-approved").hexdigest()
    candidate = hashlib.sha256(b"new-candidate").hexdigest()
    monkeypatch.setattr(helper, "prove_running", lambda sha: (42,"12345") if sha == old else None)
    monkeypatch.setattr(helper, "listener_pid", lambda: None)
    (tmp_path/'local').mkdir()
    for name in helper.CONFIG_NAMES:
        (tmp_path/'local'/name).write_bytes(b'config')
    for name in helper.WORKER_NAMES:
        for suffix,content in (('',b'prior-worker'),('.new',b'candidate-worker')):
            path=tmp_path/(name+suffix);path.write_bytes(content);path.chmod(0o755)
    monkeypatch.setattr(helper,'verify_live_auto_watcher',lambda: {'version':'synthetic'})
    monkeypatch.setattr(helper,'prior_approval',lambda prior: "a"*64)
    def stopped(record):
        if helper.listener_pid() is not None:raise ValueError('another listener')
    monkeypatch.setattr(helper,'verify_explicit_stop',stopped)
    return helper, live, old, candidate


def replace_file(live, data):
    staged = live.with_name("staged")
    staged.write_bytes(data)
    staged.chmod(0o755)
    staged.replace(live)


def test_retains_same_inode_and_restores_exact_prior(remote):
    helper, live, old, candidate = remote
    inode = live.stat().st_ino
    token = helper.prepare(old,candidate,*helper.worker_hashes(staged=True).values())
    backup = helper.backup_dir(token) / "arbiter-go"
    assert backup.stat().st_ino == inode
    helper.install(token,old,candidate)
    helper.restore(token, old, candidate)
    assert live.read_bytes() == b"old-approved"
    assert live.stat().st_ino == inode
    helper.discard(token, old)
    assert not helper.backup_dir(token).exists()
    assert live.read_bytes() == b"old-approved"


def test_refuses_unknown_candidate_or_replacement_listener(remote, monkeypatch):
    helper, live, old, candidate = remote
    token = helper.prepare(old,candidate,*helper.worker_hashes(staged=True).values())
    replace_file(live, b"unexpected")
    with pytest.raises(ValueError, match="unexpected installed"):
        helper.restore(token, old, candidate)
    assert live.read_bytes() == b"unexpected"
    replace_file(live, b"new-candidate")
    monkeypatch.setattr(helper, "listener_pid", lambda: 123)
    with pytest.raises(ValueError, match="another listener"):
        helper.restore(token, old, candidate)
    assert live.read_bytes() == b"new-candidate"


def test_refuses_changed_backup(remote):
    helper, live, old, candidate = remote
    token = helper.prepare(old,candidate,*helper.worker_hashes(staged=True).values())
    replace_file(live, b"new-candidate")
    (helper.backup_dir(token) / "arbiter-go").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash changed"):
        helper.restore(token, old, candidate)
    assert live.read_bytes() == b"new-candidate"


def test_preflight_uses_actual_guard_and_existing_approval_before_stop(monkeypatch):
    wrapper = load("verified_post_stop")
    old, candidate, token = "a" * 64, "b" * 64, "c" * 32
    calls = []
    monkeypatch.setattr(wrapper, "output", lambda command, **kw: calls.append(tuple(command)) or "")
    monkeypatch.setattr(wrapper, "local_candidate", lambda: (candidate, "d" * 40))
    monkeypatch.setattr(wrapper, "local_workers", lambda revision: ["e"*64]*4)
    monkeypatch.setattr(wrapper, "remote_digest", lambda: old)
    monkeypatch.setattr(wrapper, "prove_installed", lambda sha: calls.append(("prove", sha)))
    monkeypatch.setattr(wrapper, "remote_rollback", lambda action,*args: calls.append((action,*args)) or token)
    assert wrapper.prepare_rollback() == f"{token}:{old}:{candidate}"
    assert calls == [wrapper.STORAGE_PREFLIGHT, wrapper.STARTUP_VERIFY,
                     ("prepare",old,candidate,*["e"*64]*4),("prove",old),wrapper.STARTUP_VERIFY]
    assert wrapper.STORAGE_PREFLIGHT[-2:] == ("/home/darren/bin/spark-storage-check.py","full")
    assert wrapper.STARTUP_VERIFY[-1] == "--check-ready"


def test_failed_storage_guard_never_retains_or_mutates(monkeypatch):
    wrapper = load("verified_post_stop")
    def denied(command, **kw):
        assert tuple(command) == wrapper.STORAGE_PREFLIGHT
        raise subprocess.CalledProcessError(1, command, output="root storage too full")
    monkeypatch.setattr(wrapper, "output", denied)
    monkeypatch.setattr(wrapper, "remote_rollback", lambda *args: pytest.fail("rollback preparation after failed guard"))
    with pytest.raises(subprocess.CalledProcessError):
        wrapper.prepare_rollback()


def test_restore_requires_approval_and_exact_prior_health(monkeypatch):
    wrapper = load("verified_post_stop")
    old,candidate,token = "a"*64,"b"*64,"c"*32
    calls=[]
    def run(command,**kw):
        calls.append(tuple(command))
        return '{"status":"ok"}' if tuple(command)==wrapper.HEALTH else ""
    def remote_call(action,*args):
        calls.append((action,*args))
        return "stopped" if action=="start-ready" else ""
    monkeypatch.setattr(wrapper,"output",run)
    monkeypatch.setattr(wrapper,"remote_rollback",remote_call)
    monkeypatch.setattr(wrapper,"prove_installed",lambda sha:calls.append(("prove",sha)))
    wrapper.restore_rollback(f"{token}:{old}:{candidate}")
    assert calls==[("restore",token,old,candidate),("prove",old),wrapper.STARTUP_VERIFY,
                  ("start-ready",token,old,candidate),wrapper.AUTO_START,("verify-prior-running",token,old,candidate),wrapper.HEALTH,("verify-prior-running",token,old,candidate),("discard",token,old)]


def test_deploy_approval_fails_before_other_runtime_mutation():
    source=(ROOT/"deploy-to-spark.sh").read_text()
    before=source.index("scripts/deploy_post_stop.py --prepare-rollback")
    stop=source.index('"/home/darren/local/auto/run stop arbiter"')
    moved=source.index("mv -f $REMOTE/arbiter-go.new $REMOTE/arbiter-go")
    hook=source.index("scripts/deploy_post_stop.py --execute")
    assert before<stop<moved<hook<source.index('stage "Syncing Python adapters..."')
    assert hook<source.index('stage "Installing model configs..."')
    assert hook<source.index("scripts/verified_post_stop.py --install-workers")
    assert "trap rollback_approved_prior EXIT" in source

def test_refuses_changed_stage_before_install(remote):
    helper,live,old,candidate=remote
    token=helper.prepare(old,candidate,*helper.worker_hashes(staged=True).values())
    live.with_name("arbiter-go.new").write_bytes(b"wrong")
    with pytest.raises(ValueError,match="identity changed"):
        helper.install(token,old,candidate)
    assert live.read_bytes()==b"old-approved"

def test_kernel_socket_census_cannot_hide_other_uid(monkeypatch):
    helper=load("spark_deploy_rollback")
    calls=[]
    def fake(args,**kwargs):
        calls.append(args)
        if args[0].endswith("lsof"):
            return subprocess.CompletedProcess(args,1,"","")
        return subprocess.CompletedProcess(args,0,"LISTEN 0 128 0.0.0.0:8400","")
    monkeypatch.setattr(helper.subprocess,"run",fake)
    with pytest.raises(ValueError,match="kernel socket"):
        helper.listener_pid()
    assert len(calls)==2
    monkeypatch.setattr(helper.subprocess,"run",lambda args,**kw:subprocess.CompletedProcess(args,1 if args[0].endswith("lsof") else 0,"",""))
    assert helper.listener_pid() is None

def test_prior_listener_birth_change_aborts_before_stop(remote,monkeypatch):
    helper,live,old,candidate=remote
    token=helper.prepare(old,candidate,*helper.worker_hashes(staged=True).values())
    helper.verify_before_stop(token,old,candidate)
    monkeypatch.setattr(helper,"prove_running",lambda sha:(42,"12346"))
    with pytest.raises(ValueError,match="listener changed"):
        helper.verify_before_stop(token,old,candidate)
    assert live.read_bytes()==b"old-approved"

def test_owner_private_primary_group_775_only(tmp_path,monkeypatch):
    helper=load("spark_deploy_rollback")
    uid=os.geteuid()
    gid=tmp_path.stat().st_gid
    user=SimpleNamespace(pw_uid=uid,pw_gid=gid,pw_name="owner")
    monkeypatch.setattr(helper.pwd,"getpwuid",lambda value:user)
    monkeypatch.setattr(helper.pwd,"getpwall",lambda:[user])
    monkeypatch.setattr(helper.grp,"getgrgid",lambda value:SimpleNamespace(gr_mem=[]))
    monkeypatch.setattr(helper.os,"getegid",lambda:gid)
    tmp_path.chmod(0o775)
    assert helper.owner_directory(tmp_path)
    with pytest.raises(ValueError,match="not private"):
        helper.owner_directory(tmp_path,private=True)
    monkeypatch.setattr(helper.grp,"getgrgid",lambda value:SimpleNamespace(gr_mem=["another"]))
    with pytest.raises(ValueError,match="another group"):
        helper.owner_directory(tmp_path)

def test_preparation_run_only_exact_verified_hook():
    generic=load("deploy_post_stop")
    verified=ROOT/"scripts/verified_post_stop.py"
    assert generic.verified_rollback_command(["/usr/bin/python3",str(verified),"--execute"])==["/usr/bin/python3",str(verified),"--prepare-rollback"]
    assert generic.verified_rollback_command(["/usr/bin/python3","/tmp/generic.py","--execute"]) is None
    with pytest.raises(ValueError,match="source differs"):
        generic.verified_rollback_command(["/usr/bin/python3","/tmp/verified_post_stop.py","--execute"])


def test_complete_set_restores_after_partial_worker_swap(remote):
    helper,live,old,candidate=remote
    token=helper.prepare(old,candidate,*helper.worker_hashes(staged=True).values())
    helper.install(token,old,candidate)
    name=helper.WORKER_NAMES[0]
    (helper.ROOT/(name+'.new')).replace(helper.ROOT/name)
    helper.restore(token,old,candidate)
    assert all((helper.ROOT/n).read_bytes()==b'prior-worker' for n in helper.WORKER_NAMES)
    assert live.read_bytes()==b'old-approved'


def test_config_change_prevents_restore_before_any_swap(remote):
    helper,live,old,candidate=remote
    token=helper.prepare(old,candidate,*helper.worker_hashes(staged=True).values())
    helper.install(token,old,candidate)
    (helper.ROOT/'local'/'config.json').write_bytes(b'changed')
    with pytest.raises(ValueError,match='prior runtime config changed'):
        helper.restore(token,old,candidate)
    assert live.read_bytes()==b'new-candidate'


def test_complete_candidate_worker_set_verified_and_rollback_remains_possible(remote):
    helper,live,old,candidate=remote
    token=helper.prepare(old,candidate,*helper.worker_hashes(staged=True).values())
    helper.install(token,old,candidate)
    helper.install_workers(token,old,candidate)
    assert all((helper.ROOT/n).read_bytes()==b'candidate-worker' for n in helper.WORKER_NAMES)
    helper.restore(token,old,candidate)
    assert all((helper.ROOT/n).read_bytes()==b'prior-worker' for n in helper.WORKER_NAMES)


def test_missing_prior_approval_refuses_restore_before_swaps(remote,monkeypatch):
    helper,live,old,candidate=remote
    token=helper.prepare(old,candidate,*helper.worker_hashes(staged=True).values())
    helper.install(token,old,candidate)
    monkeypatch.setattr(helper,'prior_approval',lambda sha:'b'*64)
    with pytest.raises(ValueError,match='prior retained approval changed'):
        helper.restore(token,old,candidate)
    assert live.read_bytes()==b'new-candidate'


def test_ltx_rollback_never_rewrites_after_start_attempt():
    source=(ROOT/'deploy-to-spark.sh').read_text()
    f=source[source.index('rollback_ltx25_activation()'):source.index('trap rollback_ltx25_activation EXIT')]
    assert f.index('START_ATTEMPTED')<f.index('rollback --config')
    assert f.index('--verify-stopped')<f.index('rollback --config')
    assert source.index('START_ATTEMPTED=1')<source.index('if ! start_out=')


def test_required_hook_rejects_changed_or_missing_before_execution(tmp_path,monkeypatch):
    generic=load('deploy_post_stop')
    monkeypatch.setattr(generic,'command_from_config',lambda config:None)
    monkeypatch.setattr(generic,'run_command',lambda *args:pytest.fail('unverified hook called'))
    assert generic.main(['--execute','--require-verified','--receipt','anything'])==1
    monkeypatch.setattr(generic,'command_from_config',lambda config:['/usr/bin/true','/tmp/different.py','--execute'])
    assert generic.main(['--execute','--require-verified','--receipt','anything'])==1


def test_exclusive_deploy_receipt_never_stolen(tmp_path,monkeypatch):
    helper=load('spark_deploy_rollback')
    monkeypatch.setattr(helper,'ROOT',tmp_path)
    one='a'*32;two='b'*32
    helper.deploy_lock(one,'acquire-deploy')
    with pytest.raises(FileExistsError):helper.deploy_lock(two,'acquire-deploy')
    with pytest.raises(ValueError,match='exclusive receipt mismatch'):helper.deploy_lock(two,'release-deploy')
    helper.deploy_lock(one,'verify-deploy')
    helper.deploy_lock(one,'release-deploy')
    assert not (tmp_path/'.deploy-exclusive').exists()


@pytest.mark.parametrize("rc,expected,release",[(0,0,True),(1,1,False),(75,75,False),(-9,137,False)])
def test_deploy_exclusive_releases_only_verified_success(monkeypatch,rc,expected,release):
    wrapper=load('verified_post_stop')
    monkeypatch.delenv('ARBITER_DEPLOY_EXCLUSIVE',raising=False)
    calls=[]
    monkeypatch.setattr(wrapper.secrets,'token_hex',lambda _: 'a'*32)
    monkeypatch.setattr(wrapper,'remote_rollback',lambda action,*args:calls.append((action,args)))
    monkeypatch.setattr(wrapper.subprocess,'run',lambda *args,**kw:SimpleNamespace(returncode=rc))
    assert wrapper.exclusive_deploy()==expected
    assert calls==[('acquire-deploy',('a'*32,))]+([('release-deploy',('a'*32,))] if release else [])


def test_deploy_exclusive_uncertain_spawn_failure_retains_receipt(monkeypatch):
    wrapper=load('verified_post_stop')
    monkeypatch.delenv('ARBITER_DEPLOY_EXCLUSIVE',raising=False)
    calls=[]
    monkeypatch.setattr(wrapper,'remote_rollback',lambda action,*args:calls.append(action))
    def failed(*args,**kwargs):raise subprocess.TimeoutExpired('synthetic',1)
    monkeypatch.setattr(wrapper.subprocess,'run',failed)
    with pytest.raises(subprocess.TimeoutExpired):wrapper.exclusive_deploy()
    assert calls==['acquire-deploy']

def test_first_ninfer_install_and_exact_absent_rollback(remote):
    helper,live,old,candidate=remote
    n=helper.ROOT/helper.OPTIONAL_PRIOR_WORKER
    n.unlink()
    token=helper.prepare(old,candidate,*helper.worker_hashes(staged=True).values())
    _,_,record=helper.verified_backup(token,old,candidate)
    assert record["prior_workers"][helper.OPTIONAL_PRIOR_WORKER] is None
    helper.install(token,old,candidate)
    helper.install_workers(token,old,candidate)
    assert n.read_bytes()==b"candidate-worker"
    helper.restore(token,old,candidate)
    assert not n.exists()
    assert live.read_bytes()==b"old-approved"
    helper.discard(token,old)

def test_first_ninfer_unknown_file_refuses_all_rollback(remote):
    helper,live,old,candidate=remote
    n=helper.ROOT/helper.OPTIONAL_PRIOR_WORKER
    n.unlink()
    token=helper.prepare(old,candidate,*helper.worker_hashes(staged=True).values())
    helper.install(token,old,candidate)
    n.write_bytes(b"unrelated")
    with pytest.raises(ValueError,match="unexpected installed"):
        helper.restore(token,old,candidate)
    assert live.read_bytes()==b"new-candidate"
    assert n.read_bytes()==b"unrelated"

def test_first_ninfer_broken_symlink_is_not_absent(remote):
    helper,live,old,candidate=remote
    n=helper.ROOT/helper.OPTIONAL_PRIOR_WORKER
    n.unlink();n.symlink_to(helper.ROOT/"missing")
    with pytest.raises(ValueError,match="trusted owner regular"):
        helper.prepare(old,candidate,*helper.worker_hashes(staged=True).values())
