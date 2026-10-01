"""Pinned-host, non-destructive exact-three installer. Explicit start required.

Never invokes the legacy deployer, changes SSH, transmits Binance keys, deletes
releases or starts real execution. All state lives outside immutable releases.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import pwd
import shutil
import subprocess
import tempfile
import time

try:
    import fcntl
except ImportError:  # pragma: no cover - exercised by Windows fallback
    fcntl=None

try:
    import msvcrt
except ImportError:  # pragma: no cover - exercised on Linux
    msvcrt=None

BASE=Path('/opt/tradebot')
STATE=Path('/var/lib/tradebot/reference-shadow')
ENV=Path('/etc/tradebot/reference-runtime.env')
ACTIVATION=Path('/etc/tradebot/reference-activation.json')
LOCK_PATH=Path('/run/lock/tradebot-reference-install.lock')
SERVICES=['tradebot-reference-'+x+'.service' for x in ('collector','worker','dashboard','notifier')]
FAILURE_SERVICE='tradebot-reference-notifier-failure.service'
INSTALL_UNITS=SERVICES+[FAILURE_SERVICE]
LEGACY=['tradebot-shadow@1h.service','tradebot-shadow@5m.service','tradebot-liquidation-collector.service',
        'tradebot-context-oi.timer','tradebot-shadow-healthcheck.timer']


def installation_files():
    """Resolve mutable install targets at call time (also testable in a sandbox)."""
    return [ENV,ACTIVATION,STATE/'installation.json',
            *(Path('/etc/systemd/system')/unit for unit in INSTALL_UNITS),
            Path('/etc/systemd/journald@tradebot-reference.conf.d/limits.conf')]


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(command,**kwargs):
    return subprocess.run(command,check=True,text=True,capture_output=True,timeout=180,**kwargs)


@contextmanager
def host_lock():
    """Serialize install/start transactions across processes on this host."""
    path=Path(LOCK_PATH)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(str(path),os.O_RDWR|os.O_CREAT,0o600)
    backend=None
    try:
        # msvcrt.locking locks a byte range and requires the byte to exist.
        # Keeping the byte in a permanent host-wide file makes this fallback
        # usable on Windows without adding a dependency to the installer.
        if os.name=='nt':
            if msvcrt is None:
                raise RuntimeError('Windows cross-process lock support unavailable')
            if os.fstat(fd).st_size==0:
                os.write(fd,b'\0')
            while True:
                os.lseek(fd,0,os.SEEK_SET)
                try:
                    msvcrt.locking(fd,msvcrt.LK_NBLCK,1)
                except OSError:
                    time.sleep(0.1)
                else:
                    backend='msvcrt'
                    break
        elif fcntl is not None:
            fcntl.flock(fd,fcntl.LOCK_EX)
            backend='fcntl'
        else:
            raise RuntimeError('POSIX cross-process lock support unavailable')
        yield
    finally:
        try:
            if backend=='fcntl':
                fcntl.flock(fd,fcntl.LOCK_UN)
            elif backend=='msvcrt':
                os.lseek(fd,0,os.SEEK_SET)
                msvcrt.locking(fd,msvcrt.LK_UNLCK,1)
        finally:
            os.close(fd)


def atomic(path,text,*,mode=0o640,group=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,temporary=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)
    try:
        os.fchmod(fd,mode)
        if group is not None: os.fchown(fd,0,group)
        with os.fdopen(fd,'w') as stream:
            stream.write(text);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
        parent=os.open(path.parent,os.O_RDONLY)
        try: os.fsync(parent)
        finally: os.close(parent)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def snapshot_files(paths):
    """Capture exact config files before a release can mutate them."""
    captured={}
    for raw in paths:
        path=Path(raw)
        if path.is_symlink():
            raise RuntimeError('unexpected configuration symlink: '+str(path))
        if not path.exists():
            captured[path]=None
            continue
        if not path.is_file():
            raise RuntimeError('configuration path is not a file: '+str(path))
        stat=path.stat()
        captured[path]=(path.read_bytes(),stat.st_mode & 0o7777,stat.st_uid,stat.st_gid)
    return captured


def restore_files(captured):
    """Restore a failed install without touching unrelated filesystem state."""
    failures=[]
    for path,state in captured.items():
        try:
            if state is None:
                if path.is_symlink() or path.is_file():
                    path.unlink()
                continue
            content,mode,uid,gid=state
            path.parent.mkdir(parents=True,exist_ok=True)
            fd,temporary=tempfile.mkstemp(prefix=path.name+'.rollback.',dir=path.parent)
            try:
                if os.name != 'nt':
                    os.fchmod(fd,mode)
                # The installer runs as root on the target Linux host.  Keep
                # the helper importable/testable on Windows where fchown is
                # unavailable and ownership is already the caller's.
                if os.name != 'nt':
                    os.fchown(fd,uid,gid)
                with os.fdopen(fd,'wb') as stream:
                    stream.write(content);stream.flush();os.fsync(stream.fileno())
                os.replace(temporary,path)
                if os.name != 'nt':
                    parent=os.open(path.parent,os.O_RDONLY)
                    try: os.fsync(parent)
                    finally: os.close(parent)
            finally:
                if os.path.exists(temporary): os.unlink(temporary)
        except (OSError,ValueError) as exc:
            failures.append(str(path)+':'+type(exc).__name__)
    if failures:
        raise RuntimeError('configuration rollback failed: '+','.join(failures))


def verify(root,expected_hash):
    supplied=Path(root).absolute()
    root=supplied.resolve()
    if root!=supplied or root.parent!=BASE/'releases' or supplied.is_symlink(): raise ValueError('exact versioned release required')
    if digest(root/'release_manifest.json')!=expected_hash: raise ValueError('external release manifest hash mismatch')
    manifest=json.loads((root/'release_manifest.json').read_text())
    if manifest['schema_version']!='three_reference_release_v1' or manifest['live_execution_enabled'] is not False:
        raise ValueError('wrong release schema/live flag')
    if root.name!=manifest['release_id']: raise ValueError('release identity mismatch')
    declared=set()
    for record in manifest['files']:
        name=record['path']
        if not isinstance(name,str) or not name or '\\' in name or ':' in name or any(part in {'','..','.'} for part in name.split('/')):
            raise ValueError('noncanonical release path')
        if name in declared or name=='release_manifest.json': raise ValueError('duplicate/reserved release path')
        declared.add(name)
        path=root/record['path']
        if path.resolve()!=path or not path.resolve().is_relative_to(root) or path.is_symlink() or not path.is_file() or digest(path)!=record['sha256']:
            raise ValueError('release integrity failure: '+record['path'])
    for field in ('deployment_manifest','activation_path','seed_path'):
        if manifest[field] not in declared: raise ValueError('unverified release control path: '+field)
    for path in root.rglob('*'):
        if path.is_symlink() or (path.is_file() and path.relative_to(root).as_posix() not in declared|{'release_manifest.json'}):
            raise ValueError('undeclared release content')
    return manifest


def assert_stopped(units):
    for unit in units:
        result=subprocess.run(['systemctl','is-active',unit],capture_output=True,text=True)
        if result.stdout.strip() not in {'inactive','failed','unknown'}:
            raise RuntimeError('Existing active service will not be replaced: '+unit)


def _install(root,expected_hash,created_paths=None):
    if created_paths is None:
        created_paths=set()
    manifest=verify(root,expected_hash);root=Path(root).resolve()
    if os.geteuid()!=0: raise PermissionError('root installer required')
    assert_stopped(SERVICES+LEGACY)
    identity=pwd.getpwnam('tradebot')
    source_venv=BASE/'venvs/three-reference-staging-20260908v1'
    venv=BASE/'venvs'/manifest['release_id']
    staging=BASE/'venvs'/('.'+manifest['release_id']+'.staging')
    if venv.exists() or staging.exists(): raise FileExistsError('new versioned venv required; existing venv preserved')
    # Claim staging before copytree so a partial copy is still cleaned up, but
    # never claim a path that existed before this install attempt.
    created_paths.add(staging)
    shutil.copytree(source_venv,staging,symlinks=True)
    python=staging/'bin/python'
    # Verify actual complete models and dependencies in an isolated temporary
    # state. No collector, notifier or exchange client runs in this probe.
    probe=r'''import json,tempfile,pathlib
from live_trading.reference_worker import ReferenceWorker
from live_trading.core.reference_resources import measure
root=pathlib.Path.cwd()
manifest=json.loads((root/'release_manifest.json').read_text())
with tempfile.TemporaryDirectory(prefix='tradebot-reference-probe-') as name:
    directory=pathlib.Path(name)
    activation=json.loads((root/manifest['activation_path']).read_text());activation['enabled']=True
    path=directory/'activation.json';path.write_text(json.dumps(activation))
    worker=ReferenceWorker(directory=directory/'state',activation=path,manifest=root/manifest['deployment_manifest'],
        seed=root/manifest['seed_path'],seed_hash=manifest['seed_sha256'])
    try:
        count=sum(len(adapter.models) for adapter in worker.strategy.adapters.values())
        if count!=6:raise RuntimeError('model roster incomplete')
        print(json.dumps(dict(status='CONSTRUCTOR_ONLY_NO_OBSERVATION',models=count,checkpoint=worker.cycle.features.state['checkpoint'],**measure())))
    finally:worker.owner.release_owner()
'''
    # sudo resets its environment. Pass the explicit non-secret runtime
    # contract after sudo, matching the read-only systemd service.
    result=run(['sudo','-n','-u','tradebot','env','OPENBLAS_NUM_THREADS=1',
                'OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','PYTHONDONTWRITEBYTECODE=1',
                'TRADEBOT_LOG_MODE=journal',str(python),'-B','-c',probe],cwd=root)
    lines=[line for line in result.stdout.splitlines() if line.startswith('{')]
    if not lines: raise RuntimeError('missing constructor probe evidence')
    proof=json.loads(lines[-1])
    if proof['peak_rss_mib'] is None or proof['peak_rss_mib']>420 or proof['available_memory_mib']<100:
        raise RuntimeError('constructor memory preflight failed')
    # Promote only after the isolated constructor probe succeeds.  The wrapper
    # removes either this staging tree or the new final venv if a later install
    # step fails, preserving every previous release/venv.
    os.replace(staging,venv)
    created_paths.discard(staging)
    created_paths.add(venv)
    python=venv/'bin/python'
    # All previous runtime releases/current/venvs are left untouched.
    STATE.mkdir(parents=True,exist_ok=True);os.chown(STATE,identity.pw_uid,identity.pw_gid);os.chmod(STATE,0o700)
    secret=Path('/etc/tradebot/shadow.env')
    if not secret.is_file() or secret.stat().st_uid!=0 or secret.stat().st_mode&0o077:
        raise RuntimeError('root-only monitoring secret not configured')
    # Group-readable activation needs directory traversal, not secret reads.
    if ACTIVATION.parent.is_symlink() or ACTIVATION.parent.stat().st_uid!=0:
        raise RuntimeError('unexpected runtime configuration directory owner')
    os.chown(ACTIVATION.parent,0,identity.pw_gid)
    os.chmod(ACTIVATION.parent,0o710)
    values=dict(REFERENCE_PYTHON=str(python),REFERENCE_STATE=str(STATE),REFERENCE_ACTIVATION=str(ACTIVATION),
                REFERENCE_MANIFEST=str(root/manifest['deployment_manifest']),REFERENCE_SEED=str(root/manifest['seed_path']),
                REFERENCE_SEED_SHA256=manifest['seed_sha256'])
    atomic(ENV,''.join(key+'='+value+'\n' for key,value in values.items()),group=identity.pw_gid)
    activation=json.loads((root/manifest['activation_path']).read_text())
    if activation['enabled'] is not False: raise RuntimeError('install cannot activate')
    atomic(ACTIVATION,json.dumps(activation,indent=2),group=identity.pw_gid)
    run(['sudo','-n','-u','tradebot','test','-r',str(ACTIVATION)])
    run(['sudo','-n','-u','tradebot','test','!','-r',str(secret)])
    for unit in INSTALL_UNITS:
        target=Path('/etc/systemd/system')/unit
        atomic(target,(root/'deploy/systemd'/unit).read_text(),mode=0o644)
    atomic('/etc/systemd/journald@tradebot-reference.conf.d/limits.conf',
           '[Journal]\nSystemMaxUse=200M\nRuntimeMaxUse=50M\nMaxRetentionSec=30day\n',mode=0o644)
    run(['systemd-analyze','verify',*[str(Path('/etc/systemd/system')/unit) for unit in INSTALL_UNITS]])
    link=BASE/'reference-current'
    previous=str(link.resolve()) if link.exists() else None
    temporary=BASE/('reference-current.'+manifest['release_id'])
    if temporary.exists() or temporary.is_symlink(): raise FileExistsError('staging link already exists')
    temporary.symlink_to(root,target_is_directory=True);os.replace(temporary,link)
    run(['systemctl','daemon-reload'])
    record=dict(status='INSTALLED_NOT_STARTED',release=str(root),manifest_sha256=expected_hash,venv=str(venv),
                previous_reference_release=previous,constructor_probe=proof,installed_at=datetime.now(timezone.utc).isoformat(),
                live_execution_enabled=False,services_started=False)
    atomic(STATE/'installation.json',json.dumps(record,indent=2),group=identity.pw_gid)
    print(json.dumps(record))


def _install_locked(root,expected_hash):
    manifest=verify(root,expected_hash)
    current=BASE/'reference-current'
    previous_current=current.resolve() if current.exists() or current.is_symlink() else None
    config_snapshot=snapshot_files(installation_files())
    created_paths=set()
    try:
        _install(root,expected_hash,created_paths)
    except BaseException as original:
        rollback_failures=[]
        # The symlink is switched late in install(), but restore it if a
        # subsequent filesystem/systemd step fails so no dangling current
        # pointer can outlive the failed attempt.
        try:
            if current.is_symlink() and current.resolve()==Path(root).resolve():
                if previous_current is None:
                    current.unlink()
                else:
                    rollback=BASE/('.reference-current.rollback.'+manifest['release_id'])
                    if rollback.exists() or rollback.is_symlink(): rollback.unlink()
                    rollback.symlink_to(previous_current,target_is_directory=True)
                    os.replace(rollback,current)
        except OSError as error:
            rollback_failures.append('CURRENT_SYMLINK_ROLLBACK_FAILED:'+type(error).__name__)
        # _install writes ENV, activation, units and journald limits before it
        # records INSTALLED_NOT_STARTED.  If any of those steps fails, return
        # every file to its exact prior bytes/owner/mode before cleaning the
        # new venv.  This prevents a failed release from poisoning the
        # previous release's runtime contract.
        try:
            restore_files(config_snapshot)
            run(['systemctl','daemon-reload'])
        except (OSError,RuntimeError,subprocess.SubprocessError) as error:
            rollback_failures.append('CONFIG_ROLLBACK_FAILED:'+type(error).__name__)
        if rollback_failures:
            # Do not leave a partially switched release looking installable.
            # The next ``start`` must stop here until an operator reconciles
            # the pointer/configuration explicitly.
            try:
                record=json.loads((STATE/'installation.json').read_text())
            except (OSError,ValueError,TypeError):
                record={}
            record.update(status='ROLLBACK_FAILED',services_started=None,
                          cleanup_failures=rollback_failures,
                          rollback_failed_at=datetime.now(timezone.utc).isoformat())
            try:
                identity=pwd.getpwnam('tradebot')
                atomic(STATE/'installation.json',json.dumps(record,indent=2),group=identity.pw_gid)
            except Exception:
                # The raised error still fails closed even if the state marker
                # itself cannot be written; never hide the rollback failure.
                pass
        # Cleanup is ownership-based: only paths claimed by this attempt can
        # be removed.  Durable installation state is not a cleanup authority;
        # in particular, a pending start record may belong to an existing
        # release whose venv must remain intact on retry.
        for path in created_paths:
            if path.exists():
                shutil.rmtree(path)
        if rollback_failures:
            raise RuntimeError('INSTALL_ROLLBACK_FAILED:'+','.join(rollback_failures)) from original
        raise


def install(root,expected_hash):
    with host_lock():
        return _install_locked(root,expected_hash)


def _start_locked(root,expected_hash):
    manifest=verify(root,expected_hash)
    if os.geteuid()!=0: raise PermissionError('root activation required')
    installed=json.loads((STATE/'installation.json').read_text())
    if installed['release']!=str(Path(root).resolve()) or installed['manifest_sha256']!=expected_hash:
        raise ValueError('installed release proof mismatch')
    active=json.loads(ACTIVATION.read_text())
    if active['deployment_id']!=manifest['release_id'] or active['live_execution_enabled'] is not False:
        raise ValueError('activation identity mismatch')
    template=json.loads((Path(root)/manifest['activation_path']).read_text())
    activation_for_compare=dict(active)
    if installed.get('status')=='STARTING': activation_for_compare['enabled']=False
    if activation_for_compare!=template: raise ValueError('installed activation differs from verified release')
    if (BASE/'reference-current').resolve()!=Path(root).resolve(): raise ValueError('current release pointer mismatch')
    # A process/SSH death can occur after activation is enabled but before the
    # final installation record is written.  Reconcile that durable STARTING
    # state from the actual service state instead of permanently locking out
    # the release or starting a second copy.
    if installed.get('status')=='STARTING':
        states={unit:subprocess.run(['systemctl','is-active',unit],capture_output=True,text=True).stdout.strip()
                for unit in SERVICES}
        if active.get('enabled') is True and all(value=='active' for value in states.values()):
            installed.update(status='START_REQUESTED_ACCEPTANCE_PENDING',services_started=True,
                             started_at=installed.get('started_at') or datetime.now(timezone.utc).isoformat())
            atomic(STATE/'installation.json',json.dumps(installed,indent=2),group=pwd.getpwnam('tradebot').pw_gid)
            print(json.dumps(installed)); return
        failures=[]
        active['enabled']=False
        try: atomic(ACTIVATION,json.dumps(active,indent=2),group=pwd.getpwnam('tradebot').pw_gid)
        except Exception: failures.append('ACTIVATION_DISABLE_FAILED')
        for unit in SERVICES:
            try: run(['systemctl','disable','--now',unit])
            except Exception: failures.append('STOP_FAILED:'+unit)
        installed.update(status='START_FAILED_RECONCILIATION_REQUIRED',services_started=None,cleanup_failures=failures)
        atomic(STATE/'installation.json',json.dumps(installed,indent=2),group=pwd.getpwnam('tradebot').pw_gid)
        raise RuntimeError('incomplete STARTING state reconciled; explicit reinstall required')
    assert_stopped(SERVICES+LEGACY)
    if installed.get('status')!='INSTALLED_NOT_STARTED':
        raise ValueError('explicit installed-not-started state required')
    if active.get('enabled') is not False: raise ValueError('activation must be disabled before controlled start')
    installed.update(status='STARTING',services_started=False)
    atomic(STATE/'installation.json',json.dumps(installed,indent=2),group=pwd.getpwnam('tradebot').pw_gid)
    active['enabled']=True
    try:
        atomic(ACTIVATION,json.dumps(active,indent=2),group=pwd.getpwnam('tradebot').pw_gid)
        run(['systemctl','enable','--now','tradebot-reference-collector.service','tradebot-reference-notifier.service','tradebot-reference-dashboard.service'])
        run(['systemctl','enable','--now','tradebot-reference-worker.service'])
    except BaseException:
        # Only this deployment's previously stopped services are in scope.
        # Preserve every state/release/venv, and never restart old strategies.
        failures=[]
        active['enabled']=False
        try: atomic(ACTIVATION,json.dumps(active,indent=2),group=pwd.getpwnam('tradebot').pw_gid)
        except Exception: failures.append('ACTIVATION_DISABLE_FAILED')
        for unit in SERVICES:
            try: run(['systemctl','disable','--now',unit])
            except Exception: failures.append('STOP_FAILED:'+unit)
        installed.update(status='START_FAILED_RECONCILIATION_REQUIRED',services_started=None,cleanup_failures=failures)
        atomic(STATE/'installation.json',json.dumps(installed,indent=2),group=pwd.getpwnam('tradebot').pw_gid)
        raise
    installed.update(status='START_REQUESTED_ACCEPTANCE_PENDING',services_started=True,started_at=datetime.now(timezone.utc).isoformat())
    atomic(STATE/'installation.json',json.dumps(installed,indent=2),group=pwd.getpwnam('tradebot').pw_gid)
    print(json.dumps(installed))


def start(root,expected_hash):
    with host_lock():
        return _start_locked(root,expected_hash)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['verify','install','start'])
    parser.add_argument('--root',required=True);parser.add_argument('--manifest-sha256',required=True)
    args=parser.parse_args()
    if args.action=='verify': print(json.dumps(verify(args.root,args.manifest_sha256)))
    else: globals()[args.action](args.root,args.manifest_sha256)
