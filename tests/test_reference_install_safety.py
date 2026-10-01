"""No root/systemd/network operations: installer boundary fault injection."""
import importlib.util
import json
import multiprocessing
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


def _lock_worker(lock_path, acquired, release):
    if sys.platform == 'win32':
        sys.modules.setdefault('pwd',SimpleNamespace(getpwnam=lambda _:SimpleNamespace(pw_gid=1000)))
    spec=importlib.util.spec_from_file_location('isolated_reference_installer_worker',Path(__file__).parents[1]/'deploy/reference_install.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.LOCK_PATH=Path(lock_path)
    with module.host_lock():
        acquired.set()
        if release is not None:
            release.wait(10)


@pytest.fixture
def installer(tmp_path,monkeypatch):
    monkeypatch.setitem(sys.modules,'pwd',SimpleNamespace(getpwnam=lambda _:SimpleNamespace(pw_gid=1000)))
    spec=importlib.util.spec_from_file_location('isolated_reference_installer',Path(__file__).parents[1]/'deploy/reference_install.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    monkeypatch.setattr(module,'BASE',tmp_path/'opt')
    monkeypatch.setattr(module,'STATE',tmp_path/'state')
    monkeypatch.setattr(module,'ACTIVATION',tmp_path/'activation.json')
    monkeypatch.setattr(module,'LOCK_PATH',tmp_path/'reference-install.lock')
    monkeypatch.setattr(module.os,'geteuid',lambda:0,raising=False)
    def atomic(path,text,**kwargs):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)
    monkeypatch.setattr(module,'atomic',atomic)
    return module


def release(module):
    root=module.BASE/'releases'/'r1';root.mkdir(parents=True)
    active=dict(enabled=False,live_execution_enabled=False,deployment_id='r1',bundle_hashes={'test':'h'})
    files={'activation.json':active,'deployment.json':{},'seed.json':{}}
    for name,value in files.items(): (root/name).write_text(json.dumps(value))
    manifest=dict(schema_version='three_reference_release_v1',release_id='r1',live_execution_enabled=False,
                  activation_path='activation.json',deployment_manifest='deployment.json',seed_path='seed.json',
                  files=[dict(path=name,sha256=module.digest(root/name)) for name in files])
    (root/'release_manifest.json').write_text(json.dumps(manifest))
    return root,manifest


def test_unlisted_code_cannot_enter_verified_release(installer):
    root,_=release(installer)
    digest=installer.digest(root/'release_manifest.json')
    assert installer.verify(root,digest)['release_id']=='r1'
    (root/'sitecustomize.py').write_text('raise RuntimeError("unlisted")')
    with pytest.raises(ValueError,match='undeclared'):
        installer.verify(root,digest)


@pytest.mark.parametrize('change',['duplicate','outside_control'])
def test_manifest_has_unique_verified_control_paths(installer,change):
    root,manifest=release(installer)
    if change=='duplicate': manifest['files'].append(manifest['files'][0])
    else: manifest['seed_path']='../unverified.json'
    (root/'release_manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError): installer.verify(root,installer.digest(root/'release_manifest.json'))


@pytest.mark.parametrize('failed_phase',['collector','worker'])
def test_partial_start_disables_activation_and_only_new_services(installer,monkeypatch,failed_phase):
    root,manifest=release(installer)
    checksum=installer.digest(root/'release_manifest.json')
    installer.STATE.mkdir()
    installer.ACTIVATION.write_text((root/'activation.json').read_text())
    (installer.STATE/'installation.json').write_text(json.dumps(dict(status='INSTALLED_NOT_STARTED',release=str(root.resolve()),manifest_sha256=checksum)))
    # Windows CI need not have symlink privileges; simulate only current link lookup.
    original=Path.resolve
    monkeypatch.setattr(Path,'resolve',lambda p,*a,**kw:root.resolve() if p==installer.BASE/'reference-current' else original(p,*a,**kw))
    checked=[]
    monkeypatch.setattr(installer,'assert_stopped',lambda units:checked.extend(units))
    calls=[]
    def command(args,**kwargs):
        calls.append(args)
        if 'enable' in args and 'tradebot-reference-'+failed_phase+'.service' in args:
            raise RuntimeError('simulated start failure')
    monkeypatch.setattr(installer,'run',command)
    with pytest.raises(RuntimeError,match='simulated'):
        installer.start(root,checksum)
    assert json.loads(installer.ACTIVATION.read_text())['enabled'] is False
    assert checked==installer.SERVICES+installer.LEGACY
    stopped=[call[-1] for call in calls if 'disable' in call]
    assert stopped==installer.SERVICES
    record=json.loads((installer.STATE/'installation.json').read_text())
    assert record['status']=='START_FAILED_RECONCILIATION_REQUIRED'
    assert record['services_started'] is None
    assert root.exists()


def test_failed_retry_preserves_existing_pending_release_venv(installer,monkeypatch):
    root,manifest=release(installer)
    checksum=installer.digest(root/'release_manifest.json')
    existing=installer.BASE/'venvs'/'r1'
    existing.mkdir(parents=True)
    marker=existing/'existing-release.marker'
    marker.write_text('keep')
    installer.STATE.mkdir()
    (installer.STATE/'installation.json').write_text(json.dumps(dict(
        status='START_REQUESTED_ACCEPTANCE_PENDING',release=str(root.resolve()),
        manifest_sha256=checksum,venv=str(existing))))
    monkeypatch.setattr(installer,'snapshot_files',lambda paths:{})
    monkeypatch.setattr(installer,'restore_files',lambda captured:None)
    monkeypatch.setattr(installer,'assert_stopped',lambda units:None)
    monkeypatch.setattr(installer,'run',lambda *args,**kwargs:None)

    with pytest.raises(FileExistsError,match='existing venv preserved'):
        installer.install(root,checksum)

    assert marker.read_text()=='keep'


def test_host_lock_serializes_across_processes(tmp_path):
    context=multiprocessing.get_context('spawn')
    lock_path=tmp_path/'reference-install.lock'
    holder_acquired=context.Event()
    waiter_acquired=context.Event()
    release=context.Event()
    holder=context.Process(target=_lock_worker,args=(str(lock_path),holder_acquired,release))
    waiter=None
    try:
        holder.start()
        assert holder_acquired.wait(10)
        waiter=context.Process(target=_lock_worker,args=(str(lock_path),waiter_acquired,None))
        waiter.start()
        assert not waiter_acquired.wait(0.4)
        release.set()
        assert waiter_acquired.wait(10)
    finally:
        release.set()
        for process in (holder,waiter):
            if process is None:
                continue
            process.join(10)
            if process.is_alive():
                process.terminate();process.join(5)
        assert holder.exitcode==0
        if waiter is not None:
            assert waiter.exitcode==0


@pytest.mark.parametrize('previous', [None, 'previous-installation'])
def test_install_failure_restores_installation_state_record(installer,monkeypatch,previous):
    root,manifest=release(installer)
    checksum=installer.digest(root/'release_manifest.json')
    state_file=installer.STATE/'installation.json'
    installer.STATE.mkdir(parents=True)
    if previous is not None:
        state_file.write_text(previous)

    def fail_after_state_replacement(_root,_checksum,_created_paths):
        state_file.write_text('new-installation')
        raise BrokenPipeError('simulated output failure after state replacement')

    monkeypatch.setattr(installer,'_install',fail_after_state_replacement)
    monkeypatch.setattr(installer,'run',lambda *args,**kwargs:None)

    with pytest.raises(BrokenPipeError,match='simulated output failure'):
        installer.install(root,checksum)

    if previous is None:
        assert not state_file.exists()
    else:
        assert state_file.read_text()=='previous-installation'


def test_shadow_requirements_pin_frozen_ranker_dependency():
    requirements=(Path(__file__).parents[1]/'deploy/requirements-shadow.txt').read_text(encoding='utf-8')
    lines=[line.strip() for line in requirements.splitlines() if line.strip() and not line.lstrip().startswith('#')]
    assert lines.count('scikit-learn==1.9.0')==1
