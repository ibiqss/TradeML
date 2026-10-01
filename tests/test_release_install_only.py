"""An installation failure must never reactivate a previous trading process."""
from pathlib import Path
import pytest
from deploy.systemd import release_shadow as deployment


@pytest.mark.parametrize("fail_disable", [False, True])
def test_install_only_never_starts_even_on_disable_failure(tmp_path, monkeypatch, fail_disable):
    # Use a simulated symlink to make rollback checks portable on Windows.
    current = tmp_path / "current"
    previous = tmp_path / "previous"
    selected = {"path": previous}
    original_resolve, original_is_symlink = Path.resolve, Path.is_symlink
    original_unlink, original_symlink = Path.unlink, Path.symlink_to
    monkeypatch.setattr(Path, "resolve", lambda p, *a, **k: selected["path"] if p == current else original_resolve(p,*a,**k))
    monkeypatch.setattr(Path, "is_symlink", lambda p: selected["path"] is not None if p == current else original_is_symlink(p))
    monkeypatch.setattr(Path, "unlink", lambda p, *a, **k: selected.update(path=None) if p == current else original_unlink(p,*a,**k))
    monkeypatch.setattr(Path, "symlink_to", lambda p, target, **k: selected.update(path=target) if p == current else original_symlink(p,target,**k))
    monkeypatch.setattr(deployment, "_copy_tree", lambda source,target: target.mkdir())
    monkeypatch.setattr(deployment, "_attach_persistent_runtime", lambda *a,**k: None)
    monkeypatch.setattr(deployment, "_validate_install_only", lambda *a,**k: None)
    monkeypatch.setattr(deployment, "_install_units", lambda *a,**k: None)
    monkeypatch.setattr(deployment, "_atomic_switch", lambda source,target: selected.update(path=target))
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        assert not any(word in command for word in ("start", "restart", "enable"))
        if fail_disable and "disable" in command:
            assert kwargs.get("check", True)
            raise RuntimeError("disable denied")
    monkeypatch.setattr(deployment, "_run", run)
    args = dict(source=tmp_path,release_root=tmp_path/"releases",current=current,
                python_bin=Path("python"),release_id="new",dry_run=False,install_only=True)
    if fail_disable:
        with pytest.raises(RuntimeError,match="disable denied"):
            deployment.release(**args)
        assert selected["path"] == previous
    else:
        assert deployment.release(**args) == selected["path"]
    assert calls
