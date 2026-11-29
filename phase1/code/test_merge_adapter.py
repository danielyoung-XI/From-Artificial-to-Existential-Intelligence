"""Tests for merge_adapter.discover() (pure stdlib; torch path is pod-only)."""
import merge_adapter as ma
import pytest


def _mk(run, adapter=True, merged=False):
    run.mkdir(parents=True, exist_ok=True)
    if adapter:
        (run / "adapter").mkdir()
        (run / "adapter" / "adapter_config.json").write_text("{}")
    if merged:
        (run / "merged").mkdir()
        (run / "merged" / "config.json").write_text("{}")


def test_discover_needs_merge(tmp_path):
    _mk(tmp_path / "runA", adapter=True, merged=False)   # needs merge
    _mk(tmp_path / "runB", adapter=True, merged=True)    # already merged
    _mk(tmp_path / "runC", adapter=False)                # not a run (no adapter)
    todo = [d.name for d in ma.discover(tmp_path)]
    assert todo == ["runA"]


def test_discover_force_includes_merged(tmp_path):
    _mk(tmp_path / "runB", adapter=True, merged=True)
    assert [d.name for d in ma.discover(tmp_path, force=True)] == ["runB"]


def test_discover_sorted(tmp_path):
    for n in ["r3", "r1", "r2"]:
        _mk(tmp_path / n, adapter=True)
    assert [d.name for d in ma.discover(tmp_path)] == ["r1", "r2", "r3"]


def test_discover_missing_dir_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        ma.discover(tmp_path / "nope")


def test_list_mode_runs_without_torch(tmp_path, capsys):
    _mk(tmp_path / "runA", adapter=True)
    rc = ma.main(["--runs-dir", str(tmp_path), "--list"])
    assert rc == 0 and "runA" in capsys.readouterr().out
