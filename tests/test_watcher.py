import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from traceai.config import DEFAULT_EXPERIMENT
from traceai.errors import ConfigurationError, ProbeExecutionError, StorageError
from traceai.runtimes.mock import MockRuntime
from traceai.watcher import CheckpointWatcher, checkpoint_fingerprint


def checkpoint(root: Path, name: str):
    path = root / name
    path.mkdir(parents=True)
    (path / "config.json").write_text('{"architectures":["FixtureForCausalLM"]}')
    (path / "model.safetensors").write_bytes(b"fixture weights")
    return path


def test_watcher_appends_stable_checkpoints_and_rejects_mutated_history(tmp_path: Path):
    root = tmp_path / "checkpoints"
    root.mkdir()
    config = tmp_path / "experiment.yaml"
    config.write_text(DEFAULT_EXPERIMENT)
    first = checkpoint(root, "epoch-1")
    watcher = CheckpointWatcher(root, config, tmp_path / ".traceai", stable_for=0)
    experiment_id = watcher.poll()
    assert experiment_id
    assert watcher.poll() is None

    checkpoint(root, "epoch-2")
    assert watcher.poll() == experiment_id
    record = watcher.repository.get(experiment_id)
    assert record["status"] == "complete"
    assert len(record["observations"]) == 10
    assert len(record["evidence"]) == 60

    (first / "config.json").write_text('{"changed":true}')
    with pytest.raises(ConfigurationError, match="changed after evaluation"):
        watcher.poll()


def test_incomplete_sharded_checkpoint_is_not_stable(tmp_path: Path):
    path = checkpoint(tmp_path, "partial")
    (path / "model.safetensors.index.json").write_text(
        '{"weight_map":{"layer":"missing.safetensors"}}'
    )
    assert checkpoint_fingerprint(path) is None


def test_failed_first_watch_batch_resumes_saved_work_after_restart(tmp_path: Path, monkeypatch):
    root = tmp_path / "checkpoints"
    checkpoint(root, "checkpoint-2")
    checkpoint(root, "checkpoint-10")
    config = tmp_path / "experiment.yaml"
    config.write_text(DEFAULT_EXPERIMENT)
    project = tmp_path / ".traceai"
    watcher = CheckpointWatcher(root, config, project, stable_for=0)
    original = MockRuntime.generate
    completed_generations = 0
    failed = False

    def fail_once(self, request):
        nonlocal failed, completed_generations
        # Session linkage must exist before any model work, including a process kill.
        assert watcher.repository.get_watch_session(str(root)) is not None
        if request.checkpoint == "checkpoint-10" and not failed:
            failed = True
            raise RuntimeError("interrupted first watch batch")
        if request.checkpoint == "checkpoint-2":
            completed_generations += 1
        return original(self, request)

    monkeypatch.setattr(MockRuntime, "generate", fail_once)
    with pytest.raises(ProbeExecutionError, match="interrupted first watch batch"):
        watcher.poll()
    session = watcher.repository.get_watch_session(str(root))
    assert session is not None
    saved_id = session["experiment_id"]
    assert [item["id"] for item in session["processed"]] == ["checkpoint-2", "checkpoint-10"]
    before = completed_generations
    assert before > 0

    restarted = CheckpointWatcher(root, config, project, stable_for=0)
    assert restarted.poll() == saved_id
    assert completed_generations == before
    assert len(restarted.repository.list_experiments()) == 1
    assert restarted.repository.get(saved_id)["status"] == "complete"
    assert restarted.poll() is None


@pytest.mark.parametrize(
    "filename", ["tokenizer.json", "trainer_state.json", "model.safetensors.index.json"]
)
def test_fingerprint_tracks_tokenizer_training_state_and_shard_index(tmp_path: Path, filename: str):
    path = checkpoint(tmp_path, "checkpoint-1")
    sidecar = path / filename
    sidecar.write_text(
        '{"weight_map":{"layer":"model.safetensors"},"version":1}'
        if filename.endswith(".index.json")
        else '{"version":1}'
    )
    before = checkpoint_fingerprint(path)
    sidecar.write_text(sidecar.read_text().replace('"version":1', '"version":2'))
    assert before is not None
    assert checkpoint_fingerprint(path) != before


@pytest.mark.parametrize("filename", ["config.json", "model.safetensors", "tokenizer.json"])
def test_checkpoint_fingerprint_rejects_external_symlinks(tmp_path: Path, filename: str):
    path = checkpoint(tmp_path, "checkpoint-1")
    external = tmp_path / "external"
    external.write_bytes(b"external contents")
    target = path / filename
    target.unlink(missing_ok=True)
    target.symlink_to(external)
    assert checkpoint_fingerprint(path) is None


def test_checkpoint_fingerprint_tolerates_file_disappearing_during_read(
    tmp_path: Path, monkeypatch
):
    path = checkpoint(tmp_path, "checkpoint-1")
    original = Path.read_bytes

    def disappeared(self):
        if self.name == "config.json":
            raise FileNotFoundError("producer renamed file")
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", disappeared)
    assert checkpoint_fingerprint(path) is None


def test_weight_metadata_detects_same_size_replacement_with_preserved_mtime(tmp_path: Path):
    path = checkpoint(tmp_path, "checkpoint-1")
    weights = path / "model.safetensors"
    before = checkpoint_fingerprint(path)
    old = weights.stat()
    replacement = path / "replacement.tmp"
    replacement.write_bytes(b"changed weights")
    assert replacement.stat().st_size == old.st_size
    os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
    replacement.replace(weights)
    assert checkpoint_fingerprint(path) != before


def test_incomplete_checkpoint_restarts_stability_timer(tmp_path: Path, monkeypatch):
    root = tmp_path / "checkpoints"
    path = checkpoint(root, "checkpoint-1")
    config = tmp_path / "experiment.yaml"
    config.write_text(DEFAULT_EXPERIMENT)
    watcher = CheckpointWatcher(root, config, tmp_path / ".traceai", stable_for=2)
    times = iter([0, 1, 10, 12])
    monkeypatch.setattr("traceai.watcher.time.monotonic", lambda: next(times))
    assert watcher._scan() == []
    (path / "model.safetensors").unlink()
    assert watcher._scan() == []
    (path / "model.safetensors").write_bytes(b"fixture weights")
    assert watcher._scan() == []
    assert [item["id"] for item in watcher._scan()] == ["checkpoint-1"]


def test_shard_index_cannot_reference_weights_outside_checkpoint(tmp_path: Path):
    path = checkpoint(tmp_path, "checkpoint-1")
    (tmp_path / "outside.safetensors").write_bytes(b"weights")
    (path / "model.safetensors.index.json").write_text(
        '{"weight_map":{"layer":"../outside.safetensors"}}'
    )
    assert checkpoint_fingerprint(path) is None


@pytest.mark.parametrize("state", ["missing", "unsafe"])
def test_previously_evaluated_checkpoint_cannot_disappear_or_become_unsafe(
    tmp_path: Path, state: str
):
    root = tmp_path / "checkpoints"
    path = checkpoint(root, "checkpoint-1")
    config = tmp_path / "experiment.yaml"
    config.write_text(DEFAULT_EXPERIMENT)
    watcher = CheckpointWatcher(root, config, tmp_path / ".traceai", stable_for=0)
    saved_id = watcher.poll()
    if state == "missing":
        (path / "model.safetensors").unlink()
    else:
        external = tmp_path / "external-tokenizer.json"
        external.write_text("{}")
        (path / "tokenizer.json").symlink_to(external)
    with pytest.raises(ConfigurationError, match="checkpoint-1 is missing, incomplete, or unsafe"):
        watcher.poll()
    assert watcher.repository.get_watch_session(str(root))["experiment_id"] == saved_id


def test_failed_pending_checkpoint_must_remain_complete_before_retry(tmp_path: Path, monkeypatch):
    root = tmp_path / "checkpoints"
    path = checkpoint(root, "checkpoint-1")
    config = tmp_path / "experiment.yaml"
    config.write_text(DEFAULT_EXPERIMENT)
    watcher = CheckpointWatcher(root, config, tmp_path / ".traceai", stable_for=0)

    def fail(self, request):
        raise RuntimeError("injected failure")

    monkeypatch.setattr(MockRuntime, "generate", fail)
    with pytest.raises(ProbeExecutionError, match="injected failure"):
        watcher.poll()
    (path / "model.safetensors").unlink()
    with pytest.raises(ConfigurationError, match="missing, incomplete, or unsafe"):
        watcher.poll()
    assert len(watcher.repository.list_experiments()) == 1


def test_watch_lock_prevents_competing_watcher_from_reading_stale_session(
    tmp_path: Path, monkeypatch
):
    root = tmp_path / "checkpoints"
    checkpoint(root, "checkpoint-1")
    config = tmp_path / "experiment.yaml"
    config.write_text(DEFAULT_EXPERIMENT)
    project = tmp_path / ".traceai"
    first = CheckpointWatcher(root, config, project, stable_for=0)
    second = CheckpointWatcher(root, config, project, stable_for=0)
    entered = Event()
    release = Event()
    original = MockRuntime.generate

    def slow(self, request):
        entered.set()
        assert release.wait(timeout=5)
        return original(self, request)

    def unexpected_session_read(directory):
        raise AssertionError("Competing watcher read a session before acquiring the watch lock")

    monkeypatch.setattr(MockRuntime, "generate", slow)
    monkeypatch.setattr(second.repository, "get_watch_session", unexpected_session_read)
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(first.poll)
        try:
            assert entered.wait(timeout=5)
            with pytest.raises(StorageError, match="watch"):
                second.poll()
        finally:
            release.set()
        assert result.result(timeout=5)
    assert len(first.repository.list_experiments()) == 1


def test_legacy_watch_fingerprint_migrates_only_after_original_identity_matches(tmp_path: Path):
    root = tmp_path / "checkpoints"
    path = checkpoint(root, "checkpoint-1")
    config = tmp_path / "experiment.yaml"
    config.write_text(DEFAULT_EXPERIMENT)
    watcher = CheckpointWatcher(root, config, tmp_path / ".traceai", stable_for=0)
    experiment_id = watcher.poll()
    session = watcher.repository.get_watch_session(str(root))
    old = hashlib.sha256((path / "config.json").read_bytes())
    for weights in sorted(path.glob("*.safetensors")):
        stat = weights.stat()
        old.update(f"{weights.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    processed = session["processed"]
    processed[0].pop("fingerprint_version")
    processed[0]["fingerprint"] = old.hexdigest()
    watcher.repository.save_watch_session(str(root), experiment_id, watcher.base_config, processed)
    assert watcher.poll() is None
    upgraded = watcher.repository.get_watch_session(str(root))["processed"][0]
    assert upgraded["fingerprint_version"] == 2
    assert upgraded["fingerprint"] == checkpoint_fingerprint(path)

    upgraded.pop("fingerprint_version")
    upgraded["fingerprint"] = old.hexdigest()
    watcher.repository.save_watch_session(str(root), experiment_id, watcher.base_config, [upgraded])
    (path / "config.json").write_text('{"changed":true}')
    with pytest.raises(ConfigurationError, match="Legacy checkpoint.*changed after evaluation"):
        watcher.poll()


@pytest.mark.parametrize(
    "timing",
    [
        {"stable_for": float("nan")},
        {"stable_for": float("inf")},
        {"interval": float("nan")},
        {"interval": float("inf")},
    ],
)
def test_nonfinite_watch_timing_is_rejected(tmp_path: Path, timing):
    root = tmp_path / "checkpoints"
    root.mkdir()
    config = tmp_path / "experiment.yaml"
    config.write_text(DEFAULT_EXPERIMENT)
    with pytest.raises(ConfigurationError, match="finite"):
        CheckpointWatcher(root, config, tmp_path / ".traceai", **timing)
