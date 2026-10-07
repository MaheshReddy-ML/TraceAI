import json
from pathlib import Path

import pytest

from traceai import monitoring
from traceai.health import DataSource
from traceai.monitoring import (
    CheckpointMonitorWatcher,
    Monitor,
    MonitorConfig,
    read_monitor_report,
)
from traceai.monitoring_types import ReviewerConfig, ReviewerResult
from traceai.schemas import ModelSpec


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def make_monitor(tmp_path: Path, torch, *, reviewer: bool = False, data=None):
    directory = tmp_path / "checkpoints"
    directory.mkdir()
    torch.save({"weight": torch.tensor([1.0, 0.0])}, directory / "model_epoch_1.pt")
    config = MonitorConfig(
        name="checkpoint-file-watch",
        checkpoint_directory=directory,
        reviewer=(
            ReviewerConfig(model=ModelSpec(runtime="mock", model="synthetic-reviewer"))
            if reviewer
            else None
        ),
        data=data or [],
    )
    return Monitor(config, tmp_path / ".traceai"), directory


def assert_saved_hold(monitor: Monitor, report):
    assert report is not None
    assert report.decision.action == "hold"
    assert report.decision.status in {"block", "incomplete"}
    assert read_monitor_report(monitor.project_dir).id == report.id
    assert read_monitor_report(monitor.project_dir, report.id).decision == report.decision
    assert (monitor.store / "runs" / report.id / "report.md").is_file()


def test_checkpoint_file_watch_saves_first_report_and_skips_unchanged_after_restart(
    tmp_path: Path, torch
):
    monitor, directory = make_monitor(tmp_path, torch)
    watcher = CheckpointMonitorWatcher(monitor, stable_for=0)
    first = watcher.poll()
    assert first is not None
    assert first.decision.status == "pass"
    assert first.checks["checkpoints"] == "complete"
    assert read_monitor_report(monitor.project_dir).id == first.id
    saved_state = json.loads(watcher.state_path.read_text())
    assert saved_state["report_id"] == first.id
    assert watcher.poll() is None

    restarted = CheckpointMonitorWatcher(Monitor(monitor.config, monitor.project_dir), stable_for=0)
    assert restarted.poll() is None
    assert restarted.previous_report().id == first.id
    assert len(list((monitor.store / "runs").iterdir())) == 1
    torch.save({"weight": torch.tensor([3.0, 0.0])}, directory / "model_epoch_2.pt")
    assert restarted.previous_report() is None


def test_new_epoch_and_training_stats_each_trigger_one_new_report(tmp_path: Path, torch):
    monitor, directory = make_monitor(tmp_path, torch)
    watcher = CheckpointMonitorWatcher(monitor, stable_for=0)
    first = watcher.poll()
    torch.save({"weight": torch.tensor([2.0, 0.0])}, directory / "model_epoch_2.pt")
    second = watcher.poll()
    assert second is not None and second.id != first.id
    assert second.decision.action == "continue"
    assert any(item.code == "checkpoint_weight_drift" for item in second.findings)
    assert watcher.poll() is None

    torch.save({"loss_history": [4.0, 2.0]}, directory / "training_stats.pt")
    third = watcher.poll()
    assert third is not None and third.id != second.id
    assert third.decision.action == "continue"
    metrics = next(item for item in third.artifacts if item.kind == "training_metrics")
    assert metrics.summary["metrics"]["loss"]["latest"] == 2
    assert watcher.poll() is None
    assert len(list((monitor.store / "runs").iterdir())) == 3


def test_checkpoint_file_watch_requires_full_stability_interval_after_each_change(
    tmp_path: Path, monkeypatch, torch
):
    monitor, directory = make_monitor(tmp_path, torch)
    now = [0.0]
    monkeypatch.setattr(monitoring.time, "monotonic", lambda: now[0])
    watcher = CheckpointMonitorWatcher(monitor, stable_for=2)
    assert watcher.poll() is None
    now[0] = 1.9
    assert watcher.poll() is None
    now[0] = 2.0
    assert watcher.poll() is not None

    now[0] = 2.1
    torch.save({"weight": torch.ones(2)}, directory / "model_epoch_2.pt")
    assert watcher.poll() is None
    now[0] = 4.0
    assert watcher.poll() is None
    now[0] = 4.2
    assert watcher.poll() is not None


def test_reviewer_time_checkpoint_mutation_persists_incomplete_hold(
    tmp_path: Path, monkeypatch, torch
):
    monitor, directory = make_monitor(tmp_path, torch, reviewer=True)

    def mutate(config, records):
        torch.save({"weight": torch.tensor([9.0, 0.0])}, directory / "model_epoch_1.pt")
        return ReviewerResult(status="complete", summary="Test reviewer completed")

    monkeypatch.setattr(monitoring, "review_evidence", mutate)
    watcher = CheckpointMonitorWatcher(monitor, stable_for=0)
    report = watcher.poll()
    assert_saved_hold(monitor, report)
    assert report.decision.status == "incomplete"
    assert report.checks["artifact_integrity"] == "incomplete"
    assert report.errors
    assert not watcher.state_path.exists()


def test_checkpoint_added_during_review_persists_integrity_hold_then_recovers(
    tmp_path: Path, monkeypatch, torch
):
    monitor, directory = make_monitor(tmp_path, torch, reviewer=True)
    added = False

    def add_epoch(config, records):
        nonlocal added
        if not added:
            torch.save({"weight": torch.tensor([2.0, 0.0])}, directory / "model_epoch_2.pt")
            added = True
        return ReviewerResult(status="complete", summary="Test reviewer completed")

    monkeypatch.setattr(monitoring, "review_evidence", add_epoch)
    watcher = CheckpointMonitorWatcher(monitor, stable_for=0)
    stale = watcher.poll()
    assert_saved_hold(monitor, stale)
    assert stale.decision.status == "incomplete"
    assert stale.checks["artifact_integrity"] == "incomplete"
    assert any("checkpoint-directory" in item for item in stale.errors)
    assert not watcher.state_path.exists()

    fresh = watcher.poll()
    assert fresh is not None and fresh.id != stale.id
    assert fresh.decision.action == "continue"
    assert len([item for item in fresh.artifacts if item.kind == "checkpoint_tensors"]) == 2
    assert watcher.poll() is None


def test_missing_checkpoint_folder_produces_saved_hold_after_success(tmp_path: Path, torch):
    monitor, directory = make_monitor(tmp_path, torch)
    watcher = CheckpointMonitorWatcher(monitor, stable_for=0)
    first = watcher.poll()
    (directory / "model_epoch_1.pt").unlink()
    directory.rmdir()
    report = watcher.poll()
    assert_saved_hold(monitor, report)
    assert report.id != first.id
    assert report.decision.status == "incomplete"
    assert any(
        "folder" in error.casefold() or "directory" in error.casefold() for error in report.errors
    )


def test_new_checkpoint_with_invalid_data_persists_hold(tmp_path: Path, torch):
    data_path = tmp_path / "train.jsonl"
    data_path.write_text('{"text":"clean training example"}\n')
    source = DataSource(name="training", path=data_path, split="train", text_fields=["text"])
    monitor, directory = make_monitor(tmp_path, torch, data=[source])
    watcher = CheckpointMonitorWatcher(monitor, stable_for=0)
    first = watcher.poll()
    assert first.decision.action == "continue"
    torch.save({"weight": torch.tensor([2.0, 0.0])}, directory / "model_epoch_2.pt")
    data_path.write_text("invalid JSONL\n")
    report = watcher.poll()
    assert_saved_hold(monitor, report)
    assert report.id != first.id
    assert any(item.code == "malformed_json" for item in report.findings)


def test_new_corrupt_checkpoint_persists_incomplete_hold_and_is_not_marked_processed(
    tmp_path: Path, torch
):
    monitor, directory = make_monitor(tmp_path, torch)
    watcher = CheckpointMonitorWatcher(monitor, stable_for=0)
    first = watcher.poll()
    saved_state = json.loads(watcher.state_path.read_text())
    (directory / "model_epoch_2.pt").write_bytes(b"not a supported checkpoint")
    report = watcher.poll()
    assert_saved_hold(monitor, report)
    assert report.id != first.id
    assert report.decision.status == "incomplete"
    assert report.checks["checkpoints"] == "incomplete"
    assert json.loads(watcher.state_path.read_text()) == saved_state
