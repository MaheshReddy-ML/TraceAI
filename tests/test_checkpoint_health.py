import hashlib
import math
from pathlib import Path

import pytest

from traceai import checkpoint_health
from traceai.checkpoint_health import audit_checkpoints
from traceai.health import _ArtifactError


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


class UnknownCheckpointObject:
    """A deliberately unsupported pickle global; loading must never opt out of safety."""


def test_state_dict_wrappers_epoch_order_and_best_model_exclusion(tmp_path: Path, torch):
    for filename, value in (
        ("model_epoch_10.pt", 4.0),
        ("different_epoch_2.pth", 2.0),
        ("model_epoch_1.pt", 1.0),
        ("best_model.pt", 100.0),
    ):
        state = {"weight": torch.tensor([value, 0.0]), "bias": torch.tensor([0.0])}
        torch.save({"model_state_dict": state, "epoch": value}, tmp_path / filename)
    result = audit_checkpoints(tmp_path)
    assert result.errors == []
    epochs = [item.summary["epoch"] for item in result.artifacts]
    assert epochs == [1, 2, 10, None]
    first = result.artifacts[0]
    assert first.summary["tensor_count"] == 2
    assert first.summary["numel"] == 3
    assert first.summary["dtype_counts"] == {"float32": 2}
    assert first.summary["zero_fraction"] == pytest.approx(2 / 3)
    assert first.summary["finite_l2_norm"] == 1
    assert first.summary["tensors"]["weight"]["shape"] == [2]
    assert first.sha256 == hashlib.sha256(Path(first.path).read_bytes()).hexdigest()
    assert first.summary["bytes_scanned"] == Path(first.path).stat().st_size
    drift = [item for item in result.findings if item.code == "checkpoint_weight_drift"]
    assert len(drift) == 2
    assert all(item.severity == "info" for item in drift)
    assert [(item.metrics["from_epoch"], item.metrics["to_epoch"]) for item in drift] == [
        (1, 2),
        (2, 10),
    ]
    assert [item.metrics["relative_l2_drift"] for item in drift] == [1, 1]


def test_nonfinite_tensor_is_critical_and_raw_values_are_absent(tmp_path: Path, torch):
    torch.save(
        {"weight": torch.tensor([math.nan, math.inf, 0.0, 3.0])}, tmp_path / "model_epoch_1.pt"
    )
    result = audit_checkpoints(tmp_path)
    assert result.errors == []
    artifact = result.artifacts[0]
    assert artifact.summary["nonfinite_count"] == 2
    assert artifact.summary["finite_l2_norm"] == 3
    assert artifact.summary["tensors"]["weight"]["nonfinite_count"] == 2
    assert any(
        item.code == "nonfinite_checkpoint_tensor" and item.severity == "critical"
        for item in result.findings
    )
    encoded = result.model_dump_json()
    assert '"NaN"' not in encoded and '"Infinity"' not in encoded
    assert "tensor([" not in encoded


def test_structural_checkpoint_change_is_advisory_warning(tmp_path: Path, torch):
    torch.save({"weight": torch.ones(2), "old": torch.zeros(1)}, tmp_path / "model_epoch_1.pt")
    torch.save({"weight": torch.ones(3), "new": torch.zeros(1)}, tmp_path / "model_epoch_2.pt")
    result = audit_checkpoints(tmp_path)
    assert result.errors == []
    changed = next(item for item in result.findings if item.code == "checkpoint_structure_changed")
    assert changed.severity == "warning"
    assert changed.metrics == {
        "missing_count": 1,
        "added_count": 1,
        "changed_count": 1,
        "missing": ["old"],
        "added": ["new"],
        "changed": ["weight"],
    }
    assert not any(item.code == "checkpoint_weight_drift" for item in result.findings)


def test_training_stats_are_numeric_metrics_with_loss_ratio_warning(tmp_path: Path, torch):
    torch.save({"loss_history": [8.0, 4.0, 1.0, 3.0]}, tmp_path / "training_stats.pt")
    result = audit_checkpoints(tmp_path, max_loss_ratio=2.0)
    assert result.errors == []
    artifact = result.artifacts[0]
    assert artifact.kind == "training_metrics"
    assert artifact.summary["loss_history"] == [8, 4, 1, 3]
    assert artifact.summary["metrics"]["loss"] == {
        "first": 8,
        "latest": 3,
        "min": 1,
        "max": 8,
        "count": 4,
    }
    assert "tensors" not in artifact.summary
    assert any(
        item.code == "recorded_loss_increase" and item.severity == "warning"
        for item in result.findings
    )


def test_nonfinite_training_metadata_is_critical(tmp_path: Path, torch):
    torch.save({"loss_history": [4.0, math.nan]}, tmp_path / "training_stats.pt")
    result = audit_checkpoints(tmp_path)
    assert result.errors == []
    assert result.artifacts[0].summary["loss_history"] == [4, "nonfinite"]
    assert any(
        item.code == "nonfinite_training_metadata" and item.severity == "critical"
        for item in result.findings
    )


def test_missing_optional_adapter_keeps_stable_full_hash_and_reports_incomplete(
    tmp_path: Path, monkeypatch
):
    path = tmp_path / "model_epoch_1.pt"
    path.write_bytes(b"fixture checkpoint bytes")

    def missing(name):
        raise _ArtifactError("adapter_unavailable", "Install traceai-local[checkpoints]")

    monkeypatch.setattr(checkpoint_health, "_adapter", missing)
    result = audit_checkpoints(tmp_path)
    assert result.errors and "traceai-local[checkpoints]" in result.errors[0]
    artifact = result.artifacts[0]
    assert artifact.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert artifact.summary["complete"] is False
    assert artifact.summary["bytes_scanned"] == path.stat().st_size


def test_unknown_pickle_global_never_uses_unsafe_fallback(tmp_path: Path, monkeypatch, torch):
    torch.save({"object": UnknownCheckpointObject()}, tmp_path / "model_epoch_1.pt")
    original = torch.load
    calls = []

    def observed(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "load", observed)
    result = audit_checkpoints(tmp_path)
    assert result.errors
    assert calls == [{"weights_only": True, "map_location": "cpu"}]
    assert "unsafe pickle fallback" in result.errors[0]
    assert result.artifacts[0].summary["complete"] is False


def test_changed_checkpoint_discards_hash_and_unverified_statistics(
    tmp_path: Path, monkeypatch, torch
):
    path = tmp_path / "model_epoch_1.pt"
    torch.save({"weight": torch.ones(2)}, path)
    original = checkpoint_health._load

    def changed(*args, **kwargs):
        loaded = original(*args, **kwargs)
        torch.save({"weight": torch.zeros(2)}, path)
        return loaded

    monkeypatch.setattr(checkpoint_health, "_load", changed)
    result = audit_checkpoints(tmp_path)
    assert result.errors
    assert result.artifacts[0].sha256 is None
    assert result.artifacts[0].summary == {"complete": False, "epoch": 1}
    assert not any(item.code == "checkpoint_weight_drift" for item in result.findings)


def test_scan_and_tensor_limits_are_explicit(tmp_path: Path, monkeypatch, torch):
    path = tmp_path / "model_epoch_1.pt"
    torch.save({"weight": torch.ones(3)}, path)
    too_large = audit_checkpoints(tmp_path, max_checkpoint_bytes=1)
    assert too_large.errors and too_large.artifacts[0].sha256 is None
    monkeypatch.setattr(checkpoint_health, "_MAX_NUMEL", 2)
    too_many = audit_checkpoints(tmp_path)
    assert too_many.errors and "inspection limit" in too_many.errors[0]
    assert too_many.artifacts[0].sha256
    assert too_many.artifacts[0].summary["complete"] is False


def test_external_symlink_artifacts_are_refused(tmp_path: Path):
    root = tmp_path / "checkpoints"
    root.mkdir()
    external = tmp_path / "external.pt"
    external.write_bytes(b"external")
    (root / "model_epoch_1.pt").symlink_to(external)
    result = audit_checkpoints(root)
    assert result.errors
    assert result.artifacts[0].sha256 is None
    assert "Symlink" in result.errors[0]


def test_safetensors_are_hashed_and_inspected(tmp_path: Path, torch):
    safetensors = pytest.importorskip("safetensors.torch")
    path = tmp_path / "model_epoch_1.safetensors"
    safetensors.save_file({"weight": torch.tensor([0.0, 4.0])}, str(path))
    result = audit_checkpoints(tmp_path)
    assert result.errors == []
    assert result.artifacts[0].summary["finite_l2_norm"] == 4
    assert result.artifacts[0].sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def test_empty_or_missing_checkpoint_directory_is_incomplete(tmp_path: Path):
    assert audit_checkpoints(tmp_path).errors
    assert audit_checkpoints(tmp_path / "missing").errors


def test_nested_checkpoint_layout_is_explicitly_incomplete(tmp_path: Path, torch):
    torch.save({"weight": torch.ones(1)}, tmp_path / "model_epoch_1.pt")
    nested = tmp_path / "later"
    nested.mkdir()
    torch.save({"weight": torch.tensor([math.nan])}, nested / "model_epoch_2.pt")
    result = audit_checkpoints(tmp_path)
    assert result.errors
    assert "choose direct checkpoint folder" in result.errors[0]
    assert result.artifacts == []


def test_hidden_runtime_folders_do_not_expand_checkpoint_scope(tmp_path: Path, torch):
    torch.save({"weight": torch.ones(1)}, tmp_path / "model_epoch_1.pt")
    hidden = tmp_path / ".traceai"
    hidden.mkdir()
    (hidden / "cached.pt").write_bytes(b"unrelated runtime artifact")
    result = audit_checkpoints(tmp_path)
    assert result.errors == []
    assert len(result.artifacts) == 1
