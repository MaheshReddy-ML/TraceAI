import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from traceai import health
from traceai.health import DataSource, audit_data, audit_training, verify_artifact
from traceai.monitoring_types import ArtifactRecord


def write_jsonl(path: Path, rows: list[object]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def source(path: Path, split="train", **kwargs) -> DataSource:
    return DataSource(name=path.stem, path=path, split=split, **kwargs)


def codes(result) -> set[str]:
    return {finding.code for finding in result.findings}


def state(path: Path, entries: list[object]) -> Path:
    path.mkdir()
    (path / "trainer_state.json").write_text(json.dumps({"log_history": entries}))
    return path


def test_dataset_audit_hashes_complete_file_and_canonical_duplicates(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text('{"label":1,"text":"private-sample"}\n{"text":"private-sample","label":1}\n')
    result = audit_data([source(path, text_fields=["text"], label_field="label")])
    assert not result.errors
    assert codes(result) == {"duplicate_rows", "duplicate_text"}
    assert all(finding.severity == "warning" for finding in result.findings)
    artifact = result.artifacts[0]
    assert artifact.path == str(path)
    assert artifact.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert artifact.summary["rows"] == artifact.summary["valid_rows"] == 2
    assert artifact.summary["complete"] is True
    assert all(finding.evidence_ids == [artifact.id] for finding in result.findings)
    assert "private-sample" not in result.model_dump_json()


def test_leakage_uses_normalized_text_and_preserves_only_row_references(tmp_path):
    train = write_jsonl(tmp_path / "train.jsonl", [{"text": "Ｓｅｃｒｅｔ   QUESTION"}])
    evaluation = write_jsonl(tmp_path / "eval.jsonl", [{"prompt": "secret question"}])
    result = audit_data([source(train), source(evaluation, "evaluation")])
    assert codes(result) == {"train_evaluation_overlap"}
    finding = result.findings[0]
    assert finding.severity == "critical"
    assert finding.evidence_ids == ["data-1", "data-2"]
    assert finding.metrics["unique_text_count"] == 1
    assert finding.metrics["examples"][0] == {
        "train": [{"artifact_id": "data-1", "row": 1}],
        "evaluation": [{"artifact_id": "data-2", "row": 1}],
    }
    assert "secret question" not in result.model_dump_json().lower()


def test_configured_multifield_text_and_label_conflicts(tmp_path):
    path = write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"input": "Example", "context": "same", "label": 0},
            {"input": "example", "context": "same", "label": 1},
            {"input": "Example", "context": "different", "label": 0},
        ],
    )
    result = audit_data([source(path, text_fields=["input", "context"], label_field="label")])
    assert codes(result) == {"duplicate_text", "conflicting_labels"}
    conflict = next(item for item in result.findings if item.code == "conflicting_labels")
    assert conflict.metrics == {"count": 1, "examples": [{"row": 2, "first_row": 1}]}


def test_dataset_errors_are_critical_without_copying_record_values(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_bytes(
        b'{"text":"PRIVATE","label":1}\n'
        b"not json secret\n"
        b"[]\n"
        b'{"label":1}\n'
        b'{"text":" ","label":1}\n'
        b'{"text":42,"label":1}\n'
        b'{"text":"x","label":NaN}\n'
        b'{"text":"x","label":1e9999}\n'
        b"\xff\n"
    )
    result = audit_data([source(path, text_fields=["text"], label_field="label")])
    assert {
        "malformed_json",
        "invalid_row_type",
        "missing_field",
        "empty_field",
        "invalid_text_type",
        "nonfinite_value",
        "invalid_encoding",
    } <= codes(result)
    assert all(item.severity == "critical" for item in result.findings)
    assert result.artifacts[0].summary["valid_rows"] == 1
    assert result.artifacts[0].sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    serialized = result.model_dump_json()
    assert "PRIVATE" not in serialized
    assert "not json secret" not in serialized


@pytest.mark.parametrize("empty", [None, "", "  ", [], {}])
def test_empty_required_values(tmp_path, empty):
    path = write_jsonl(tmp_path / "train.jsonl", [{"value": empty}])
    assert "empty_field" in codes(audit_data([source(path, required_fields=["value"])]))


def test_zero_false_are_valid_required_values_and_empty_dataset_is_critical(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", [{"value": 0}, {"value": False}])
    result = audit_data([source(path, required_fields=["value"])])
    assert not result.findings
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    assert "empty_dataset" in codes(audit_data([source(empty)]))


@pytest.mark.parametrize("limits", [{"max_rows": 1}, {"max_bytes": 1}, {"max_line_bytes": 5}])
def test_incomplete_scans_are_errors_with_no_digest(tmp_path, limits):
    path = write_jsonl(tmp_path / "train.jsonl", [{"text": "first"}, {"text": "second"}])
    result = audit_data([source(path, **limits)])
    assert result.errors
    assert "scan_limit" in codes(result)
    assert result.artifacts[0].sha256 is None
    assert result.artifacts[0].summary["complete"] is False


def test_exact_row_byte_and_line_limits_complete_successfully(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", [{"text": "one"}])
    size = path.stat().st_size
    result = audit_data([source(path, max_rows=1, max_bytes=size, max_line_bytes=size)])
    assert not result.errors
    assert result.artifacts[0].summary["complete"] is True


def test_missing_unsupported_and_symlink_data_are_explicit_errors(tmp_path):
    missing = audit_data([source(tmp_path / "missing.jsonl")])
    assert missing.errors and "artifact_unreadable" in codes(missing)
    other = tmp_path / "train.csv"
    other.write_text("text\nhello\n")
    assert "unsupported_format" in codes(audit_data([source(other)]))
    real = write_jsonl(tmp_path / "real.jsonl", [{"text": "hello"}])
    link = tmp_path / "link.jsonl"
    link.symlink_to(real)
    assert "unsafe_artifact" in codes(audit_data([source(link)]))
    parent = tmp_path / "linked-directory"
    parent.symlink_to(tmp_path, target_is_directory=True)
    assert "unsafe_artifact" in codes(audit_data([source(parent / "real.jsonl")]))


def test_data_mutation_during_scan_invalidates_digest(tmp_path, monkeypatch):
    path = write_jsonl(tmp_path / "train.jsonl", [{"text": "one"}])
    normalize = health._normalized_text

    def mutate(values):
        with path.open("ab") as handle:
            handle.write(b" \n")
        return normalize(values)

    monkeypatch.setattr(health, "_normalized_text", mutate)
    result = audit_data([source(path)])
    assert result.errors
    assert "artifact_changed" in codes(result)
    assert result.artifacts[0].sha256 is None


def test_schema_rejects_invalid_source_limits_and_fields(tmp_path):
    for kwargs in (
        {"max_rows": 0},
        {"text_fields": ["text", "text"]},
        {"required_fields": [""]},
        {"label_field": " "},
    ):
        with pytest.raises(ValidationError):
            source(tmp_path / "train.jsonl", **kwargs)


def test_verify_artifact_rechecks_contents_size_and_presence(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", [{"text": "one"}])
    artifact = audit_data([source(path)]).artifacts[0]
    assert verify_artifact(artifact)
    path.write_bytes(path.read_bytes().replace(b"one", b"two"))
    assert not verify_artifact(artifact)
    path.write_bytes(b"larger replacement than the original file")
    assert not verify_artifact(artifact)
    path.unlink()
    assert not verify_artifact(artifact)


def test_verify_artifact_refuses_identical_symlink_replacement(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", [{"text": "one"}])
    artifact = audit_data([source(path)]).artifacts[0]
    replacement = tmp_path / "identical.jsonl"
    path.rename(replacement)
    path.symlink_to(replacement)
    assert not verify_artifact(artifact)


def test_verify_artifact_empty_file_and_size_fallback(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_bytes(b"")
    artifact = audit_data([source(path)]).artifacts[0]
    assert artifact.summary["bytes_scanned"] == 0
    assert verify_artifact(artifact)
    without_size = ArtifactRecord(
        id="plain", kind="jsonl", path=str(path), sha256=hashlib.sha256(b"").hexdigest()
    )
    assert verify_artifact(without_size)
    assert not verify_artifact(without_size.model_copy(update={"sha256": None}))


def test_verify_artifact_mutation_during_recheck_fails(tmp_path, monkeypatch):
    path = write_jsonl(tmp_path / "train.jsonl", [{"text": "one"}])
    artifact = audit_data([source(path)]).artifacts[0]
    verify = health._verify_stable

    def mutate_then_verify(path, handle, before):
        path.write_text('{"text":"two"}\n')
        return verify(path, handle, before)

    monkeypatch.setattr(health, "_verify_stable", mutate_then_verify)
    assert not verify_artifact(artifact)


def test_training_records_metrics_and_hashes_actual_state_file(tmp_path):
    checkpoint = state(
        tmp_path / "checkpoint-10",
        [
            {"step": 1, "loss": 2.5, "learning_rate": 0.01, "grad_norm": 2.0},
            {"step": 2, "loss": 1.5, "eval_loss": 2.0},
            {"step": 3, "loss": 1.0, "eval_loss": 1.7},
        ],
    )
    result = audit_training([checkpoint])
    assert not result.errors and not result.findings
    artifact = result.artifacts[0]
    actual = checkpoint / "trainer_state.json"
    assert artifact.path == str(actual)
    assert artifact.sha256 == hashlib.sha256(actual.read_bytes()).hexdigest()
    assert artifact.summary["metrics"]["loss"] == {
        "first": 2.5,
        "latest": 1.0,
        "min": 1.0,
        "max": 2.5,
        "count": 3,
    }
    assert "weight tensors" in result.limitations[0]


def test_training_detects_divergence_first_and_previous_baselines(tmp_path):
    checkpoint = state(
        tmp_path / "checkpoint-10",
        [
            {"step": 1, "eval_loss": 1.0},
            {"step": 2, "eval_loss": 0.1},
            {"step": 3, "eval_loss": 0.4, "grad_norm": 101.0},
            {"step": 4, "eval_loss": 3.0},
        ],
    )
    result = audit_training([checkpoint])
    assert codes(result) == {"evaluation_loss_increase", "gradient_explosion"}
    finding = next(item for item in result.findings if item.code == "evaluation_loss_increase")
    assert finding.metrics["count"] == 2
    assert finding.metrics["examples"][0]["previous_ratio"] == 4.0
    assert finding.metrics["examples"][1]["first_ratio"] == 3.0
    assert all(item.evidence_ids == ["training-1"] for item in result.findings)


def test_training_rejects_nonfinite_negative_and_nonnumeric_metrics(tmp_path):
    checkpoint = state(
        tmp_path / "checkpoint-10",
        [
            {"loss": float("nan"), "learning_rate": -0.1},
            {"eval_loss": float("inf"), "grad_norm": -1},
            {"loss": -1, "learning_rate": "small", "eval_loss": True},
            "invalid entry",
        ],
    )
    result = audit_training([checkpoint])
    assert codes(result) == {
        "nonfinite_value",
        "negative_metric",
        "invalid_metric",
        "invalid_history_entry",
    }
    # All persisted numbers and ratio evidence are finite JSON values.
    json.loads(result.model_dump_json(), parse_constant=lambda value: pytest.fail(value))


@pytest.mark.parametrize(
    "contents", ["not json", "[]", "{}", '{"log_history":{}}', '{"log_history":[']
)
def test_malformed_training_state_has_critical_findings(tmp_path, contents):
    path = tmp_path / "trainer_state.json"
    path.write_text(contents)
    result = audit_training([path])
    assert result.findings and all(item.severity == "critical" for item in result.findings)
    assert result.artifacts[0].sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def test_requested_missing_oversize_and_symlink_training_state_fail(tmp_path, monkeypatch):
    missing = audit_training([tmp_path / "checkpoint-missing"])
    assert missing.errors and "artifact_unreadable" in codes(missing)
    checkpoint = state(tmp_path / "checkpoint-10", [{"loss": 1}])
    link = tmp_path / "checkpoint-link"
    link.symlink_to(checkpoint, target_is_directory=True)
    assert "unsafe_artifact" in codes(audit_training([link]))
    monkeypatch.setattr(health, "_TRAINER_MAX_BYTES", 5)
    limited = audit_training([checkpoint])
    assert limited.errors and "scan_limit" in codes(limited)
    assert limited.artifacts[0].sha256 is None


def test_training_history_limit_and_empty_metrics_are_errors(tmp_path, monkeypatch):
    checkpoint = state(tmp_path / "checkpoint-10", [{"loss": 1}, {"loss": 2}])
    monkeypatch.setattr(health, "_TRAINER_MAX_HISTORY", 1)
    result = audit_training([checkpoint])
    assert result.errors and "scan_limit" in codes(result)
    assert result.artifacts[0].summary["complete"] is False
    empty = state(tmp_path / "checkpoint-empty", [])
    empty_result = audit_training([empty])
    assert "No supported finite scalar" in empty_result.errors[-1]
    assert "missing_training_metrics" in codes(empty_result)


@pytest.mark.parametrize("entries", [[{"step": 1}], [{"loss": float("nan")}], ["invalid"]])
def test_requested_state_without_supported_finite_scalar_metrics_is_incomplete(tmp_path, entries):
    checkpoint = state(tmp_path / "checkpoint-10", entries)
    result = audit_training([checkpoint])
    assert result.errors
    assert "missing_training_metrics" in codes(result)
    assert result.artifacts[0].summary["metrics"] == {}
    assert (
        result.artifacts[0].sha256
        == hashlib.sha256((checkpoint / "trainer_state.json").read_bytes()).hexdigest()
    )


def test_extreme_finite_loss_ratios_remain_json_serializable(tmp_path):
    checkpoint = state(tmp_path / "checkpoint-10", [{"eval_loss": 1e-308}, {"eval_loss": 1e308}])
    result = audit_training([checkpoint])
    finding = next(item for item in result.findings if item.code == "evaluation_loss_increase")
    assert finding.metrics["examples"][0]["first_ratio"] == "exceeds_float_range"
    json.loads(result.model_dump_json(), parse_constant=lambda value: pytest.fail(value))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_loss_ratio": 1},
        {"max_loss_ratio": float("nan")},
        {"max_grad_norm": 0},
        {"max_grad_norm": float("inf")},
    ],
)
def test_invalid_training_thresholds_rejected(kwargs):
    with pytest.raises(ValueError):
        audit_training([], **kwargs)
