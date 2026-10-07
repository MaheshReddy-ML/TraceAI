"""Bounded, local artifact checks for dataset and training health.

These checks inspect JSONL records and trainer metadata, never checkpoint tensors.
Raw dataset text is not copied into findings. Symlinks and nonregular files are
refused, and an artifact digest is published only after a complete, stable read.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import unicodedata
from pathlib import Path
from typing import Any, BinaryIO, Literal

from pydantic import Field, field_validator

from traceai.monitoring_types import ArtifactRecord, AuditResult, Finding
from traceai.schemas import StrictModel

_EXAMPLE_LIMIT = 10
_TRAINER_MAX_BYTES = 16 * 1024 * 1024
_TRAINER_MAX_HISTORY = 100_000
_COMMON_TEXT_FIELDS = ("text", "prompt", "question", "input", "instruction", "content")


class DataSource(StrictModel):
    name: str = Field(min_length=1, max_length=150)
    path: Path
    split: Literal["train", "evaluation"]
    required_fields: list[str] = Field(default_factory=list)
    text_fields: list[str] = Field(default_factory=list)
    label_field: str | None = None
    max_rows: int = Field(default=100_000, ge=1, le=10_000_000)
    max_bytes: int = Field(default=64 * 1024 * 1024, ge=1, le=1024 * 1024 * 1024)
    max_line_bytes: int = Field(default=1024 * 1024, ge=1, le=16 * 1024 * 1024)

    @field_validator("required_fields", "text_fields")
    @classmethod
    def unique_fields(cls, value: list[str]) -> list[str]:
        if any(not field.strip() for field in value) or len(set(value)) != len(value):
            raise ValueError("field names must be nonempty and unique")
        return value

    @field_validator("label_field")
    @classmethod
    def nonempty_label(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("label_field must be nonempty")
        return value


class _ArtifactError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _snapshot(value: os.stat_result) -> tuple[int, ...]:
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def _no_symlinks(path: Path) -> None:
    for component in reversed((path, *path.parents)):
        if component.is_symlink():
            raise _ArtifactError("unsafe_artifact", "Symlink artifacts and parents are refused")


def _open_local(path: Path, max_bytes: int) -> tuple[BinaryIO, tuple[int, ...]]:
    _no_symlinks(path)
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise _ArtifactError("unsafe_artifact", "Artifact must be a regular local file")
    if before.st_size > max_bytes:
        raise _ArtifactError("scan_limit", f"Artifact exceeds the {max_bytes}-byte scan limit")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or _snapshot(opened) != _snapshot(before):
            raise _ArtifactError("artifact_changed", "Artifact changed while it was being opened")
        handle = os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise
    return handle, _snapshot(opened)


def _verify_stable(path: Path, handle: BinaryIO, before: tuple[int, ...]) -> None:
    _no_symlinks(path)
    if _snapshot(os.fstat(handle.fileno())) != before or _snapshot(path.lstat()) != before:
        raise _ArtifactError("artifact_changed", "Artifact changed during the audit; rerun it")


def verify_artifact(artifact: ArtifactRecord) -> bool:
    """Recheck a previously hashed artifact without following symlinks.

    Reading is bounded by the recorded scan size, or 64 MiB for records without
    a valid size. Missing, unsafe, changed, or mismatched files return False.
    """
    if not artifact.sha256:
        return False
    recorded_size = artifact.summary.get("bytes_scanned")
    has_recorded_size = (
        isinstance(recorded_size, int)
        and not isinstance(recorded_size, bool)
        and recorded_size >= 0
    )
    limit = recorded_size if has_recorded_size else 64 * 1024 * 1024
    path = Path(artifact.path).expanduser().absolute()
    digest = hashlib.sha256()
    total = 0
    try:
        handle, before = _open_local(path, limit)
        with handle:
            if has_recorded_size and before[2] != recorded_size:
                return False
            while True:
                chunk = handle.read(min(1024 * 1024, limit - total) + 1)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    return False
                digest.update(chunk)
            _verify_stable(path, handle, before)
        return digest.hexdigest() == artifact.sha256
    except (_ArtifactError, OSError, ValueError):
        return False


def _contains_nonfinite(value: Any) -> bool:
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, float) and not math.isfinite(item):
            return True
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return False


def _empty(value: Any) -> bool:
    return (
        value is None
        or (isinstance(value, str) and not value.strip())
        or value == []
        or value == {}
    )


def _canonical_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _normalized_text(values: list[str]) -> str:
    return _canonical_digest(
        [" ".join(unicodedata.normalize("NFKC", value).casefold().split()) for value in values]
    )


class _Findings:
    def __init__(self, artifact: ArtifactRecord, category: str):
        self.artifact = artifact
        self.category = category
        self.items: dict[str, Finding] = {}

    def add(
        self,
        code: str,
        summary: str,
        recommendation: str,
        *,
        severity: Literal["info", "warning", "critical"] = "critical",
        example: dict[str, Any] | None = None,
    ) -> None:
        if code not in self.items:
            self.items[code] = Finding(
                id=f"{self.artifact.id}-{code}",
                category=self.category,
                code=code,
                severity=severity,
                summary=summary,
                evidence_ids=[self.artifact.id],
                recommendation=recommendation,
                metrics={"count": 0, "examples": []},
            )
        finding = self.items[code]
        finding.metrics["count"] += 1
        if example is not None and len(finding.metrics["examples"]) < _EXAMPLE_LIMIT:
            finding.metrics["examples"].append(example)


def _read_failure(result: AuditResult, findings: _Findings, exc: Exception) -> None:
    code = exc.code if isinstance(exc, _ArtifactError) else "artifact_unreadable"
    # OS error text identifies paths but no file contents are included.
    message = (
        str(exc)
        if isinstance(exc, _ArtifactError)
        else f"Cannot read artifact: {type(exc).__name__}"
    )
    result.errors.append(f"{findings.artifact.id}: {message}")
    findings.add(code, message, "Fix the artifact or scan limits, then rerun the complete audit.")
    findings.artifact.sha256 = None
    findings.artifact.summary["complete"] = False


def audit_data(sources: list[DataSource]) -> AuditResult:
    """Audit declared JSONL sources, comparing normalized configured text across splits.

    With no text_fields, the first conventional text field on the first parsed
    object is used. Configure fields explicitly for multi-field records. Exact
    overlap is computed after Unicode NFKC, case folding, and whitespace collapse;
    it does not establish semantic or near-duplicate leakage.
    """
    result = AuditResult(
        limitations=[
            (
                "Dataset checks cover declared JSONL sources only; exact normalized text overlap "
                "does not detect semantic leakage or establish dataset quality."
            )
        ]
    )
    text_origins: dict[str, dict[str, dict[str, int]]] = {"train": {}, "evaluation": {}}
    for index, source in enumerate(sources, start=1):
        path = source.path.expanduser().absolute()
        artifact = ArtifactRecord(
            id=f"data-{index}",
            kind="dataset_jsonl",
            path=str(path),
            summary={
                "name": source.name,
                "split": source.split,
                "rows": 0,
                "parsed_rows": 0,
                "valid_rows": 0,
                "bytes_scanned": 0,
                "complete": False,
            },
        )
        result.artifacts.append(artifact)
        findings = _Findings(artifact, "data_integrity")
        row_digests: dict[str, int] = {}
        text_digests: dict[str, int] = {}
        label_digests: dict[str, tuple[str, int]] = {}
        effective_text_fields = list(source.text_fields)
        inferred = False
        digest = hashlib.sha256()
        try:
            if path.suffix.lower() != ".jsonl":
                raise _ArtifactError("unsupported_format", "Dataset must be a JSONL file")
            handle, before = _open_local(path, source.max_bytes)
            with handle:
                while True:
                    remaining = source.max_bytes - artifact.summary["bytes_scanned"]
                    if artifact.summary["rows"] >= source.max_rows:
                        if handle.read(1):
                            raise _ArtifactError(
                                "scan_limit",
                                f"Dataset exceeds the {source.max_rows}-row scan limit",
                            )
                        break
                    raw = handle.readline(min(source.max_line_bytes, remaining) + 1)
                    if not raw:
                        break
                    if len(raw) > remaining:
                        raise _ArtifactError(
                            "scan_limit", "Dataset grew beyond its byte scan limit"
                        )
                    if len(raw) > source.max_line_bytes:
                        raise _ArtifactError(
                            "scan_limit", "JSONL record exceeds its line byte scan limit"
                        )
                    digest.update(raw)
                    artifact.summary["bytes_scanned"] += len(raw)
                    artifact.summary["rows"] += 1
                    row_number = artifact.summary["rows"]
                    example = {"row": row_number}
                    try:
                        row = json.loads(raw.decode("utf-8"))
                    except UnicodeDecodeError:
                        findings.add(
                            "invalid_encoding",
                            "Dataset contains invalid UTF-8",
                            "Re-encode the source as UTF-8.",
                            example=example,
                        )
                        continue
                    except (json.JSONDecodeError, RecursionError, ValueError):
                        findings.add(
                            "malformed_json",
                            "Dataset contains malformed JSON records",
                            "Repair invalid records before training.",
                            example=example,
                        )
                        continue
                    if not isinstance(row, dict):
                        findings.add(
                            "invalid_row_type",
                            "JSONL records must be JSON objects",
                            "Store one object per line.",
                            example=example,
                        )
                        continue
                    artifact.summary["parsed_rows"] += 1
                    if _contains_nonfinite(row):
                        findings.add(
                            "nonfinite_value",
                            "Dataset contains nonfinite numeric values",
                            "Remove NaN and infinity values before training.",
                            example=example,
                        )
                        continue
                    if not source.text_fields and not inferred:
                        effective_text_fields = next(
                            ([field] for field in _COMMON_TEXT_FIELDS if field in row), []
                        )
                        inferred = True
                    valid = True
                    fields = list(
                        dict.fromkeys(
                            [
                                *source.required_fields,
                                *effective_text_fields,
                                *([source.label_field] if source.label_field else []),
                            ]
                        )
                    )
                    for field in fields:
                        if field not in row:
                            findings.add(
                                "missing_field",
                                "Dataset records are missing configured fields",
                                "Populate all configured fields or correct the source schema.",
                                example={**example, "field": field},
                            )
                            valid = False
                        elif _empty(row[field]):
                            findings.add(
                                "empty_field",
                                "Dataset records contain empty configured fields",
                                "Remove or populate empty records before training.",
                                example={**example, "field": field},
                            )
                            valid = False
                        elif field in effective_text_fields and not isinstance(row[field], str):
                            findings.add(
                                "invalid_text_type",
                                "Configured text fields contain non-string values",
                                "Store configured text fields as strings.",
                                example={**example, "field": field},
                            )
                            valid = False
                    artifact.summary["valid_rows"] += int(valid)
                    try:
                        row_digest = _canonical_digest(row)
                    except (RecursionError, UnicodeEncodeError):
                        findings.add(
                            "malformed_json",
                            "Dataset contains records that cannot be canonicalized as UTF-8",
                            "Repair deeply nested or invalid Unicode records.",
                            example=example,
                        )
                        continue
                    if row_digest in row_digests:
                        findings.add(
                            "duplicate_rows",
                            "Dataset contains duplicate canonical records",
                            "Review duplicates for accidental oversampling.",
                            severity="warning",
                            example={"row": row_number, "first_row": row_digests[row_digest]},
                        )
                    else:
                        row_digests[row_digest] = row_number
                    if not effective_text_fields or any(
                        not isinstance(row.get(field), str) or not row[field].strip()
                        for field in effective_text_fields
                    ):
                        continue
                    try:
                        text_digest = _normalized_text(
                            [row[field] for field in effective_text_fields]
                        )
                    except UnicodeEncodeError:
                        continue  # Canonicalization already reports invalid Unicode above.
                    if text_digest in text_digests:
                        findings.add(
                            "duplicate_text",
                            "Dataset contains duplicate normalized text",
                            "Review duplicate inputs and their sampling weights.",
                            severity="warning",
                            example={"row": row_number, "first_row": text_digests[text_digest]},
                        )
                    else:
                        text_digests[text_digest] = row_number
                    text_origins[source.split].setdefault(text_digest, {}).setdefault(
                        artifact.id, row_number
                    )
                    if (
                        source.label_field
                        and source.label_field in row
                        and not _empty(row[source.label_field])
                    ):
                        label_digest = _canonical_digest(row[source.label_field])
                        previous = label_digests.get(text_digest)
                        if previous is not None and previous[0] != label_digest:
                            findings.add(
                                "conflicting_labels",
                                "Identical normalized text has conflicting labels",
                                "Resolve label conflicts before training.",
                                example={"row": row_number, "first_row": previous[1]},
                            )
                        else:
                            label_digests.setdefault(text_digest, (label_digest, row_number))
                _verify_stable(path, handle, before)
            artifact.sha256 = digest.hexdigest()
            artifact.summary["complete"] = True
            if artifact.summary["rows"] == 0:
                findings.add(
                    "empty_dataset",
                    "Dataset is empty",
                    "Provide a nonempty training or evaluation dataset.",
                )
        except (_ArtifactError, OSError) as exc:
            _read_failure(result, findings, exc)
        artifact.summary["text_fields"] = effective_text_fields
        artifact.summary["text_fields_inferred"] = bool(
            effective_text_fields and not source.text_fields
        )
        if not effective_text_fields:
            result.limitations.append(
                f"Text comparisons unavailable for {artifact.id}; configure text_fields."
            )
        result.findings.extend(findings.items.values())

    overlap = sorted(text_origins["train"].keys() & text_origins["evaluation"].keys())
    if overlap:
        evidence: set[str] = set()
        examples = []
        for text_digest in overlap:
            train = text_origins["train"][text_digest]
            evaluation = text_origins["evaluation"][text_digest]
            evidence.update(train)
            evidence.update(evaluation)
            if len(examples) < _EXAMPLE_LIMIT:
                examples.append(
                    {
                        "train": [
                            {"artifact_id": key, "row": value} for key, value in train.items()
                        ],
                        "evaluation": [
                            {"artifact_id": key, "row": value} for key, value in evaluation.items()
                        ],
                    }
                )
        result.findings.append(
            Finding(
                id="data-cross-split-overlap",
                category="data_integrity",
                code="train_evaluation_overlap",
                severity="critical",
                summary="Training and evaluation sources share exact normalized text",
                evidence_ids=sorted(evidence),
                recommendation="Remove evaluation leakage and rebuild the evaluation split before comparing model quality.",
                metrics={"unique_text_count": len(overlap), "examples": examples},
            )
        )
    return result


def audit_training(
    paths: list[Path], max_loss_ratio: float = 2.0, max_grad_norm: float = 100.0
) -> AuditResult:
    """Audit bounded trainer_state.json snapshots and their recorded scalar metrics."""
    if not math.isfinite(max_loss_ratio) or max_loss_ratio <= 1:
        raise ValueError("max_loss_ratio must be finite and greater than one")
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be finite and positive")
    result = AuditResult(
        limitations=[
            (
                "Training checks inspect recorded trainer_state.json scalar metadata only; "
                "they do not inspect weight tensors, infer model behavior, or prove training convergence."
            )
        ]
    )
    for index, supplied_path in enumerate(paths, start=1):
        path = Path(supplied_path).expanduser().absolute()
        if path.is_dir() or path.suffix.lower() != ".json":
            path = path / "trainer_state.json"
        artifact = ArtifactRecord(
            id=f"training-{index}",
            kind="trainer_state",
            path=str(path),
            summary={"complete": False},
        )
        result.artifacts.append(artifact)
        findings = _Findings(artifact, "training_health")
        try:
            handle, before = _open_local(path, _TRAINER_MAX_BYTES)
            with handle:
                raw = handle.read(_TRAINER_MAX_BYTES + 1)
                if len(raw) > _TRAINER_MAX_BYTES:
                    raise _ArtifactError(
                        "scan_limit", "Trainer state grew beyond its byte scan limit"
                    )
                _verify_stable(path, handle, before)
            artifact.sha256 = hashlib.sha256(raw).hexdigest()
            artifact.summary.update({"complete": True, "bytes_scanned": len(raw)})
            try:
                state = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError):
                findings.add(
                    "malformed_trainer_state",
                    "Trainer state is not valid UTF-8 JSON",
                    "Repair the trainer state and rerun the audit.",
                )
                continue
            if not isinstance(state, dict) or not isinstance(state.get("log_history"), list):
                findings.add(
                    "invalid_trainer_state",
                    "Trainer state must be an object with a log_history list",
                    "Provide a supported trainer_state.json snapshot.",
                )
                continue
            history = state["log_history"]
            if len(history) > _TRAINER_MAX_HISTORY:
                raise _ArtifactError(
                    "scan_limit", "Trainer state exceeds the log-history entry limit"
                )
            artifact.summary["log_history_count"] = len(history)
            if _contains_nonfinite(state):
                findings.add(
                    "nonfinite_value",
                    "Trainer state contains nonfinite numeric values",
                    "Stop this cycle and investigate NaN or infinity values.",
                )
            first: dict[str, float] = {}
            previous: dict[str, float] = {}
            scalar_summary: dict[str, dict[str, float | int]] = {}
            for position, entry in enumerate(history, start=1):
                if not isinstance(entry, dict):
                    findings.add(
                        "invalid_history_entry",
                        "Training log history contains non-object entries",
                        "Repair the trainer log history.",
                        example={"history_index": position},
                    )
                    continue
                for key in (
                    "loss",
                    "train_loss",
                    "eval_loss",
                    "learning_rate",
                    "lr",
                    "grad_norm",
                    "gradient_norm",
                ):
                    if key not in entry:
                        continue
                    value = entry[key]
                    example: dict[str, Any] = {"history_index": position, "metric": key}
                    if isinstance(entry.get("step"), (int, float)) and not isinstance(
                        entry["step"], bool
                    ):
                        try:
                            if math.isfinite(entry["step"]):
                                example["step"] = entry["step"]
                        except OverflowError:
                            pass
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        findings.add(
                            "invalid_metric",
                            "Training metrics contain nonnumeric values",
                            "Log finite numeric scalar metrics.",
                            example=example,
                        )
                        continue
                    try:
                        finite = math.isfinite(value)
                    except OverflowError:
                        finite = False
                    if not finite:
                        if not _contains_nonfinite(value):
                            findings.add(
                                "nonfinite_value",
                                "Training metric exceeds finite scalar range",
                                "Log finite numeric scalar metrics.",
                                example=example,
                            )
                        continue
                    value = float(value)
                    example["value"] = value
                    summary = scalar_summary.setdefault(
                        key,
                        {"first": value, "latest": value, "min": value, "max": value, "count": 0},
                    )
                    summary.update(
                        latest=value,
                        min=min(summary["min"], value),
                        max=max(summary["max"], value),
                        count=summary["count"] + 1,
                    )
                    if value < 0:
                        findings.add(
                            "negative_metric",
                            "Training metrics contain negative loss, rate, or gradient norm",
                            "Investigate invalid metric values before continuing training.",
                            example=example,
                        )
                        continue
                    if key in {"grad_norm", "gradient_norm"} and value > max_grad_norm:
                        findings.add(
                            "gradient_explosion",
                            "Recorded gradient norm exceeds the configured threshold",
                            "Inspect optimizer settings, learning rate, and gradient clipping.",
                            example={**example, "threshold": max_grad_norm},
                        )
                    if key == "eval_loss" and value > 0:
                        first.setdefault(key, value)
                        ratios = {"first_ratio": value / first[key]}
                        if key in previous:
                            ratios["previous_ratio"] = value / previous[key]
                        if any(ratio > max_loss_ratio for ratio in ratios.values()):
                            safe_ratios = {
                                name: ratio if math.isfinite(ratio) else "exceeds_float_range"
                                for name, ratio in ratios.items()
                            }
                            findings.add(
                                "evaluation_loss_increase",
                                "Evaluation loss increased beyond the configured ratio",
                                "Inspect data changes and checkpoint quality before the next cycle.",
                                example={**example, **safe_ratios, "threshold": max_loss_ratio},
                            )
                        previous[key] = value
            artifact.summary["metrics"] = scalar_summary
            if not scalar_summary:
                message = (
                    f"No supported finite scalar training metrics were available in {artifact.id}."
                )
                result.errors.append(message)
                findings.add(
                    "missing_training_metrics",
                    "The requested Trainer state has no supported finite scalar metrics",
                    "Record loss, evaluation loss, learning rate, or gradient norm before "
                    "requesting a training-health decision.",
                )
        except (_ArtifactError, OSError) as exc:
            _read_failure(result, findings, exc)
        finally:
            result.findings.extend(findings.items.values())
    return result
