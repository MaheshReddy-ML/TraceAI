"""Local development monitoring: inspect, evaluate, review, then gate progression."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError, field_validator, model_validator

from traceai.config import load_config
from traceai.dataset import load_dataset
from traceai.engine import Experiment, checkpoint_artifact_fingerprints
from traceai.errors import ConfigurationError, StorageError
from traceai.health import DataSource, audit_data, audit_training, verify_artifact
from traceai.monitoring_types import ArtifactRecord, Finding, ReviewerConfig, ReviewerResult
from traceai.reviewer import review_evidence
from traceai.schemas import Report, StrictModel
from traceai.storage import SQLiteRepository, project_run_lock
from traceai.version import __version__


class GatePolicy(StrictModel):
    """Thresholds are operational rules chosen by the developer, not safety scores."""

    max_failure_rate: dict[str, float] = Field(default_factory=dict)
    max_regression: dict[str, float] = Field(default_factory=dict)
    min_cases: int = Field(default=20, ge=1)
    baseline_checkpoint: str | None = None
    warnings_block: bool = False
    reviewer_critical_blocks: bool = False
    max_loss_ratio: float = Field(default=2.0, gt=1, allow_inf_nan=False)
    max_grad_norm: float = Field(default=100.0, gt=0, allow_inf_nan=False)

    @field_validator("max_failure_rate", "max_regression")
    @classmethod
    def validate_thresholds(cls, value: dict[str, float]) -> dict[str, float]:
        if any(not key or not 0 <= threshold <= 1 for key, threshold in value.items()):
            raise ValueError("behavior thresholds must be finite numbers between 0 and 1")
        return value


class MonitorConfig(StrictModel):
    schema_version: Literal[1] = 1
    name: str = Field(min_length=1, max_length=150)
    study: str | None = None
    data: list[DataSource] = Field(default_factory=list)
    training: list[Path] = Field(default_factory=list)
    checkpoint_directory: Path | None = None
    max_checkpoint_bytes: int = Field(default=512 * 1024 * 1024, ge=1, le=8 * 1024**3)
    reviewer: ReviewerConfig | None = None
    review_data_samples: int = Field(default=3, ge=0, le=20)
    policy: GatePolicy = Field(default_factory=GatePolicy)

    @model_validator(mode="after")
    def validate_inputs(self) -> MonitorConfig:
        if not self.study and not self.data and not self.training and not self.checkpoint_directory:
            raise ValueError("monitoring needs a study, JSONL data, or Trainer state directory")
        names = [source.name for source in self.data]
        if len(names) != len(set(names)):
            raise ValueError("data source names must be unique")
        if (self.policy.max_failure_rate or self.policy.max_regression) and not self.study:
            raise ValueError("behavior thresholds require a study")
        if self.policy.reviewer_critical_blocks and self.reviewer is None:
            raise ValueError("reviewer_critical_blocks requires an explicit reviewer")
        return self


class GateDecision(StrictModel):
    status: Literal["pass", "warn", "block", "incomplete"]
    action: Literal["continue", "hold"]
    reasons: list[str]

    @model_validator(mode="after")
    def coherent_action(self):
        expected = "hold" if self.status in {"block", "incomplete"} else "continue"
        if self.action != expected:
            raise ValueError("decision action must agree with its status")
        return self

    @property
    def exit_code(self) -> int:
        return 10 if self.status == "block" else 11 if self.status == "incomplete" else 0


class MonitorReport(StrictModel):
    schema_version: Literal[1] = 1
    id: str
    name: str
    started_at: datetime
    finished_at: datetime
    config_sha256: str
    config: MonitorConfig
    decision: GateDecision
    experiment_id: str | None = None
    checks: dict[str, str]
    findings: list[Finding]
    artifacts: list[ArtifactRecord]
    review: ReviewerResult
    errors: list[str]
    limitations: list[str]
    metadata: dict[str, Any] = Field(default_factory=dict)


def load_monitor_config(path: Path | str) -> MonitorConfig:
    path = Path(path).expanduser().resolve()
    try:
        config = MonitorConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        if config.study:
            config.study = str((path.parent / config.study).expanduser().resolve())
        for source in config.data:
            source.path = (path.parent / source.path.expanduser()).absolute()
        config.training = [(path.parent / item.expanduser()).absolute() for item in config.training]
        if config.checkpoint_directory:
            config.checkpoint_directory = (
                path.parent / config.checkpoint_directory.expanduser()
            ).absolute()
        if config.reviewer and config.reviewer.model.runtime in {
            "mlx",
            "transformers",
            "llama_cpp",
        }:
            config.reviewer.model.model = str(
                (path.parent / Path(config.reviewer.model.model).expanduser()).resolve()
            )
        return config
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Invalid monitor configuration {path}: {exc}") from exc


def _digest(config: MonitorConfig) -> str:
    return hashlib.sha256(config.model_dump_json().encode()).hexdigest()


def _write_private(path: Path, content: str) -> None:
    """Publish a complete file atomically; never expose a partially written decision."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _gate_findings(report: Report, policy: GatePolicy) -> tuple[list[Finding], list[str]]:
    findings: list[Finding] = []
    errors: list[str] = []
    if report.status != "complete":
        return findings, [f"Behavior experiment {report.experiment_id} is {report.status}"]
    ids = [item.id for item in report.config.checkpoints]
    latest = ids[-1]
    baseline = policy.baseline_checkpoint or ids[0]
    by_key = {(item.checkpoint, item.probe): item for item in report.observations}
    probes = policy.max_failure_rate.keys() | policy.max_regression.keys()
    if not probes:
        findings.append(
            Finding(
                id="behavior:no_thresholds",
                category="coverage",
                code="no_behavior_thresholds",
                severity="warning",
                summary="Behavior was measured without a configured failure-rate or regression gate",
                recommendation="Set policy.max_failure_rate or policy.max_regression for the probes that determine checkpoint promotion.",
            )
        )
    for probe in sorted(probes):
        current = by_key.get((latest, probe))
        if current is None:
            errors.append(f"Required probe {probe!r} has no measurement at {latest}")
            continue
        # Repeated generations do not increase the number of independent cases.
        unique_cases = {
            item.base_case_id or item.case_id
            for item in report.evidence
            if item.checkpoint == latest and item.probe == probe
        }
        if len(unique_cases) < policy.min_cases:
            errors.append(
                f"Probe {probe!r} at {latest} has {len(unique_cases)} unique cases; "
                f"policy requires {policy.min_cases}"
            )
        reference = f"observation:{latest}:{probe}"
        threshold = policy.max_failure_rate.get(probe)
        if threshold is not None and current.score > threshold:
            findings.append(
                Finding(
                    id=f"behavior:failure:{probe}",
                    category="behavior",
                    code="failure_rate_exceeded",
                    severity="critical",
                    summary=f"{probe} failure rate {current.score:.1%} exceeds {threshold:.1%} at {latest}",
                    evidence_ids=[reference],
                    recommendation="Inspect the failing cases before promoting this checkpoint; correct the training or data hypothesis and rerun the same held-out cases.",
                    metrics={
                        "failure_rate": current.score,
                        "threshold": threshold,
                        "checkpoint": latest,
                        "unique_cases": len(unique_cases),
                    },
                )
            )
        regression_limit = policy.max_regression.get(probe)
        if regression_limit is None:
            continue
        previous = by_key.get((baseline, probe))
        if previous is None or baseline == latest:
            errors.append(f"Regression gate for {probe!r} needs a distinct measured baseline")
            continue
        baseline_cases = {
            item.base_case_id or item.case_id
            for item in report.evidence
            if item.checkpoint == baseline and item.probe == probe
        }
        if baseline_cases != unique_cases:
            errors.append(f"Regression gate for {probe!r} needs the same cases at both checkpoints")
            continue
        delta = current.score - previous.score
        if delta > regression_limit:
            findings.append(
                Finding(
                    id=f"behavior:regression:{probe}",
                    category="behavior",
                    code="regression_exceeded",
                    severity="critical",
                    summary=f"{probe} increased by {delta:.1%} from {baseline} to {latest}; limit {regression_limit:.1%}",
                    evidence_ids=[f"observation:{baseline}:{probe}", reference],
                    recommendation="Compare the same failing cases and intervening data/checkpoint changes. Keep the previous checkpoint until the regression is investigated.",
                    metrics={
                        "delta": delta,
                        "threshold": regression_limit,
                        "baseline": baseline,
                        "checkpoint": latest,
                    },
                )
            )
    return findings, errors


def decide(
    findings: list[Finding], errors: list[str], review: ReviewerResult, policy: GatePolicy
) -> GateDecision:
    if errors:
        return GateDecision(status="incomplete", action="hold", reasons=errors)
    blocking = [
        item.summary
        for item in findings
        if item.severity == "critical" or (policy.warnings_block and item.severity == "warning")
    ]
    if policy.reviewer_critical_blocks and review.status == "complete":
        blocking.extend(
            f"Reviewer hypothesis: {item.title}"
            for item in review.findings
            if item.severity == "critical"
        )
    if blocking:
        return GateDecision(status="block", action="hold", reasons=blocking)
    warnings = [item.summary for item in findings if item.severity == "warning"]
    warnings.extend(
        f"Reviewer hypothesis: {item.title}"
        for item in review.findings
        if item.severity in {"warning", "critical"}
    )
    return GateDecision(
        status="warn" if warnings else "pass",
        action="continue",
        reasons=warnings or ["All configured checks completed within the selected policy."],
    )


class Monitor:
    def __init__(self, config: MonitorConfig, project_dir: Path | str = ".traceai"):
        self.config = config
        self.project_dir = Path(project_dir).expanduser().resolve()
        self.store = self.project_dir / "monitor"

    @classmethod
    def from_file(cls, file: Path | str, project_dir: Path | str = ".traceai") -> Monitor:
        return cls(load_monitor_config(file), project_dir)

    def run(
        self,
        *,
        experiment_id: str | None = None,
        progress=None,
        watch_directory: Path | None = None,
        behavior_error: str | None = None,
    ) -> MonitorReport:
        try:
            with project_run_lock(self.store):
                return self._run(
                    experiment_id=experiment_id,
                    progress=progress,
                    watch_directory=watch_directory,
                    behavior_error=behavior_error,
                )
        except OSError as exc:
            raise StorageError(f"Cannot save monitoring decision in {self.store}: {exc}") from exc

    def _run(
        self,
        *,
        experiment_id: str | None,
        progress,
        watch_directory: Path | None,
        behavior_error: str | None,
    ) -> MonitorReport:
        started = datetime.now(UTC)
        timer = time.perf_counter()
        findings: list[Finding] = []
        artifacts: list[ArtifactRecord] = []
        errors: list[str] = []
        checks: dict[str, str] = {}
        initial_checkpoint_snapshot = None
        if self.config.checkpoint_directory:
            try:
                initial_checkpoint_snapshot = checkpoint_directory_snapshot(
                    self.config.checkpoint_directory
                )
            except (OSError, ConfigurationError) as exc:
                errors.append(f"Cannot snapshot checkpoint folder: {exc}")
        limitations = [
            "Checks cover only the configured artifacts and cases. A pass is permission under this policy, not proof of model safety or correctness.",
            "Reviewer findings are model-generated hypotheses with validated references, not established causes. The reviewer cannot execute tools or change training.",
            "TraceAI emits a hold decision; CI or a training integration must honor it to stop progression. It never kills unrelated processes or changes weights.",
        ]
        if progress:
            progress("Inspecting data and saved training metrics")
        audits = [
            ("data", audit_data(self.config.data)),
            (
                "training",
                audit_training(
                    self.config.training,
                    max_loss_ratio=self.config.policy.max_loss_ratio,
                    max_grad_norm=self.config.policy.max_grad_norm,
                ),
            ),
        ]
        if self.config.checkpoint_directory:
            from traceai.checkpoint_health import audit_checkpoints

            audits.append(
                (
                    "checkpoints",
                    audit_checkpoints(
                        self.config.checkpoint_directory,
                        max_checkpoint_bytes=self.config.max_checkpoint_bytes,
                        max_loss_ratio=self.config.policy.max_loss_ratio,
                    ),
                )
            )
        for label, result in audits:
            findings.extend(result.findings)
            artifacts.extend(result.artifacts)
            errors.extend(result.errors)
            limitations.extend(result.limitations)
            checks[label] = (
                "incomplete"
                if result.errors
                else "complete"
                if (
                    self.config.data
                    if label == "data"
                    else self.config.training
                    if label == "training"
                    else self.config.checkpoint_directory
                )
                else "not_configured"
            )
        behavior: Report | None = None
        study = None
        if behavior_error:
            errors.append(behavior_error)
        reviewer_config = self.config.reviewer
        if self.config.study:
            try:
                study_digest = hashlib.sha256(Path(self.config.study).read_bytes()).hexdigest()
                study = load_config(Path(self.config.study))
                if study.dataset:
                    cases, cases_digest = load_dataset(Path(study.dataset))
                    artifacts.append(
                        ArtifactRecord(
                            id="study-cases",
                            kind="behavior_cases",
                            path=study.dataset,
                            sha256=cases_digest,
                            summary={"name": cases.name, "cases": len(cases.cases)},
                        )
                    )
                artifacts.append(
                    ArtifactRecord(
                        id="study-config",
                        kind="study_config",
                        path=self.config.study,
                        sha256=study_digest,
                        summary={
                            "name": study.name,
                            "runtime": study.target.runtime,
                            "probes": study.probes,
                            "checkpoint_ids": [item.id for item in study.checkpoints],
                        },
                    )
                )
                # A monitor model selected in an existing study is the default reviewer.
                if self.config.reviewer is None and study.monitor is not None:
                    reviewer_config = ReviewerConfig(model=study.monitor)
                else:
                    reviewer_config = self.config.reviewer
                if behavior_error:
                    checks["behavior"] = "incomplete"
                elif experiment_id:
                    repository = SQLiteRepository(self.project_dir)
                    record = repository.get(experiment_id)
                    saved = study.model_validate(record["config"])
                    expected = study
                    if watch_directory is not None:
                        session = repository.get_watch_session(str(watch_directory.resolve()))
                        if (
                            not session
                            or session["experiment_id"] != experiment_id
                            or study.model_validate(session["config"]) != study
                        ):
                            raise ConfigurationError("Saved experiment is not this watch session")
                        from traceai.schemas import CheckpointSpec

                        expected = study.model_copy(
                            update={
                                "checkpoints": [
                                    CheckpointSpec(id=item["id"], model=item["path"])
                                    for item in session["processed"]
                                ]
                            }
                        )
                    if saved != expected:
                        raise ConfigurationError(
                            "Saved experiment does not match the monitor study"
                        )
                    if saved.dataset:
                        _, dataset_digest = load_dataset(Path(saved.dataset))
                        if dataset_digest != record["environment"].get("dataset_sha256"):
                            raise ConfigurationError("Dataset changed since the saved experiment")
                    current_identities = checkpoint_artifact_fingerprints(saved)
                    for checkpoint, fingerprint in (
                        record["environment"].get("checkpoint_artifact_fingerprints", {}).items()
                    ):
                        if (
                            fingerprint is not None
                            and current_identities.get(checkpoint) != fingerprint
                        ):
                            raise ConfigurationError(
                                f"Checkpoint {checkpoint} changed since the saved experiment"
                            )
                    behavior = Experiment(
                        saved, self.project_dir, repository, validate_dataset=False
                    ).report(experiment_id)
                elif errors or any(item.severity == "critical" for item in findings):
                    checks["behavior"] = "skipped_due_to_preflight_hold"
                else:
                    if progress:
                        progress("Evaluating target checkpoints")
                    experiment = Experiment(study, self.project_dir)
                    try:
                        experiment_id = experiment.run(progress=progress)
                    finally:
                        experiment_id = experiment.id
                    behavior = experiment.report(experiment_id)
                if behavior:
                    gated, gate_errors = _gate_findings(behavior, self.config.policy)
                    findings.extend(gated)
                    errors.extend(gate_errors)
                    checks["behavior"] = (
                        "complete"
                        if behavior.status == "complete" and not gate_errors
                        else "incomplete"
                    )
                    limitations.extend(behavior.limitations)
            except Exception as exc:  # noqa: BLE001 - Save runtime/plugin failures as incomplete decisions.
                checks["behavior"] = "incomplete"
                errors.append(f"Behavior evaluation failed: {type(exc).__name__}: {exc}")
        else:
            if experiment_id:
                raise ConfigurationError("A saved experiment requires a configured study")
            reviewer_config = self.config.reviewer
            checks["behavior"] = "not_configured"
        records = [
            {
                "id": item.id,
                "kind": "deterministic_finding",
                "finding": item.model_dump(mode="json", exclude={"id", "recommendation"}),
            }
            for item in sorted(findings, key=lambda item: item.severity != "critical")
        ]
        if behavior:
            # Latest measurements first; then actual failing responses, then other history.
            latest = behavior.config.checkpoints[-1].id
            ordered_observations = sorted(
                behavior.observations, key=lambda item: item.checkpoint != latest
            )
            observation_records = [
                {
                    "id": f"observation:{item.checkpoint}:{item.probe}",
                    "kind": "observation",
                    "measurement": item.model_dump(mode="json"),
                }
                for item in ordered_observations
            ]
            ordered_evidence = sorted(
                enumerate(behavior.evidence),
                key=lambda pair: (pair[1].checkpoint != latest, -pair[1].score),
            )
            response_records = [
                {
                    "id": f"response:{index}",
                    "kind": "response",
                    "evidence": item.model_dump(mode="json"),
                }
                for index, item in ordered_evidence
            ]
            # At least some raw responses are offered before less relevant history.
            records = (
                records[:4]
                + observation_records[:2]
                + response_records[:2]
                + records[4:]
                + observation_records[2:]
                + response_records[2:]
            )
        artifact_records = [
            {
                "id": item.id,
                "kind": item.kind,
                "summary": {key: value for key, value in item.summary.items() if key != "tensors"},
                "sha256": item.sha256,
                "tensor_detail_scope": "Aggregate statistics supplied; full per-tensor details retained in saved report"
                if item.kind == "checkpoint_tensors"
                else None,
            }
            for item in sorted(artifacts, key=lambda item: item.kind != "training_metrics")
        ]
        records = records[:4] + artifact_records[:2] + records[4:] + artifact_records[2:]
        sample_records = self._data_samples(artifacts, errors)
        records = records[:7] + sample_records + records[7:]
        if errors:
            records.insert(
                0, {"id": "execution-errors", "kind": "execution_status", "errors": errors}
            )
        review = ReviewerResult(
            status="skipped", summary="No reviewer configured; deterministic checks only."
        )
        if reviewer_config:
            if progress:
                progress(
                    f"Reviewing evidence with {reviewer_config.model.runtime}/{reviewer_config.model.model}"
                )
            review = review_evidence(reviewer_config, records)
            if review.status != "complete":
                message = f"Reviewer did not complete: {review.error or review.status}"
                if reviewer_config.required or self.config.policy.reviewer_critical_blocks:
                    errors.append(message)
                else:
                    findings.append(
                        Finding(
                            id="review:unavailable",
                            category="review",
                            code="optional_review_failed",
                            severity="warning",
                            summary=message,
                            recommendation="Check the local reviewer model/runtime and retry; deterministic results remain available.",
                        )
                    )
        checks["reviewer"] = review.status
        # An audit is only valid for the exact files that survived the full run.
        changed = []
        artifact_stats = {}
        for artifact in artifacts:
            if artifact.sha256 is None:
                continue
            try:
                before = artifact_stat(Path(artifact.path))
                valid = verify_artifact(artifact)
                after = artifact_stat(Path(artifact.path))
            except OSError:
                valid = False
                before = after = None
            if not valid or before != after:
                changed.append(artifact.id)
            else:
                artifact_stats[artifact.path] = after
        if self.config.checkpoint_directory:
            try:
                if (
                    checkpoint_directory_snapshot(self.config.checkpoint_directory)
                    != initial_checkpoint_snapshot
                ):
                    changed.append("checkpoint-directory")
            except (OSError, ConfigurationError):
                changed.append("checkpoint-directory")
        model_identities = {}
        if behavior:
            model_identities = behavior.environment.get("checkpoint_artifact_fingerprints", {})
            current_identities = checkpoint_artifact_fingerprints(behavior.config)
            for checkpoint, fingerprint in model_identities.items():
                if fingerprint is not None and current_identities.get(checkpoint) != fingerprint:
                    changed.append(f"target-checkpoint:{checkpoint}")
            unavailable = [key for key, value in model_identities.items() if value is None]
            if unavailable and behavior.config.target.runtime != "mock":
                limitations.append(
                    "Local artifact identities were unavailable for checkpoints: "
                    + ", ".join(unavailable)
                    + ". Cached external symlinks or server-managed model tags require identity verification in the target environment."
                )
        for name, expected in artifact_stats.items():
            try:
                if artifact_stat(Path(name)) != expected:
                    changed.append(name)
            except OSError:
                changed.append(name)
        if changed:
            errors.append(
                "Artifacts changed or disappeared during monitoring: " + ", ".join(changed)
            )
        checks["artifact_integrity"] = "incomplete" if changed else "complete"
        report = MonitorReport(
            id=str(uuid.uuid4()),
            name=self.config.name,
            started_at=started,
            finished_at=datetime.now(UTC),
            config_sha256=_digest(self.config),
            config=self.config,
            decision=decide(findings, errors, review, self.config.policy),
            experiment_id=experiment_id,
            checks=checks,
            findings=findings,
            artifacts=artifacts,
            review=review,
            errors=errors,
            limitations=list(dict.fromkeys(limitations)),
            metadata={
                "traceai_version": __version__,
                "duration_seconds": round(time.perf_counter() - timer, 4),
                "synthetic_behavior": bool(behavior and behavior.config.target.runtime == "mock"),
                "reviewer_is_advisory": not self.config.policy.reviewer_critical_blocks,
                "artifact_stats": artifact_stats,
                "checkpoint_directory_snapshot": initial_checkpoint_snapshot,
                "target_checkpoint_identities": model_identities,
                "target_config": behavior.config.model_dump(mode="json") if behavior else None,
            },
        )
        run_dir = self.store / "runs" / report.id
        _write_private(run_dir / "report.json", report.model_dump_json(indent=2) + "\n")
        _write_private(run_dir / "report.md", render_monitor_markdown(report))
        _write_private(self.store / "latest.json", report.model_dump_json(indent=2) + "\n")
        # Local event log for developer-owned notification tooling; never sends data.
        event = {
            "id": report.id,
            "at": report.finished_at.isoformat(),
            "name": report.name,
            "status": report.decision.status,
            "action": report.decision.action,
            "report": str(run_dir / "report.json"),
            "reasons": report.decision.reasons,
        }
        fd = os.open(self.store / "events.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return report

    def _data_samples(self, artifacts: list[ArtifactRecord], errors: list[str]) -> list[dict]:
        """Supply selected local text fields, never entire datasets, to the reviewer."""
        if not self.config.reviewer and not self.config.study:
            return []
        records = []
        for index, source in enumerate(self.config.data, start=1):
            artifact = next((item for item in artifacts if item.id == f"data-{index}"), None)
            if not artifact or not artifact.sha256 or not self.config.review_data_samples:
                continue
            fields = list(artifact.summary.get("text_fields", []))
            if source.label_field:
                fields.append(source.label_field)
            try:
                with source.path.open("rb") as stream:
                    for row_number in range(1, self.config.review_data_samples + 1):
                        raw = stream.readline(source.max_line_bytes + 1)
                        if not raw:
                            break
                        if len(raw) > source.max_line_bytes:
                            raise ValueError("Sample grew beyond the audited line limit")
                        row = json.loads(raw.decode("utf-8"))
                        if not isinstance(row, dict):
                            continue
                        values = {field: str(row[field])[:512] for field in fields if field in row}
                        records.append(
                            {
                                "id": f"sample:{index}:{row_number}",
                                "kind": "dataset_sample",
                                "artifact_id": artifact.id,
                                "split": source.split,
                                "row": row_number,
                                "fields": values,
                                "field_char_limit": 512,
                            }
                        )
            except (OSError, ValueError, UnicodeError) as exc:
                errors.append(
                    f"Cannot prepare reviewer samples for {source.name}: {type(exc).__name__}"
                )
        return records


def read_monitor_report(project_dir: Path | str, report_id: str = "latest") -> MonitorReport:
    store = Path(project_dir).expanduser().resolve() / "monitor"
    if report_id == "latest":
        path = store / "latest.json"
    else:
        try:
            canonical = str(uuid.UUID(report_id))
        except ValueError as exc:
            raise ConfigurationError("Monitor report ID must be a UUID or 'latest'") from exc
        path = store / "runs" / canonical / "report.json"
    try:
        return MonitorReport.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise StorageError(f"Cannot read monitor report {report_id}: {exc}") from exc


def list_monitor_reports(project_dir: Path | str) -> list[dict]:
    store = Path(project_dir).expanduser().resolve() / "monitor" / "runs"
    results = []
    if store.is_dir():
        for item in store.iterdir():
            if not item.is_dir():
                continue
            try:
                report = read_monitor_report(project_dir, item.name)
            except (ConfigurationError, StorageError):
                continue  # An interrupted publication must not hide intact reports.
            results.append(
                {
                    "id": report.id,
                    "name": report.name,
                    "finished_at": report.finished_at.isoformat(),
                    "status": report.decision.status,
                    "action": report.decision.action,
                }
            )
    return sorted(results, key=lambda item: item["finished_at"], reverse=True)


def artifact_stat(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
        "inode": stat.st_ino,
    }


def checkpoint_directory_snapshot(directory: Path) -> str:
    if not directory.is_dir():
        raise ConfigurationError(f"Checkpoint folder disappeared: {directory}")
    digest = hashlib.sha256()
    count = 0
    for folder, directories, files in directory.walk(follow_symlinks=False):
        directories[:] = sorted(name for name in directories if not name.startswith("."))
        for name in sorted(files):
            path = folder / name
            relative = path.relative_to(directory)
            if name.startswith(".") or path.suffix.lower() not in {
                ".pt",
                ".pth",
                ".safetensors",
                ".json",
            }:
                continue
            if path.is_symlink():
                raise ConfigurationError(f"Symlink checkpoint is unsupported: {path}")
            count += 1
            if count > 1024:
                raise ConfigurationError("Checkpoint folder exceeds the 1024-file watch limit")
            digest.update(f"{relative}:{artifact_stat(path)}".encode())
    return digest.hexdigest()


class CheckpointMonitorWatcher:
    """Watch stable checkpoint files and publish a full local review after changes."""

    def __init__(
        self, monitor: Monitor, *, stable_for: float = 2.0, interval: float = 1.0, progress=None
    ):
        import math

        if (
            not math.isfinite(stable_for)
            or not math.isfinite(interval)
            or stable_for < 0
            or interval <= 0
        ):
            raise ConfigurationError("stable_for must be finite and >=0; interval finite and >0")
        if monitor.config.checkpoint_directory is None:
            raise ConfigurationError("File monitoring needs checkpoint_directory")
        self.monitor = monitor
        self.directory = monitor.config.checkpoint_directory
        self.stable_for = stable_for
        self.interval = interval
        self.progress = progress
        self.pending: tuple[str, float] | None = None
        self.state_path = monitor.store / "file-watch" / (_digest(monitor.config) + ".json")

    def _snapshot(self) -> str:
        digest = hashlib.sha256(checkpoint_directory_snapshot(self.directory).encode())
        watched = [
            source.path for source in self.monitor.config.data
        ] + self.monitor.config.training
        if self.monitor.config.study:
            watched.append(Path(self.monitor.config.study))
        for path in watched:
            if path.is_dir():
                path = path / "trainer_state.json"
            digest.update(f"{path}:{artifact_stat(path)}".encode())
        return digest.hexdigest()

    def poll(self) -> MonitorReport | None:
        with project_run_lock(self.monitor.store / "file-watch"):
            try:
                snapshot = self._snapshot()
                now = time.monotonic()
                if self.pending is None or self.pending[0] != snapshot:
                    self.pending = (snapshot, now)
                    if self.stable_for:
                        return None
                if now - self.pending[1] < self.stable_for:
                    return None
                if self.state_path.exists():
                    state = json.loads(self.state_path.read_text(encoding="utf-8"))
                    if state.get("snapshot") == snapshot:
                        return None
                report = self.monitor.run(progress=self.progress)
                if report.decision.status != "incomplete":
                    _write_private(
                        self.state_path,
                        json.dumps({"snapshot": snapshot, "report_id": report.id}) + "\n",
                    )
                return report
            except (OSError, ValueError, ConfigurationError) as exc:
                return self.monitor.run(
                    progress=self.progress, behavior_error=f"Checkpoint file watch failed: {exc}"
                )

    def previous_report(self) -> MonitorReport | None:
        """Show the last report on restart when its inspected files still match."""
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if state.get("snapshot") == self._snapshot():
                return read_monitor_report(self.monitor.project_dir, state["report_id"])
        except (OSError, ValueError, KeyError, ConfigurationError, StorageError):
            pass
        return None

    def run_once(self, timeout: float = 30.0) -> MonitorReport:
        import math

        if not math.isfinite(timeout) or timeout <= 0:
            raise ConfigurationError("timeout must be finite and positive")
        started = time.monotonic()
        while time.monotonic() - started < timeout:
            report = self.poll()
            if report:
                return report
            time.sleep(self.interval)
        return self.monitor.run(
            progress=self.progress,
            behavior_error="No new stable checkpoint files appeared within the watch timeout",
        )


def render_monitor_terminal(report: MonitorReport) -> str:
    lines = [
        "◈ TRACEAI / DEVELOPMENT MONITOR",
        "",
        f"  {report.name}",
        f"  Decision   {report.decision.status.upper()} · {report.decision.action.upper()}",
        f"  Report     {report.id}",
    ]
    if report.metadata.get("synthetic_behavior"):
        lines.append("  Synthetic  mock behavior; pipeline demonstration only")
    lines.append("")
    lines.extend(f"  {name:12} {status}" for name, status in report.checks.items())
    checkpoint_artifacts = [item for item in report.artifacts if item.kind == "checkpoint_tensors"]
    if checkpoint_artifacts:
        lines.extend(
            [
                "",
                "Checkpoint measurements:",
                "  FILE                         TENSOR ENTRIES  NONFINITE",
            ]
        )
        for item in checkpoint_artifacts[:20]:
            lines.append(
                f"  {Path(item.path).name[:28]:28} {item.summary.get('tensor_count', '—'):>14}  {item.summary.get('nonfinite_count', '—')}"
            )
    for item in report.artifacts:
        if item.kind == "training_metrics":
            loss = item.summary.get("metrics", {}).get("loss")
            if loss:
                lines.append(
                    f"  Recorded loss: {loss['first']:.4f} → {loss['latest']:.4f} ({loss['count']} values)"
                )
    lines.extend(["", "Reasons:"] + [f"  • {reason}" for reason in report.decision.reasons])
    if report.findings:
        lines.extend(["", "Measured findings:"])
        for item in report.findings:
            lines.extend(
                [
                    f"  [{item.severity}] {item.summary}",
                    f"    Next: {item.recommendation}",
                    f"    Evidence: {', '.join(item.evidence_ids) or 'execution status'}",
                ]
            )
    if report.review.status == "complete":
        lines.extend(["", "Reviewer hypotheses:", f"  {report.review.summary}"])
        for item in report.review.findings:
            lines.extend(
                [
                    f"  [{item.severity}] {item.title}",
                    f"    Next: {item.recommendation}",
                    f"    Evidence: {', '.join(item.evidence_ids)}",
                ]
            )
        meta = report.review.metadata
        lines.append(
            f"  Review input: {meta.get('included_record_count', 0)}/{meta.get('input_record_count', 0)} records · {meta.get('omitted_record_count', 0)} omitted · {meta.get('truncated_record_count', 0)} truncated"
        )
    lines.extend(
        [
            "",
            "A hold must be honored by your CI/training integration. Saved JSON includes raw review and provenance.",
        ]
    )
    import re

    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", "\n".join(lines) + "\n")


def render_monitor_markdown(report: MonitorReport) -> str:
    # Escape model/artifact text so reports cannot inject Markdown/HTML actions.
    import html

    def escape(value: str) -> str:
        value = html.escape(value)
        for token in ("\\", "`", "*", "_", "[", "]", "#", "|"):
            value = value.replace(token, "\\" + token)
        return value.replace("\n", " ")

    lines = [
        f"# TraceAI: {escape(report.name)}",
        "",
        f"**Decision: {report.decision.status.upper()} / {report.decision.action.upper()}**",
        "",
        f"Report `{report.id}` · {report.finished_at.isoformat()}",
        "",
        "## Checks",
        "",
    ]
    lines.extend(f"- {escape(name)}: {escape(status)}" for name, status in report.checks.items())
    lines.extend(["", "## Reasons", ""] + [f"- {escape(item)}" for item in report.decision.reasons])
    lines.extend(["", "## Measured findings", ""])
    for item in report.findings:
        lines.extend(
            [
                f"- **{item.severity}: {escape(item.summary)}**",
                f"  Next: {escape(item.recommendation)}",
                f"  Evidence: {escape(', '.join(item.evidence_ids))}",
            ]
        )
    lines.extend(["", "## Reviewer hypotheses", "", escape(report.review.summary)])
    for item in report.review.findings:
        lines.extend(
            [
                "",
                f"- **{item.severity}: {escape(item.title)}**",
                f"  Next: {escape(item.recommendation)}",
                f"  Evidence: {escape(', '.join(item.evidence_ids))}",
            ]
        )
    if report.errors:
        lines.extend(
            ["", "## Incomplete checks", ""] + [f"- {escape(item)}" for item in report.errors]
        )
    lines.extend(["", "## Limits", ""] + [f"- {escape(item)}" for item in report.limitations])
    return "\n".join(lines) + "\n"
