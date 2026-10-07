"""Small training integrations that honor a saved, fresh monitoring decision."""

from __future__ import annotations

import logging
import math
from datetime import UTC, datetime
from pathlib import Path

from traceai.errors import RuntimeUnavailableError, TraceAIError
from traceai.monitoring import MonitorReport, artifact_stat, checkpoint_directory_snapshot

log = logging.getLogger(__name__)


class TrainingBlocked(TraceAIError):
    """The next training operation must wait for a valid monitoring decision."""

    exit_code = 10


class TrainingGuard:
    """Read the atomic decision before the next cycle or promotion operation.

    Bind the guard to a monitor name and, optionally, its resolved configuration
    hash. Missing, stale, future, malformed, or mismatched reports always hold.
    """

    def __init__(
        self,
        report_file: Path | str,
        *,
        expected_name: str,
        max_age_seconds: float = 300,
        expected_config_sha256: str | None = None,
    ):
        if not expected_name.strip():
            raise ValueError("expected_name must identify your monitor")
        if not math.isfinite(max_age_seconds) or max_age_seconds <= 0:
            raise ValueError("max_age_seconds must be finite and positive")
        self.report_file = Path(report_file).expanduser().absolute()
        self.expected_name = expected_name
        self.max_age_seconds = max_age_seconds
        self.expected_config_sha256 = expected_config_sha256

    def check(self) -> MonitorReport:
        try:
            if self.report_file.stat().st_size > 16 * 1024 * 1024:
                raise ValueError("Decision exceeds the 16 MiB integration limit")
            report = MonitorReport.model_validate_json(self.report_file.read_bytes())
        except (OSError, ValueError) as exc:
            raise TrainingBlocked(f"No valid monitoring decision: {exc}") from exc
        if report.name != self.expected_name:
            raise TrainingBlocked("Monitoring decision belongs to a different monitor")
        if self.expected_config_sha256 and report.config_sha256 != self.expected_config_sha256:
            raise TrainingBlocked("Monitoring configuration differs from the training guard")
        if report.finished_at.utcoffset() is None:
            raise TrainingBlocked("Monitoring decision has no timezone")
        age = (datetime.now(UTC) - report.finished_at).total_seconds()
        if age < -5 or age > self.max_age_seconds:
            raise TrainingBlocked("Monitoring decision is stale or has a future timestamp")
        if report.decision.action != "continue" or report.decision.status in {
            "block",
            "incomplete",
        }:
            raise TrainingBlocked(
                "TraceAI holds progression: " + "; ".join(report.decision.reasons)
            )
        try:
            for name, expected in report.metadata.get("artifact_stats", {}).items():
                path = Path(name)
                if (
                    any(part.is_symlink() for part in (path, *path.parents))
                    or artifact_stat(path) != expected
                ):
                    raise TrainingBlocked(
                        "An audited artifact changed; wait for a new monitoring decision"
                    )
            if report.config.checkpoint_directory and checkpoint_directory_snapshot(
                report.config.checkpoint_directory
            ) != report.metadata.get("checkpoint_directory_snapshot"):
                raise TrainingBlocked(
                    "Checkpoint files changed; wait for a new monitoring decision"
                )
            if report.metadata.get("target_config"):
                from traceai.engine import checkpoint_artifact_fingerprints
                from traceai.schemas import ExperimentConfig

                current = checkpoint_artifact_fingerprints(
                    ExperimentConfig.model_validate(report.metadata["target_config"])
                )
                for checkpoint, fingerprint in report.metadata.get(
                    "target_checkpoint_identities", {}
                ).items():
                    if fingerprint is not None and current.get(checkpoint) != fingerprint:
                        raise TrainingBlocked(
                            "Target checkpoint changed; wait for a new monitoring decision"
                        )
        except (OSError, TraceAIError) as exc:
            if isinstance(exc, TrainingBlocked):
                raise
            raise TrainingBlocked(f"Cannot verify monitored artifacts: {exc}") from exc
        return report


def trainer_callback(guard: TrainingGuard, *, every_n_steps: int = 10):
    """Create a Hugging Face callback without making Transformers a core dependency.

    Every rank must use the same readable report file. The callback checks before
    training and at step boundaries; the monitor runs in a separate process. It
    does not load a second model into the trainer or invoke arbitrary callbacks.
    """
    if isinstance(every_n_steps, bool) or not isinstance(every_n_steps, int) or every_n_steps < 1:
        raise ValueError("every_n_steps must be a positive integer")
    try:
        from transformers import TrainerCallback
    except ImportError as exc:
        raise RuntimeUnavailableError("Install Transformers to use trainer_callback") from exc

    class TraceAICallback(TrainerCallback):
        last_block_reason: str | None = None

        def on_train_begin(self, args, state, control, **kwargs):
            guard.check()
            return control

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % every_n_steps == 0:
                try:
                    guard.check()
                except TrainingBlocked as exc:
                    self.last_block_reason = str(exc)
                    control.should_training_stop = True
                    log.warning("TraceAI requested training stop: %s", exc)
            return control

    return TraceAICallback()
