"""Stable local checkpoint discovery and incremental experiment execution."""

from __future__ import annotations

import hashlib
import math
import re
import time
from pathlib import Path

from traceai.config import load_config
from traceai.engine import Experiment, model_artifact_fingerprint
from traceai.errors import ConfigurationError, StorageError
from traceai.schemas import CheckpointSpec, ExperimentConfig
from traceai.storage import SQLiteRepository, project_run_lock

FINGERPRINT_VERSION = 2


def checkpoint_fingerprint(path: Path) -> str | None:
    """Hash sidecars and weight metadata; this is not a full weight-content hash."""
    return model_artifact_fingerprint(path, require_weights=True)


def _checkpoint_order(path: Path) -> tuple:
    return tuple(
        (1, int(part)) if part.isdigit() else (0, part.casefold())
        for part in re.split(r"(\d+)", path.name)
    )


def _legacy_checkpoint_fingerprint(path: Path) -> str | None:
    """Verify the original metadata identity before upgrading a saved session."""
    try:
        weights = sorted(path.glob("*.safetensors"))
        if not weights:
            return None
        digest = hashlib.sha256((path / "config.json").read_bytes())
        for file in weights:
            stat = file.stat()
            digest.update(f"{file.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        return digest.hexdigest()
    except (OSError, RuntimeError):
        return None


class CheckpointWatcher:
    def __init__(
        self,
        directory: Path,
        config_file: Path,
        project_dir: Path,
        *,
        stable_for: float = 2.0,
        interval: float = 1.0,
        progress=None,
    ):
        self.directory = directory.resolve()
        if not self.directory.is_dir():
            raise ConfigurationError(f"Checkpoint directory does not exist: {directory}")
        self.base_config = load_config(config_file.resolve())
        if self.base_config.target.runtime not in {"mock", "mlx", "transformers"}:
            raise ConfigurationError(
                "Checkpoint watching supports mock, MLX, and Transformers local directories"
            )
        if (
            not math.isfinite(stable_for)
            or not math.isfinite(interval)
            or stable_for < 0
            or interval <= 0
        ):
            raise ConfigurationError(
                "stable_for must be finite and >= 0; interval must be finite and > 0"
            )
        self.stable_for = stable_for
        self.interval = interval
        self.progress = progress
        self.repository = SQLiteRepository(project_dir)
        self.project_dir = project_dir
        self.seen: dict[str, tuple[str, float]] = {}

    def _scan(self) -> list[dict]:
        now = time.monotonic()
        stable = []
        try:
            paths = sorted(self.directory.iterdir(), key=_checkpoint_order)
        except OSError:
            return []
        present = {path.name for path in paths}
        self.seen = {name: value for name, value in self.seen.items() if name in present}
        for path in paths:
            try:
                if not path.is_dir() or not path.resolve().is_relative_to(self.directory):
                    continue
            except (OSError, RuntimeError):
                continue
            fingerprint = checkpoint_fingerprint(path)
            if fingerprint is None:
                self.seen.pop(path.name, None)
                continue
            prior = self.seen.get(path.name)
            if prior is None or prior[0] != fingerprint:
                self.seen[path.name] = (fingerprint, now)
                if self.stable_for > 0:
                    continue
            elif now - prior[1] < self.stable_for:
                continue
            stable.append(
                {
                    "id": path.name,
                    "path": str(path.resolve()),
                    "fingerprint": fingerprint,
                    "fingerprint_version": FINGERPRINT_VERSION,
                }
            )
        return stable

    def poll(self) -> str | None:
        # The model lock alone cannot protect the read/modify/write watch session.
        with project_run_lock(self.project_dir / "watch"):
            return self._poll_unlocked()

    def _poll_unlocked(self) -> str | None:
        stable = self._scan()
        session = self.repository.get_watch_session(str(self.directory))
        if session and ExperimentConfig.model_validate(session["config"]) != self.base_config:
            raise ConfigurationError(
                "Watch configuration changed; use a different project directory for a new watch session"
            )
        processed = [dict(item) for item in session["processed"]] if session else []
        migrated = False
        for item in processed:
            path = self.directory / item["id"]
            try:
                confined = (
                    path.resolve().is_relative_to(self.directory)
                    and path.resolve() == Path(item["path"]).resolve()
                )
            except (OSError, RuntimeError):
                confined = False
            fingerprint = checkpoint_fingerprint(path) if confined else None
            if fingerprint is None:
                raise ConfigurationError(
                    f"Previously scheduled checkpoint {item['id']} is missing, incomplete, or unsafe; "
                    "restore its immutable artifacts or create a new watch session"
                )
            version = item.get("fingerprint_version")
            if version is None:
                if _legacy_checkpoint_fingerprint(path) != item["fingerprint"]:
                    raise ConfigurationError(
                        f"Legacy checkpoint {item['id']} changed after evaluation; "
                        "create a new watch session"
                    )
                if checkpoint_fingerprint(path) != fingerprint:
                    raise ConfigurationError(
                        f"Checkpoint {item['id']} changed while migrating its watch identity; retry"
                    )
                item.update(fingerprint=fingerprint, fingerprint_version=FINGERPRINT_VERSION)
                migrated = True
            elif version != FINGERPRINT_VERSION:
                raise ConfigurationError(
                    f"Checkpoint {item['id']} has unsupported fingerprint version {version}; "
                    "create a new watch session"
                )
            elif fingerprint != item["fingerprint"]:
                raise ConfigurationError(
                    f"Checkpoint {item['id']} changed after evaluation; create a new watch session"
                )
        by_id = {item["id"]: item for item in processed}
        new = []
        for item in stable:
            previous = by_id.get(item["id"])
            if previous and previous["fingerprint"] != item["fingerprint"]:
                raise ConfigurationError(
                    f"Checkpoint {item['id']} changed after evaluation; create a new watch session"
                )
            if previous is None:
                new.append(item)
        pending = bool(
            session and self.repository.get(session["experiment_id"])["status"] != "complete"
        )
        if not new and not pending:
            if migrated:
                self.repository.save_watch_session(
                    str(self.directory), session["experiment_id"], self.base_config, processed
                )
            return None
        combined = processed + new
        config = self.base_config.model_copy(
            update={
                "checkpoints": [
                    CheckpointSpec(id=item["id"], model=item["path"]) for item in combined
                ]
            }
        )
        # Revalidate model/checkpoint constraints after replacing the template.
        config = ExperimentConfig.model_validate(config.model_dump())
        if self.progress and new:
            self.progress(
                f"Detected {len(new)} stable checkpoint(s): {', '.join(item['id'] for item in new)}"
            )
        experiment = Experiment(config, self.project_dir, self.repository)
        try:
            experiment_id = experiment.run(
                progress=self.progress,
                resume_id=session["experiment_id"] if session else None,
                append_checkpoints=bool(session),
                on_started=lambda experiment_id: self.repository.save_watch_session(
                    str(self.directory), experiment_id, self.base_config, combined
                ),
            )
        except BaseException:
            # Link a failed first batch to its experiment so restarts retain every
            # completed checkpoint. The list includes pending, unevaluated items.
            if experiment.id:
                try:
                    saved = self.repository.get(experiment.id)
                except StorageError:
                    pass  # Failure occurred before the experiment was created.
                else:
                    if saved["config"] == config.model_dump(mode="json"):
                        self.repository.save_watch_session(
                            str(self.directory), experiment.id, self.base_config, combined
                        )
            raise
        changed_during_run = [
            item["id"]
            for item in new
            if checkpoint_fingerprint(Path(item["path"])) != item["fingerprint"]
        ]
        if changed_during_run:
            message = "Checkpoint changed while evaluating: " + ", ".join(changed_during_run)
            self.repository.finish(experiment_id, "failed", message)
            self.repository.save_watch_session(
                str(self.directory), experiment_id, self.base_config, combined
            )
            raise ConfigurationError(message)
        self.repository.save_watch_session(
            str(self.directory), experiment_id, self.base_config, combined
        )
        return experiment_id

    def run_once(self, timeout: float = 30.0) -> str:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ConfigurationError("timeout must be finite and > 0")
        started = time.monotonic()
        while time.monotonic() - started < timeout:
            result = self.poll()
            if result:
                return result
            time.sleep(self.interval)
        raise ConfigurationError(
            f"No new stable checkpoint found in {self.directory} within {timeout:.1f}s"
        )

    def watch(self, wait=None) -> None:
        if self.progress:
            self.progress(f"Watching {self.directory}. Press Ctrl-C to stop.")
        while True:
            result = self.poll()
            if result and self.progress:
                self.progress(f"Updated experiment {result}")
            if (wait or time.sleep)(self.interval) is False:
                return
