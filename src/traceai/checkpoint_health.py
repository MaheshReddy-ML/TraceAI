"""Bounded inspection of saved tensors, without guessing a model architecture.

PyTorch artifacts are opened only with weights_only=True. No pickle fallback or
model construction is provided. Reports contain scalar summaries, never weights.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import re
import stat
import zipfile
from itertools import pairwise
from pathlib import Path
from typing import Any

from traceai.health import _ArtifactError, _no_symlinks, _open_local, _verify_stable
from traceai.monitoring_types import ArtifactRecord, AuditResult, Finding

_MAX_FILES = 128
_MAX_TENSORS = 4096
_MAX_NUMEL = 32_000_000
_CHUNK_NUMEL = 262_144
_MAX_METADATA_ITEMS = 4096


def _order(path: Path) -> tuple:
    natural = tuple(
        (1, int(part)) if part.isdigit() else (0, part.casefold())
        for part in re.split(r"(\d+)", path.name)
    )
    epoch = _epoch(path)
    return (0, epoch, natural) if epoch is not None else (1, 0, natural)


def _epoch(path: Path) -> int | None:
    match = re.search(r"(?:^|[_.-])epoch[_.-]?(\d+)(?:$|[_.-])", path.stem, re.IGNORECASE)
    return int(match[1]) if match else None


def _adapter(name: str):
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise _ArtifactError(
            "adapter_unavailable",
            "Checkpoint inspection requires optional dependencies. "
            "Install traceai-local[checkpoints] (torch and safetensors).",
        ) from exc


def _metadata(value: Any, torch, budget: list[int], depth: int = 0) -> Any:
    """Project numeric metadata only, rejecting object graphs and weight arrays."""
    budget[0] += 1
    if budget[0] > _MAX_METADATA_ITEMS or depth > 6:
        raise _ArtifactError(
            "metadata_limit", "Training metadata exceeds the bounded item/depth limit"
        )
    if value is None or isinstance(value, (bool, int, float)):
        if isinstance(value, int) and value.bit_length() > 1024:
            raise _ArtifactError(
                "metadata_limit", "Training metadata integer exceeds the scalar limit"
            )
        if isinstance(value, float) and not math.isfinite(value):
            return "nonfinite"
        return value
    if isinstance(value, torch.Tensor):
        if value.numel() != 1 or value.device.type != "cpu" or value.layout != torch.strided:
            raise _ArtifactError(
                "unsupported_metadata", "Training metadata tensors must be CPU scalars"
            )
        return _metadata(value.item(), torch, budget, depth + 1)
    if isinstance(value, dict):
        if len(value) > 256:
            raise _ArtifactError("metadata_limit", "Training metadata mapping exceeds 256 entries")
        return {
            key: _metadata(item, torch, budget, depth + 1)
            for key, item in value.items()
            if isinstance(key, str) and len(key) <= 256
        }
    if isinstance(value, (list, tuple)):
        if len(value) > 256:
            raise _ArtifactError("metadata_limit", "Training metadata history exceeds 256 entries")
        return [_metadata(item, torch, budget, depth + 1) for item in value]
    # Text, custom instances, optimizers, and arbitrary objects are not copied.
    raise _ArtifactError(
        "unsupported_metadata",
        "Training metadata must contain numeric scalars and bounded histories",
    )


def _has_nonfinite_metadata(value: Any) -> bool:
    if value == "nonfinite":
        return True
    if isinstance(value, dict):
        return any(_has_nonfinite_metadata(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_nonfinite_metadata(item) for item in value)
    return False


def _load(path: Path, handle, max_bytes: int, torch) -> Any:
    handle.seek(0)
    if path.suffix.lower() == ".safetensors":
        safetensors = _adapter("safetensors")
        with safetensors.safe_open(str(path), framework="pt", device="cpu") as opened:
            keys = list(opened.keys())
            if len(keys) > _MAX_TENSORS:
                raise _ArtifactError(
                    "tensor_limit", "Checkpoint exceeds the 4096-tensor inspection limit"
                )
            size = sum(math.prod(opened.get_slice(key).get_shape()) for key in keys)
            if size > _MAX_NUMEL:
                raise _ArtifactError(
                    "tensor_limit", "Checkpoint exceeds the 32-million-element inspection limit"
                )
            return {key: opened.get_tensor(key) for key in keys}
    if zipfile.is_zipfile(handle):
        handle.seek(0)
        with zipfile.ZipFile(handle) as archive:
            members = archive.infolist()
            if (
                len(members) > _MAX_TENSORS * 4
                or sum(item.file_size for item in members) > max_bytes
            ):
                raise _ArtifactError(
                    "scan_limit", "PyTorch archive exceeds its expanded-byte/member limit"
                )
        handle.seek(0)
    # Never retry with weights_only=False, even for older or unsupported formats.
    return torch.load(handle, weights_only=True, map_location="cpu")


def _state(value: Any, torch) -> dict[str, Any] | None:
    if isinstance(value, torch.Tensor):
        return {"tensor": value}
    if not isinstance(value, dict):
        return None
    for wrapper in ("state_dict", "model_state_dict", "model", "weights"):
        if wrapper in value and isinstance(value[wrapper], dict):
            value = value[wrapper]
            break
    tensors = {key: item for key, item in value.items() if isinstance(item, torch.Tensor)}
    if not tensors:
        return None
    if any(not isinstance(key, str) or len(key) > 512 for key in tensors):
        raise _ArtifactError("unsupported_state", "Tensor names must be bounded strings")
    if len(tensors) != len(value):
        raise _ArtifactError(
            "unsupported_state", "State dictionary mixes tensors with unsupported values"
        )
    if len(tensors) > _MAX_TENSORS or sum(item.numel() for item in tensors.values()) > _MAX_NUMEL:
        raise _ArtifactError(
            "tensor_limit", "Checkpoint exceeds the 4096-tensor/32-million-element inspection limit"
        )
    for tensor in tensors.values():
        if (
            tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tensor.is_quantized
            or tensor.is_complex()
        ):
            raise _ArtifactError("unsupported_tensor", "Only dense real CPU tensors are inspected")
    return tensors


def _tensor_summary(tensor, torch) -> dict[str, Any]:
    flattened = tensor.detach().reshape(-1)
    zeros = nonfinite = 0
    norm = 0.0
    for offset in range(0, tensor.numel(), _CHUNK_NUMEL):
        values = flattened[offset : offset + _CHUNK_NUMEL].to(dtype=torch.float64)
        finite = torch.isfinite(values)
        nonfinite += int((~finite).sum().item())
        zeros += int((values == 0).sum().item())
        values = values[finite]
        if values.numel():
            scale = float(values.abs().max().item())
            if scale:
                chunk_norm = scale * math.sqrt(float(((values / scale) ** 2).sum().item()))
                norm = math.hypot(norm, chunk_norm)
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "numel": tensor.numel(),
        "nonfinite_count": nonfinite,
        "zero_count": zeros,
        "zero_fraction": zeros / tensor.numel() if tensor.numel() else None,
        "finite_l2_norm": norm if math.isfinite(norm) else "exceeds_float64_range",
    }


def _finding(
    artifact: ArtifactRecord,
    code: str,
    summary: str,
    *,
    severity="warning",
    metrics=None,
    references=None,
) -> Finding:
    return Finding(
        id=f"{artifact.id}-{code}",
        category="checkpoint_health",
        code=code,
        severity=severity,
        summary=summary,
        evidence_ids=references or [artifact.id],
        recommendation=(
            "Inspect the referenced checkpoint and training records before continuing this cycle. "
            "Tensor changes alone do not establish model quality or a training failure."
        ),
        metrics=metrics or {},
    )


def _compare(
    previous: tuple[ArtifactRecord, dict], current: ArtifactRecord, tensors: dict, torch
) -> list[Finding]:
    old_artifact, old = previous
    references = [old_artifact.id, current.id]
    result = []
    missing = sorted(old.keys() - tensors.keys())
    added = sorted(tensors.keys() - old.keys())
    changed = sorted(
        key
        for key in old.keys() & tensors.keys()
        if old[key].shape != tensors[key].shape or old[key].dtype != tensors[key].dtype
    )
    if missing or added or changed:
        result.append(
            _finding(
                current,
                "checkpoint_structure_changed",
                "Consecutive epoch checkpoints have different tensor keys, shapes, or dtypes",
                metrics={
                    "missing_count": len(missing),
                    "added_count": len(added),
                    "changed_count": len(changed),
                    "missing": missing[:20],
                    "added": added[:20],
                    "changed": changed[:20],
                },
                references=references,
            )
        )
        return result
    delta = baseline = 0.0
    for key, tensor in tensors.items():
        before = old[key].detach().reshape(-1)
        after = tensor.detach().reshape(-1)
        for offset in range(0, tensor.numel(), _CHUNK_NUMEL):
            left = before[offset : offset + _CHUNK_NUMEL].to(dtype=torch.float64)
            right = after[offset : offset + _CHUNK_NUMEL].to(dtype=torch.float64)
            if not bool(torch.isfinite(left).all()) or not bool(torch.isfinite(right).all()):
                return result
            # Chunking bounds temporary float64 tensors; the summaries remain scalar.
            baseline = math.hypot(baseline, float(torch.linalg.vector_norm(left).item()))
            delta = math.hypot(delta, float(torch.linalg.vector_norm(right - left).item()))
    relative = delta / baseline if baseline else 0.0 if not delta else None
    result.append(
        _finding(
            current,
            "checkpoint_weight_drift",
            "Consecutive epoch weights changed; relative L2 drift is advisory and does not imply a failure",
            severity="info",
            metrics={
                "relative_l2_drift": relative
                if relative is not None and math.isfinite(relative)
                else "undefined_or_out_of_float64_range",
                "absolute_l2_drift": delta if math.isfinite(delta) else "exceeds_float64_range",
                "baseline_l2_norm": baseline
                if math.isfinite(baseline)
                else "exceeds_float64_range",
                "from_epoch": old_artifact.summary["epoch"],
                "to_epoch": current.summary["epoch"],
            },
            references=references,
        )
    )
    return result


def audit_checkpoints(
    directory: Path,
    max_checkpoint_bytes: int = 512 * 1024 * 1024,
    *,
    max_loss_ratio: float = 2.0,
) -> AuditResult:
    """Hash and inspect .pt/.pth/.safetensors artifacts, comparing epoch files only."""
    if (
        isinstance(max_checkpoint_bytes, bool)
        or not isinstance(max_checkpoint_bytes, int)
        or max_checkpoint_bytes <= 0
    ):
        raise ValueError("max_checkpoint_bytes must be a positive integer")
    if not math.isfinite(max_loss_ratio) or max_loss_ratio <= 1:
        raise ValueError("max_loss_ratio must be finite and greater than one")
    directory = Path(directory).expanduser().absolute()
    result = AuditResult(
        limitations=[
            "Checkpoint inspection reads saved tensors and bounded numeric metadata only; inference requires the original architecture and preprocessing code.",
            "Full SHA256 identifies stable file contents. Tensor statistics cover at most 4096 dense real CPU tensors and 32 million elements per file; raw weights are never included in reports.",
            "Tensor counts and element totals describe state-dictionary entries. Tied or shared tensors can appear more than once, so these are not unique parameter counts.",
            "Relative L2 drift is descriptive, not a quality threshold. Only files with explicit numeric epoch names are compared; best-model files are excluded from temporal comparisons.",
        ]
    )
    try:
        _no_symlinks(directory)
        if not stat.S_ISDIR(directory.lstat().st_mode):
            raise _ArtifactError("unsafe_artifact", "Checkpoint source must be a local directory")
        # Epoch chronology is defined only inside one direct checkpoint folder.
        # Reject nested candidates instead of silently excluding watched weights.
        folders_scanned = 0
        for folder, directories, filenames in directory.walk(follow_symlinks=False):
            directories[:] = [name for name in directories if not name.startswith(".")]
            folders_scanned += 1
            if folders_scanned > 1024:
                raise _ArtifactError(
                    "scan_limit", "Checkpoint layout exceeds the 1024-directory inspection limit"
                )
            if folder == directory:
                continue
            if any(
                not name.startswith(".")
                and Path(name).suffix.lower() in {".pt", ".pth", ".safetensors"}
                for name in filenames
            ):
                raise _ArtifactError(
                    "nested_checkpoint_layout",
                    "Nested checkpoint files are unsupported; choose direct checkpoint folder "
                    "containing the epoch files to inspect",
                )
        files = sorted(
            (
                path
                for path in directory.iterdir()
                if path.suffix.lower() in {".pt", ".pth", ".safetensors"}
            ),
            key=_order,
        )
        if not files:
            raise _ArtifactError(
                "missing_checkpoints", "No .pt, .pth, or .safetensors checkpoint files were found"
            )
        if len(files) > _MAX_FILES:
            raise _ArtifactError(
                "scan_limit", "Checkpoint directory exceeds the 128-artifact limit"
            )
    except (_ArtifactError, OSError) as exc:
        result.errors.append(f"Checkpoint directory could not be inspected: {exc}")
        return result
    previous = None
    for index, path in enumerate(files, start=1):
        metadata_file = path.stem.casefold() in {
            "training_stats",
            "training_statistics",
            "trainer_state",
        }
        artifact = ArtifactRecord(
            id=f"checkpoint-{index}",
            kind="training_metrics" if metadata_file else "checkpoint_tensors",
            path=str(path),
            summary={"complete": False, "epoch": _epoch(path)},
        )
        result.artifacts.append(artifact)
        handle = None
        file_findings = []
        try:
            handle, before = _open_local(path, max_checkpoint_bytes)
            try:
                digest = hashlib.sha256()
                size = 0
                while chunk := handle.read(1024 * 1024):
                    size += len(chunk)
                    if size > max_checkpoint_bytes:
                        raise _ArtifactError(
                            "scan_limit", "Checkpoint grew beyond its byte scan limit"
                        )
                    digest.update(chunk)
                _verify_stable(path, handle, before)
                artifact.sha256 = digest.hexdigest()
                artifact.summary["bytes_scanned"] = size
                torch = _adapter("torch")
                loaded = _load(path, handle, max_checkpoint_bytes, torch)
                tensors = None if metadata_file else _state(loaded, torch)
                if tensors is None:
                    artifact.kind = "training_metrics" if metadata_file else "training_metadata"
                    metadata = _metadata(loaded, torch, [0])
                    artifact.summary["metadata"] = metadata
                    if _has_nonfinite_metadata(metadata):
                        file_findings.append(
                            _finding(
                                artifact,
                                "nonfinite_training_metadata",
                                "Saved training metadata contains NaN or infinity",
                                severity="critical",
                            )
                        )
                    if isinstance(metadata, dict) and isinstance(
                        metadata.get("loss_history"), list
                    ):
                        history = metadata["loss_history"]
                        values = [
                            float(item)
                            for item in history
                            if isinstance(item, (int, float)) and not isinstance(item, bool)
                        ]
                        artifact.summary["loss_history"] = history
                        if values:
                            artifact.summary["metrics"] = {
                                "loss": {
                                    "first": values[0],
                                    "latest": values[-1],
                                    "min": min(values),
                                    "max": max(values),
                                    "count": len(values),
                                }
                            }
                            increases = [
                                index
                                for index, (before_loss, after_loss) in enumerate(
                                    pairwise(values), start=1
                                )
                                if before_loss > 0 and after_loss / before_loss > max_loss_ratio
                            ]
                            if increases:
                                file_findings.append(
                                    _finding(
                                        artifact,
                                        "recorded_loss_increase",
                                        "Recorded loss increased beyond the configured ratio; investigate the training cycle",
                                        metrics={
                                            "history_indices": increases[:20],
                                            "max_loss_ratio": max_loss_ratio,
                                        },
                                    )
                                )
                else:
                    summaries = {
                        key: _tensor_summary(tensor, torch) for key, tensor in tensors.items()
                    }
                    numel = sum(item.numel() for item in tensors.values())
                    zeros = sum(item["zero_count"] for item in summaries.values())
                    norm = math.hypot(
                        *(
                            item["finite_l2_norm"]
                            for item in summaries.values()
                            if isinstance(item["finite_l2_norm"], float)
                        )
                    )
                    if any(
                        not isinstance(item["finite_l2_norm"], float) for item in summaries.values()
                    ):
                        norm = math.inf
                    dtype_counts = {}
                    for item in summaries.values():
                        dtype_counts[item["dtype"]] = dtype_counts.get(item["dtype"], 0) + 1
                    artifact.summary.update(
                        tensor_count=len(tensors),
                        numel=numel,
                        dtype_counts=dtype_counts,
                        nonfinite_count=sum(item["nonfinite_count"] for item in summaries.values()),
                        zero_fraction=zeros / numel if numel else None,
                        finite_l2_norm=norm if math.isfinite(norm) else "exceeds_float64_range",
                        tensors=summaries,
                    )
                    invalid = {
                        key: item["nonfinite_count"]
                        for key, item in summaries.items()
                        if item["nonfinite_count"]
                    }
                    if invalid:
                        file_findings.append(
                            _finding(
                                artifact,
                                "nonfinite_checkpoint_tensor",
                                "Checkpoint tensors contain NaN or infinity",
                                severity="critical",
                                metrics={
                                    "nonfinite_count": sum(invalid.values()),
                                    "tensor_names": list(invalid)[:20],
                                },
                            )
                        )
                    if artifact.summary["epoch"] is not None:
                        if previous is not None:
                            file_findings.extend(_compare(previous, artifact, tensors, torch))
                        previous = (artifact, tensors)
                _verify_stable(path, handle, before)
                artifact.summary["complete"] = True
            finally:
                try:
                    _verify_stable(path, handle, before)
                except (_ArtifactError, OSError):
                    artifact.sha256 = None
                    raise
                finally:
                    handle.close()
            result.findings.extend(file_findings)
        except Exception as exc:  # noqa: BLE001 - optional decoder errors must yield incomplete audits
            code = exc.code if isinstance(exc, _ArtifactError) else "checkpoint_inspection_failed"
            message = (
                str(exc)
                if isinstance(exc, _ArtifactError)
                else f"Safe checkpoint inspection failed ({type(exc).__name__}); no unsafe pickle fallback was attempted"
            )
            result.errors.append(f"{artifact.id}: {message}")
            result.findings.append(_finding(artifact, code, message, severity="warning"))
            artifact.summary["complete"] = False
            if artifact.sha256 is None:
                artifact.summary = {"complete": False, "epoch": _epoch(path)}
            if artifact.summary["epoch"] is not None:
                previous = None
    return result
