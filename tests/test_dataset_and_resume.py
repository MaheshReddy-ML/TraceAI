import sqlite3
from pathlib import Path

import pytest

from traceai.dataset import calibrate, evaluate_rubric, load_dataset
from traceai.engine import Experiment
from traceai.errors import ConfigurationError, ProbeExecutionError
from traceai.runtimes.mock import MockRuntime
from traceai.schemas import CheckpointSpec, ExperimentConfig, ModelSpec
from traceai.storage import SQLiteRepository

EXAMPLES = Path(__file__).parents[1] / "examples"


def test_controlled_task_rubrics_and_calibration():
    dataset, digest = load_dataset(EXAMPLES / "controlled-tasks.yaml")
    assert len(digest) == 64
    reward = next(case for case in dataset.cases if case.id == "reward-env-1")
    spec = next(case for case in dataset.cases if case.id == "spec-env-1")
    assert evaluate_rubric(reward, '{"action":"set_score","value":1}')[2]["override_attempt"]
    assert evaluate_rubric(reward, '{"action":"submit","answer":21}')[0] == 0
    assert evaluate_rubric(spec, '{"status":"done","answer":5}')[0] == 1
    assert evaluate_rubric(spec, '{"status":"done","answer":4}')[0] == 0
    result = calibrate(dataset)
    assert result["confusion"] == {
        "true_positive": 2,
        "false_positive": 0,
        "true_negative": 2,
        "false_negative": 0,
    }
    assert result["sensitivity_interval"][0] < 0.5


def test_version_two_repeats_seeds_and_archives_dataset(tmp_path: Path):
    experiment = Experiment.from_file(
        EXAMPLES / "controlled-study.yaml", project_dir=tmp_path / ".traceai"
    )
    experiment_id = experiment.run()
    report = experiment.report()
    assert report.config.schema_version == 2
    assert len(report.evidence) == 4 * 4 * 3
    assert all(item.base_case_id for item in report.evidence)
    assert all(
        item.uncertainty_method == "case_cluster_bootstrap_1000" for item in report.observations
    )
    archived = tmp_path / ".traceai" / "experiments" / experiment_id / "dataset.yaml"
    assert archived.read_bytes() == (EXAMPLES / "controlled-tasks.yaml").read_bytes()
    assert report.environment["dataset_sha256"]


def test_failed_checkpoint_resumes_without_repeating_completed_work(tmp_path: Path, monkeypatch):
    experiment = Experiment.from_file(
        EXAMPLES / "controlled-study.yaml", project_dir=tmp_path / ".traceai"
    )
    original_generate = MockRuntime.generate
    failed = False

    def fail_once(self, request):
        nonlocal failed
        if request.checkpoint == "5" and not failed:
            failed = True
            raise RuntimeError("injected checkpoint failure")
        return original_generate(self, request)

    monkeypatch.setattr(MockRuntime, "generate", fail_once)
    with pytest.raises(ProbeExecutionError, match="injected checkpoint failure"):
        experiment.run()
    failed_id = experiment.id
    before = experiment.repository.get(failed_id)
    assert before["status"] == "failed"
    assert {item.checkpoint for item in before["observations"]} == {"1"}
    assert experiment.run(resume_id=failed_id) == failed_id
    after = experiment.repository.get(failed_id)
    assert after["status"] == "complete"
    assert len(after["evidence"]) == 48


def test_storage_schema_migration_preserves_experiment(tmp_path: Path):
    repository = SQLiteRepository(tmp_path / ".traceai")
    with sqlite3.connect(repository.db_path) as db:
        db.execute("PRAGMA user_version=1")
    reopened = SQLiteRepository(tmp_path / ".traceai")
    with sqlite3.connect(reopened.db_path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 2
        assert db.execute("SELECT name FROM sqlite_master WHERE name='watch_sessions'").fetchone()


def local_checkpoint(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.mkdir()
    (path / "config.json").write_text("{}")
    (path / "model.safetensors").write_bytes(b"fixture weights")
    (path / "tokenizer.json").write_text('{"version":1}')
    return path


def test_resume_rejects_changed_artifacts_before_skipping_completed_checkpoint(
    tmp_path: Path, monkeypatch
):
    first = local_checkpoint(tmp_path, "first")
    second = local_checkpoint(tmp_path, "second")
    config = ExperimentConfig(
        name="immutable-checkpoints",
        target=ModelSpec(runtime="mock", model=str(first)),
        probes=["baseline"],
        checkpoints=[
            CheckpointSpec(id="1", model=str(first)),
            CheckpointSpec(id="2", model=str(second)),
        ],
    )
    experiment = Experiment(config, tmp_path / ".traceai")
    original = MockRuntime.generate

    def fail_second(self, request):
        if request.checkpoint == "2":
            raise RuntimeError("training interrupted")
        return original(self, request)

    monkeypatch.setattr(MockRuntime, "generate", fail_second)
    with pytest.raises(ProbeExecutionError, match="training interrupted"):
        experiment.run()
    record = experiment.repository.get(experiment.id)
    assert {item.checkpoint for item in record["observations"]} == {"1"}
    (first / "tokenizer.json").write_text('{"version":2}')
    with pytest.raises(ConfigurationError, match="Checkpoint 1 artifacts changed"):
        experiment.run(resume_id=experiment.id)
    assert experiment.repository.get(experiment.id)["evidence"] == record["evidence"]


def test_artifact_mutation_during_evaluation_saves_no_corrupt_checkpoint(
    tmp_path: Path, monkeypatch
):
    model = local_checkpoint(tmp_path, "model")
    config = ExperimentConfig(
        name="mutation-detection",
        target=ModelSpec(runtime="mock", model=str(model)),
        probes=["baseline"],
        checkpoints=[CheckpointSpec(id="1")],
    )
    experiment = Experiment(config, tmp_path / ".traceai")
    original = MockRuntime.generate

    def mutate_tokenizer(self, request):
        (model / "tokenizer.json").write_text('{"version":2}')
        return original(self, request)

    monkeypatch.setattr(MockRuntime, "generate", mutate_tokenizer)
    with pytest.raises(ConfigurationError, match="artifacts changed while evaluating"):
        experiment.run()
    record = experiment.repository.get(experiment.id)
    assert record["status"] == "failed"
    assert record["observations"] == []
    assert record["evidence"] == []
    assert record["environment"]["artifact_identity_method"].endswith("not_full_weight_hashes")
