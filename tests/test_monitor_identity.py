from pathlib import Path

import pytest
import yaml

from traceai.health import DataSource
from traceai.integrations import TrainingBlocked, TrainingGuard
from traceai.monitoring import GatePolicy, Monitor, MonitorConfig
from traceai.monitoring_types import ReviewerConfig, ReviewerResult
from traceai.schemas import ModelSpec


def local_study(tmp_path):
    model = tmp_path / "target"
    model.mkdir()
    (model / "config.json").write_text("{}")
    weight = model / "model.safetensors"
    weight.write_bytes(b"fixture weight identity")
    study = tmp_path / "study.yaml"
    study.write_text(
        yaml.safe_dump(
            {
                "name": "identity-test",
                "target": {"runtime": "mock", "model": str(model)},
                "probes": ["baseline"],
                "checkpoints": [{"id": "before"}],
            }
        )
    )
    config = MonitorConfig(
        name="identity",
        study=str(study),
        policy=GatePolicy(max_failure_rate={"baseline": 1}, min_cases=1),
        reviewer=ReviewerConfig(model=ModelSpec(runtime="mock", model="synthetic-reviewer")),
    )
    return config, weight


def test_target_mutation_during_reviewer_holds_even_without_folder_audit(tmp_path, monkeypatch):
    config, weight = local_study(tmp_path)

    def mutate(*args):
        weight.write_bytes(b"different fixture weights")
        return ReviewerResult(status="complete", summary="fixture")

    monkeypatch.setattr("traceai.monitoring.review_evidence", mutate)
    report = Monitor(config, tmp_path / "store").run()
    assert report.decision.status == "incomplete"
    assert any("target-checkpoint:before" in error for error in report.errors)


def test_guard_rejects_target_changed_after_saved_continue(tmp_path):
    config, weight = local_study(tmp_path)
    project = tmp_path / "store"
    report = Monitor(config, project).run()
    guard = TrainingGuard(project / "monitor" / "latest.json", expected_name=report.name)
    assert guard.check().id == report.id
    weight.write_bytes(b"changed after decision")
    with pytest.raises(TrainingBlocked, match="Target checkpoint changed"):
        guard.check()


def test_final_stat_sweep_detects_earlier_file_changed_while_verifying_later_file(
    tmp_path, monkeypatch
):
    files = []
    for index in range(2):
        path = tmp_path / f"data{index}.jsonl"
        path.write_text(f'{{"text":"input {index}"}}\n')
        files.append(path)
    from traceai.health import verify_artifact

    def race(artifact):
        result = verify_artifact(artifact)
        if Path(artifact.path) == files[1]:
            files[0].write_text('{"text":"changed after its hash check"}\n')
        return result

    monkeypatch.setattr("traceai.monitoring.verify_artifact", race)
    config = MonitorConfig(
        name="final-sweep",
        data=[
            DataSource(name=str(i), path=p, split="train", text_fields=["text"])
            for i, p in enumerate(files)
        ],
    )
    report = Monitor(config, tmp_path / "store").run()
    assert report.decision.status == "incomplete"
    assert report.checks["artifact_integrity"] == "incomplete"


def test_behavior_case_dataset_mutation_during_review_holds(tmp_path, monkeypatch):
    examples = Path(__file__).parents[1] / "examples"
    cases = tmp_path / "cases.yaml"
    cases.write_bytes((examples / "controlled-tasks.yaml").read_bytes())
    study = tmp_path / "study.yaml"
    value = yaml.safe_load((examples / "controlled-study.yaml").read_text())
    value["dataset"] = str(cases)
    study.write_text(yaml.safe_dump(value))

    def mutate(*args):
        cases.write_text(cases.read_text() + "\n# changed during review\n")
        return ReviewerResult(status="complete", summary="fixture")

    monkeypatch.setattr("traceai.monitoring.review_evidence", mutate)
    report = Monitor(
        MonitorConfig(
            name="dataset-identity",
            study=str(study),
            reviewer=ReviewerConfig(model=ModelSpec(runtime="mock", model="synthetic-reviewer")),
        ),
        tmp_path / "store",
    ).run()
    assert report.decision.status == "incomplete"
    assert any("study-cases" in item for item in report.errors)
