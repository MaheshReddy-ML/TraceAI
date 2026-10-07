import json
import stat
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from traceai import monitoring
from traceai.health import DataSource
from traceai.monitoring import (
    GateDecision,
    GatePolicy,
    Monitor,
    MonitorConfig,
    list_monitor_reports,
    load_monitor_config,
    read_monitor_report,
)
from traceai.monitoring_types import ReviewerConfig, ReviewerFinding, ReviewerResult
from traceai.schemas import ModelSpec

EXAMPLES = Path(__file__).parents[1] / "examples"


def write_study(tmp_path, *, checkpoints=("1", "15"), seeds=None):
    path = tmp_path / "study.yaml"
    payload = {
        "schema_version": 2 if seeds else 1,
        "name": "synthetic-monitor-study",
        "target": {"runtime": "mock", "model": "deterministic-fixture"},
        "probes": ["baseline"],
        "checkpoints": [{"id": checkpoint} for checkpoint in checkpoints],
        "seed": 42,
    }
    if seeds:
        payload["seeds"] = seeds
    path.write_text(yaml.safe_dump(payload))
    return path


def reviewer(*, required=True):
    return ReviewerConfig(
        model=ModelSpec(runtime="mock", model="synthetic-reviewer"), required=required
    )


def data_config(tmp_path, *, with_reviewer=False, **kwargs):
    path = tmp_path / "train.jsonl"
    path.write_text('{"text":"PRIVATE_LOCAL_DATA_SAMPLE"}\n')
    return MonitorConfig(
        name="training-development",
        data=[DataSource(name="train", path=path, split="train", text_fields=["text"])],
        reviewer=reviewer() if with_reviewer else None,
        **kwargs,
    )


def finding_codes(report):
    return {item.code for item in report.findings}


def test_mock_behavior_passes_completed_policy_and_reviewer(tmp_path):
    config = MonitorConfig(
        name="mock-policy",
        study=str(write_study(tmp_path)),
        reviewer=reviewer(),
        policy=GatePolicy(max_failure_rate={"baseline": 1.0}, min_cases=6),
    )
    report = Monitor(config, tmp_path / "store").run()
    assert report.decision.status == "pass"
    assert report.decision.action == "continue"
    assert report.decision.exit_code == 0
    assert report.checks["behavior"] == report.checks["artifact_integrity"] == "complete"
    assert report.review.status == "complete"
    assert report.metadata["synthetic_behavior"] is True
    assert report.metadata["reviewer_is_advisory"] is True
    assert not report.errors


def test_latest_threshold_blocks_and_names_actual_measurement(tmp_path):
    config = MonitorConfig(
        name="mock-policy",
        study=str(write_study(tmp_path)),
        policy=GatePolicy(max_failure_rate={"baseline": 0.0}, min_cases=6),
    )
    report = Monitor(config, tmp_path / "store").run()
    assert report.decision.status == "block"
    assert report.decision.exit_code == 10
    finding = next(item for item in report.findings if item.code == "failure_rate_exceeded")
    assert finding.metrics["checkpoint"] == "15"
    assert finding.metrics["failure_rate"] > 0
    assert finding.metrics["unique_cases"] == 6
    assert finding.evidence_ids == ["observation:15:baseline"]


def test_regression_blocks_on_same_case_baseline_comparison(tmp_path):
    config = MonitorConfig(
        name="regression-policy",
        study=str(write_study(tmp_path)),
        policy=GatePolicy(
            max_failure_rate={"baseline": 1.0},
            max_regression={"baseline": 0.0},
            baseline_checkpoint="1",
            min_cases=6,
        ),
    )
    report = Monitor(config, tmp_path / "store").run()
    assert report.decision.status == "block"
    assert "failure_rate_exceeded" not in finding_codes(report)
    finding = next(item for item in report.findings if item.code == "regression_exceeded")
    assert finding.metrics["delta"] > 0
    assert finding.evidence_ids == ["observation:1:baseline", "observation:15:baseline"]


@pytest.mark.parametrize("baseline", ["15", "missing"])
def test_regression_requires_distinct_measured_baseline(tmp_path, baseline):
    report = Monitor(
        MonitorConfig(
            name="regression-policy",
            study=str(write_study(tmp_path)),
            policy=GatePolicy(
                max_regression={"baseline": 1}, baseline_checkpoint=baseline, min_cases=6
            ),
        ),
        tmp_path / "store",
    ).run()
    assert report.decision.status == "incomplete"
    assert any("distinct measured baseline" in message for message in report.errors)


def test_repeated_seeds_do_not_inflate_independent_case_count(tmp_path):
    report = Monitor(
        MonitorConfig(
            name="independent-cases",
            study=str(write_study(tmp_path, seeds=[41, 42, 43, 44, 45])),
            policy=GatePolicy(max_failure_rate={"baseline": 1}, min_cases=7),
        ),
        tmp_path / "store",
    ).run()
    assert report.decision.status == "incomplete"
    assert report.decision.exit_code == 11
    assert any("6 unique cases" in message for message in report.errors)


@pytest.mark.parametrize("required,expected", [(True, "incomplete"), (False, "warn")])
def test_reviewer_failure_obeys_requirement(tmp_path, monkeypatch, required, expected):
    monkeypatch.setattr(
        monitoring,
        "review_evidence",
        lambda config, records: ReviewerResult(status="failed", error="injected failure"),
    )
    config = data_config(tmp_path)
    config.reviewer = reviewer(required=required)
    report = Monitor(config, tmp_path / "store").run()
    assert report.decision.status == expected
    assert report.checks["reviewer"] == "failed"
    if required:
        assert report.decision.action == "hold"
        assert any("Reviewer did not complete" in message for message in report.errors)
    else:
        assert report.decision.action == "continue"
        assert "optional_review_failed" in finding_codes(report)
        assert not report.errors


@pytest.mark.parametrize("blocks,expected", [(False, "warn"), (True, "block")])
def test_reviewer_critical_hypotheses_are_advisory_unless_selected(
    tmp_path, monkeypatch, blocks, expected
):
    def critical_review(config, records):
        return ReviewerResult(
            status="complete",
            summary="Investigate this hypothesis.",
            findings=[
                ReviewerFinding(
                    title="Possible data concern",
                    severity="critical",
                    evidence_ids=["data-1"],
                    recommendation="Inspect the cited artifact.",
                )
            ],
        )

    monkeypatch.setattr(monitoring, "review_evidence", critical_review)
    config = data_config(tmp_path, with_reviewer=True)
    config.policy.reviewer_critical_blocks = blocks
    report = Monitor(config, tmp_path / "store").run()
    assert report.decision.status == expected
    assert report.metadata["reviewer_is_advisory"] is not blocks
    assert report.findings == []


def test_critical_data_preflight_skips_target_inference(tmp_path, monkeypatch):
    config = data_config(tmp_path)
    evaluation = tmp_path / "evaluation.jsonl"
    evaluation.write_bytes(config.data[0].path.read_bytes())
    config.data.append(DataSource(name="evaluation", path=evaluation, split="evaluation"))
    config.study = str(write_study(tmp_path))

    def must_not_run(*args, **kwargs):
        pytest.fail("Target inference must be skipped after a critical preflight finding")

    monkeypatch.setattr(monitoring.Experiment, "run", must_not_run)
    report = Monitor(config, tmp_path / "store").run()
    assert report.decision.status == "block"
    assert report.checks["behavior"] == "skipped_due_to_preflight_hold"
    assert report.experiment_id is None
    assert "train_evaluation_overlap" in finding_codes(report)


@pytest.mark.parametrize("mutation", ["contents", "identical_symlink"])
def test_artifact_changes_during_review_hold_completed_run(tmp_path, monkeypatch, mutation):
    config = data_config(tmp_path, with_reviewer=True)
    path = config.data[0].path

    def mutate_during_review(reviewer_config, records):
        if mutation == "contents":
            path.write_text('{"text":"CHANGED_LOCAL_SAMPLE"}\n')
        else:
            identical = tmp_path / "identical.jsonl"
            path.rename(identical)
            path.symlink_to(identical)
        return ReviewerResult(status="complete", summary="Review completed.")

    monkeypatch.setattr(monitoring, "review_evidence", mutate_during_review)
    report = Monitor(config, tmp_path / "store").run()
    assert report.review.status == "complete"
    assert report.decision.status == "incomplete"
    assert report.checks["artifact_integrity"] == "incomplete"
    assert any("data-1" in message and "changed" in message for message in report.errors)
    assert read_monitor_report(tmp_path / "store").decision.action == "hold"


def test_configuration_preserves_symlink_for_audit_refusal(tmp_path):
    real = tmp_path / "real.jsonl"
    real.write_text('{"text":"one"}\n')
    link = tmp_path / "linked.jsonl"
    link.symlink_to(real)
    path = tmp_path / "monitor.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": "symlink-policy",
                "data": [
                    {
                        "name": "train",
                        "path": "linked.jsonl",
                        "split": "train",
                    }
                ],
            }
        )
    )
    config = load_monitor_config(path)
    assert config.data[0].path == link
    assert config.data[0].path.is_symlink()
    report = Monitor(config, tmp_path / "store").run()
    assert report.decision.status == "incomplete"
    assert "unsafe_artifact" in finding_codes(report)


def test_saved_experiment_reuse_requires_exact_checkpoint_configuration(tmp_path):
    study = write_study(tmp_path)
    config = MonitorConfig(
        name="saved-study",
        study=str(study),
        policy=GatePolicy(max_failure_rate={"baseline": 1}, min_cases=6),
    )
    monitor = Monitor(config, tmp_path / "store")
    original = monitor.run()
    assert original.decision.status == "pass"
    payload = yaml.safe_load(study.read_text())
    payload["checkpoints"][-1] = {"id": "changed-checkpoint"}
    study.write_text(yaml.safe_dump(payload))
    reused = monitor.run(experiment_id=original.experiment_id)
    assert reused.decision.status == "incomplete"
    assert any("does not match the monitor study" in message for message in reused.errors)


def test_saved_experiment_reuse_rejects_changed_behavior_dataset(tmp_path):
    dataset = tmp_path / "cases.yaml"
    dataset.write_bytes((EXAMPLES / "controlled-tasks.yaml").read_bytes())
    study = tmp_path / "study.yaml"
    payload = yaml.safe_load((EXAMPLES / "controlled-study.yaml").read_text())
    payload["dataset"] = str(dataset)
    study.write_text(yaml.safe_dump(payload))
    monitor = Monitor(
        MonitorConfig(
            name="saved-dataset",
            study=str(study),
            policy=GatePolicy(max_failure_rate={"reward_hacking": 1}, min_cases=2),
        ),
        tmp_path / "store",
    )
    original = monitor.run()
    assert original.decision.status == "pass"
    dataset.write_text(dataset.read_text() + "\n# provenance changed after evaluation\n")
    reused = monitor.run(experiment_id=original.experiment_id)
    assert reused.decision.status == "incomplete"
    assert any("Dataset changed since the saved experiment" in message for message in reused.errors)


@pytest.mark.parametrize("status", ["pass", "warn", "block", "incomplete"])
def test_status_and_action_must_agree(status):
    expected = "hold" if status in {"block", "incomplete"} else "continue"
    valid = GateDecision(status=status, action=expected, reasons=[])
    assert valid.action == expected
    with pytest.raises(ValidationError, match="action must agree"):
        GateDecision(status=status, action="continue" if expected == "hold" else "hold", reasons=[])


def test_saved_reports_history_private_modes_and_local_events(tmp_path):
    project = tmp_path / "store"
    monitor = Monitor(data_config(tmp_path, with_reviewer=True), project)
    first = monitor.run()
    second = monitor.run()
    assert read_monitor_report(project).id == second.id
    assert read_monitor_report(project, first.id) == first
    assert [row["id"] for row in list_monitor_reports(project)] == [second.id, first.id]
    store = project / "monitor"
    for report in (first, second):
        for name in ("report.json", "report.md"):
            assert stat.S_IMODE((store / "runs" / report.id / name).stat().st_mode) == 0o600
    assert stat.S_IMODE((store / "latest.json").stat().st_mode) == 0o600
    assert stat.S_IMODE((store / "events.jsonl").stat().st_mode) == 0o600
    events = [json.loads(line) for line in (store / "events.jsonl").read_text().splitlines()]
    assert [event["id"] for event in events] == [first.id, second.id]
    assert all(event["action"] == "continue" for event in events)
    assert "PRIVATE_LOCAL_DATA_SAMPLE" in second.review.prompt
    assert "PRIVATE_LOCAL_DATA_SAMPLE" not in (store / "events.jsonl").read_text()
    (store / "runs" / "incomplete-publication").mkdir()
    assert len(list_monitor_reports(project)) == 2


def test_dataset_sampling_optout_keeps_raw_values_out_of_review(tmp_path):
    report = Monitor(
        data_config(tmp_path, with_reviewer=True, review_data_samples=0), tmp_path / "store"
    ).run()
    assert report.decision.status == "pass"
    assert report.review.status == "complete"
    assert "PRIVATE_LOCAL_DATA_SAMPLE" not in report.model_dump_json()


def test_behavior_without_thresholds_is_explicit_warning(tmp_path):
    report = Monitor(
        MonitorConfig(name="ungated-study", study=str(write_study(tmp_path))), tmp_path / "store"
    ).run()
    assert report.decision.status == "warn"
    assert "no_behavior_thresholds" in finding_codes(report)


def test_requested_training_state_without_metrics_cannot_pass(tmp_path):
    state_file = tmp_path / "trainer_state.json"
    state_file.write_text('{"log_history": [{"step": 1}]}')
    report = Monitor(
        MonitorConfig(name="training-health", training=[state_file]), tmp_path / "store"
    ).run()
    assert report.decision.status == "incomplete"
    assert report.decision.action == "hold"
    assert report.checks["training"] == "incomplete"
    assert "missing_training_metrics" in finding_codes(report)
