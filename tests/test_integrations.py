import json
import sys
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from traceai.health import DataSource
from traceai.integrations import TrainingBlocked, TrainingGuard, trainer_callback
from traceai.monitoring import Monitor, MonitorConfig


def decision_file(tmp_path):
    data = tmp_path / "train.jsonl"
    data.write_text('{"text":"independent record"}\n')
    report = Monitor(
        MonitorConfig(
            name="training-cycle",
            data=[DataSource(name="train", path=data, split="train", text_fields=["text"])],
        ),
        tmp_path / "store",
    ).run()
    path = tmp_path / "store" / "monitor" / "latest.json"
    return path, report


def test_training_guard_allows_only_current_matching_continue(tmp_path):
    path, report = decision_file(tmp_path)
    guard = TrainingGuard(
        path, expected_name=report.name, expected_config_sha256=report.config_sha256
    )
    assert guard.check().id == report.id
    with pytest.raises(TrainingBlocked, match="different monitor"):
        TrainingGuard(path, expected_name="other-cycle").check()
    with pytest.raises(TrainingBlocked, match="configuration differs"):
        TrainingGuard(path, expected_name=report.name, expected_config_sha256="wrong").check()


@pytest.mark.parametrize(
    "mutation", ["stale", "future", "hold", "malformed", "missing", "incoherent"]
)
def test_training_guard_holds_on_invalid_or_blocked_decisions(tmp_path, mutation):
    path, report = decision_file(tmp_path)
    value = json.loads(path.read_text())
    if mutation in {"stale", "future"}:
        value["finished_at"] = (
            datetime.now(UTC) + timedelta(seconds=600 if mutation == "future" else -600)
        ).isoformat()
    elif mutation == "hold":
        value["decision"] = {
            "status": "block",
            "action": "hold",
            "reasons": ["Failure rate exceeded"],
        }
    elif mutation == "incoherent":
        value["decision"] = {"status": "block", "action": "continue", "reasons": []}
    if mutation == "missing":
        path.unlink()
    else:
        path.write_text("broken" if mutation == "malformed" else json.dumps(value))
    with pytest.raises(TrainingBlocked):
        TrainingGuard(path, expected_name=report.name).check()


def test_trainer_callback_checks_before_training_and_stops_at_step_boundaries(
    tmp_path, monkeypatch
):
    path, report = decision_file(tmp_path)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(TrainerCallback=object))
    guard = TrainingGuard(path, expected_name=report.name)
    callback = trainer_callback(guard, every_n_steps=2)
    control = SimpleNamespace(should_training_stop=False)
    assert callback.on_train_begin(None, None, control) is control
    path.unlink()
    callback.on_step_end(None, SimpleNamespace(global_step=1), control)
    assert not control.should_training_stop
    callback.on_step_end(None, SimpleNamespace(global_step=2), control)
    assert control.should_training_stop and callback.last_block_reason
    with pytest.raises(TrainingBlocked):
        callback.on_train_begin(None, None, control)


def test_training_guard_holds_when_audited_data_changes_after_pass(tmp_path):
    path, report = decision_file(tmp_path)
    (tmp_path / "train.jsonl").write_text('{"text":"a changed input"}\n')
    with pytest.raises(TrainingBlocked, match="artifact changed"):
        TrainingGuard(path, expected_name=report.name).check()
