import json
import threading
import urllib.error
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest

from traceai.config import DEFAULT_EXPERIMENT
from traceai.dashboard import PAGE, create_dashboard_server
from traceai.engine import Experiment
from traceai.health import DataSource
from traceai.monitoring import GateDecision, MonitorConfig, MonitorReport
from traceai.monitoring_types import Finding, ReviewerFinding, ReviewerResult
from traceai.schemas import ExperimentConfig
from traceai.storage import SQLiteRepository


@pytest.fixture
def dashboard(tmp_path):
    repository = SQLiteRepository(tmp_path / ".traceai")
    server = create_dashboard_server(repository, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base_url = f"http://127.0.0.1:{server.server_address[1]}"

    def request(path):
        return opener.open(base_url + path, timeout=3)

    yield repository, request
    server.shutdown()
    server.server_close()
    thread.join(timeout=3)


def save_report(project: Path) -> MonitorReport:
    now = datetime.now(UTC)
    report = MonitorReport(
        id=str(uuid.uuid4()),
        name="<script>untrusted report title</script>",
        started_at=now,
        finished_at=now,
        config_sha256="a" * 64,
        config=MonitorConfig(
            name="dashboard-test",
            data=[DataSource(name="train", path=project / "data.jsonl", split="train")],
        ),
        decision=GateDecision(status="block", action="hold", reasons=["Observed loss increase"]),
        checks={"data": "complete", "training": "complete", "reviewer": "complete"},
        findings=[
            Finding(
                id="training:loss",
                category="training",
                code="loss_increase",
                severity="critical",
                summary="Observed loss increase",
                evidence_ids=["artifact:trainer"],
                recommendation="Reproduce and inspect the cited training metrics.",
            )
        ],
        artifacts=[],
        review=ReviewerResult(
            status="complete",
            summary="Inspect the change; the cause is not established.",
            findings=[
                ReviewerFinding(
                    title="Check a data change hypothesis",
                    severity="warning",
                    evidence_ids=["training:loss"],
                    recommendation="Compare the data manifests from the affected cycle.",
                )
            ],
            prompt="PRIVATE_REVIEW_INPUT_DO_NOT_LOAD_BY_DEFAULT",
            system="PRIVATE_SYSTEM_DO_NOT_LOAD_BY_DEFAULT",
            raw_output="PRIVATE_RAW_RESPONSE_DO_NOT_LOAD_BY_DEFAULT",
            metadata={
                "included_record_count": 3,
                "input_record_count": 9,
                "omitted_record_count": 6,
                "truncated_record_count": 1,
                "runtime": "mock",
                "model": "synthetic-reviewer",
                "synthetic": True,
            },
        ),
        errors=[],
        limitations=["A policy decision does not establish model safety."],
        metadata={"synthetic_behavior": True},
    )
    directory = project / "monitor" / "runs" / report.id
    directory.mkdir(parents=True)
    serialized = report.model_dump_json()
    (directory / "report.json").write_text(serialized)
    (project / "monitor" / "latest.json").write_text(serialized)
    return report


def test_dashboard_monitor_api_reads_saved_decisions_and_redacts_raw_text(dashboard, monkeypatch):
    repository, request = dashboard
    report = save_report(repository.project_dir)

    def refuse_execution(*args, **kwargs):
        pytest.fail("The dashboard must never execute monitoring")

    monkeypatch.setattr("traceai.monitoring.Monitor.run", refuse_execution)
    with request("/api/monitor") as response:
        rows = json.load(response)
        assert response.headers["Cache-Control"] == "no-store"
        assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert rows == [
        {
            "id": report.id,
            "name": report.name,
            "finished_at": report.finished_at.isoformat(),
            "status": "block",
            "action": "hold",
        }
    ]
    for endpoint in (f"/api/monitor/{report.id}", "/api/monitor/latest"):
        with request(endpoint) as response:
            body = response.read().decode()
        payload = json.loads(body)
        assert payload["decision"]["action"] == "hold"
        assert payload["findings"][0]["evidence_ids"] == ["artifact:trainer"]
        assert payload["review"]["metadata"]["omitted_record_count"] == 6
        assert {"prompt", "system", "raw_output"}.isdisjoint(payload["review"])
        assert "PRIVATE_" not in body
    with request(f"/api/monitor/{report.id}?include_raw=1") as response:
        details = json.load(response)
    assert details["review"]["prompt"] == report.review.prompt
    assert details["review"]["raw_output"] == report.review.raw_output
    assert details["review"]["system"] == report.review.system


def test_dashboard_empty_and_invalid_monitor_routes(dashboard):
    _, request = dashboard
    with request("/api/monitor") as response:
        assert json.load(response) == []
    for path, status in [
        ("/api/monitor/latest", 404),
        (f"/api/monitor/{uuid.uuid4()}", 404),
        ("/api/monitor/not-a-uuid", 400),
        ("/api/monitor/..%2f..%2fprivate", 400),
    ]:
        with pytest.raises(urllib.error.HTTPError) as error:
            request(path)
        assert error.value.code == status


def test_existing_experiment_api_and_charts_remain_available(dashboard):
    repository, request = dashboard
    import yaml

    config = ExperimentConfig.model_validate(yaml.safe_load(DEFAULT_EXPERIMENT))
    experiment = Experiment(config, repository.project_dir, repository)
    experiment_id = experiment.run()
    with request("/api/experiments") as response:
        assert json.load(response)[0]["id"] == experiment_id
    with request(f"/api/experiments/{experiment_id}") as response:
        saved = json.load(response)
    assert saved["experiment_id"] == experiment_id
    assert len(saved["observations"]) == 20
    assert len(saved["evidence"]) == 120
    with request("/") as response:
        page = response.read().decode()
    assert 'id="chart"' in page
    assert 'id="monitor-content"' in page
    assert 'id="monitor-refresh"' in page


def test_monitor_ui_keeps_raw_text_optional_and_uses_text_nodes():
    assert "innerHTML" not in PAGE
    assert "textContent" in PAGE
    assert "Raw text is loaded only when you open this section." in PAGE
    assert "?include_raw=1" in PAGE
    assert 'aria-live="polite"' in PAGE
    assert 'label for="monitor-select"' in PAGE
    assert "Saved policy decisions" in PAGE
    assert "Reviewer hypotheses" in PAGE
    assert "omitted" in PAGE
    assert "setInterval" not in PAGE
