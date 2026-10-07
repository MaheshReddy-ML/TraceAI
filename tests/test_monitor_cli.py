import json
import subprocess
import sys


def command(tmp_path, *args):
    return subprocess.run(
        [sys.executable, "-m", "traceai.cli", "--project", str(tmp_path / "store"), *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )


def test_monitor_cli_demo_gate_json_reports_and_no_overwrite(tmp_path):
    config = str(tmp_path / "monitor.yaml")
    result = command(tmp_path, "monitor", "init", "--path", config, "--json")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["synthetic"]
    validation = command(tmp_path, "monitor", "validate", config, "--json")
    assert validation.returncode == 0, validation.stderr
    assert not (tmp_path / "store").exists()
    run = command(tmp_path, "monitor", "run", config, "--json")
    assert run.returncode == 10, run.stderr
    payload = json.loads(run.stdout)
    assert payload["decision"] == {
        "status": "block",
        "action": "hold",
        "reasons": payload["decision"]["reasons"],
    }
    assert payload["review"]["status"] == "complete"
    saved = command(tmp_path, "monitor", "report", payload["id"], "--json")
    assert saved.returncode == 0 and json.loads(saved.stdout) == payload
    rows = command(tmp_path, "monitor", "list", "--json")
    assert json.loads(rows.stdout)["reports"][0]["id"] == payload["id"]
    plain = command(tmp_path, "monitor", "report", "--no-color")
    assert "BLOCK" in plain.stdout and "\x1b[" not in plain.stdout
    duplicate = command(tmp_path, "monitor", "init", "--path", config)
    assert duplicate.returncode == 2


def test_monitor_cli_missing_reviewer_returns_saved_incomplete(tmp_path):
    data = tmp_path / "data.jsonl"
    data.write_text('{"text":"one valid input"}\n')
    config = tmp_path / "monitor.yaml"
    config.write_text(
        f"name: missing-reviewer\ndata:\n  - name: train\n    split: train\n    path: {data}\nreviewer:\n  model:\n    runtime: unavailable_plugin\n    model: local\n"
    )
    result = command(tmp_path, "monitor", "run", str(config), "--json")
    assert result.returncode == 11, result.stderr
    payload = json.loads(result.stdout)
    assert payload["decision"]["action"] == "hold"
    assert payload["review"]["status"] == "failed"
    assert (tmp_path / "store" / "monitor" / "latest.json").is_file()


def test_model_selection_requires_terminal_and_json_stays_list_only(tmp_path):
    result = command(tmp_path, "models", "--select")
    assert result.returncode == 2 and "needs a terminal" in result.stderr
    result = command(tmp_path, "models", "--json")
    assert result.returncode == 0 and isinstance(json.loads(result.stdout)["models"], list)


def test_checkpoint_init_does_not_create_mock_target(tmp_path):
    root = tmp_path / "weights"
    root.mkdir()
    config = tmp_path / "monitor.yaml"
    result = command(
        tmp_path,
        "monitor",
        "init",
        "--path",
        str(config),
        "--checkpoints",
        str(root),
        "--reviewer-runtime",
        "mock",
        "--reviewer-model",
        "synthetic-reviewer",
        "--json",
    )
    assert result.returncode == 0, result.stderr
    import yaml

    value = yaml.safe_load(config.read_text())
    assert value["study"] is None and value["checkpoint_directory"] == str(root)
    assert not (tmp_path / "monitor-study.yaml").exists()


def test_report_ids_cannot_traverse_storage(tmp_path):
    result = command(tmp_path, "monitor", "report", "../../secret", "--json")
    assert result.returncode == 2
    assert json.loads(result.stderr)["error"] == "ConfigurationError"
