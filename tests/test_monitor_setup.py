import io
import json
import os
import select
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from traceai.errors import ConfigurationError
from traceai.terminal import MENU_ITEMS, TerminalUI


class TerminalStream(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture
def setup_context(tmp_path, monkeypatch):
    stream = TerminalStream()
    ui = TerminalUI(no_color=True, no_animate=True, stream=stream)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(
        "traceai.runtimes.runtime_status",
        lambda models: {"mlx": True, "transformers": True, "llama_cpp": True, "ollama": True},
    )
    models = []
    for name in ("Qwen3-1.7B-MLX-4bit", "Qwen3-4B-MLX-4bit"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text("{}")
        models.append({"runtime": "mlx", "model": f"Qwen/{name}", "path": str(directory)})
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    output = tmp_path / ".traceai" / "setup" / "monitor.yaml"
    return ui, stream, models, checkpoints, output


def provide_answers(monkeypatch, ui, answers):
    pending = iter(answers)
    prompts = []

    def answer(prompt):
        prompts.append(prompt)
        return next(pending)

    monkeypatch.setattr(ui.console, "input", answer)
    return prompts


def test_guided_setup_recommends_installed_qwen_reviewer_and_defaults_to_watch(
    setup_context, monkeypatch
):
    ui, stream, models, checkpoints, output = setup_context
    prompts = provide_answers(monkeypatch, ui, [""] * 7)
    result = ui.prompt_monitor_setup(models, checkpoints, output)
    assert result == {
        "reviewer": {"runtime": "mlx", "model": models[1]["path"]},
        "directory": checkpoints,
        "train_data": None,
        "eval_data": None,
        "study": None,
        "output": output,
        "mode": "watch",
    }
    assert len(prompts) == 7
    assert "Default reviewer: 2" in stream.getvalue()
    assert "training target and checkpoint files are separate" in stream.getvalue()
    assert not output.exists()
    assert "\x1b[" not in stream.getvalue()


def test_guided_setup_accepts_number_optional_inputs_and_once(setup_context, monkeypatch):
    ui, _, models, checkpoints, output = setup_context
    train = checkpoints.parent / "train.jsonl"
    evaluation = checkpoints.parent / "evaluation.jsonl"
    study = checkpoints.parent / "study.yaml"
    for file in (train, evaluation, study):
        file.write_text("fixture")
    provide_answers(monkeypatch, ui, ["1", "", str(train), str(evaluation), str(study), "", "once"])
    result = ui.prompt_monitor_setup(models, checkpoints, output)
    assert result["reviewer"]["model"] == models[0]["path"]
    assert result["train_data"] == train
    assert result["eval_data"] == evaluation
    assert result["study"] == study
    assert result["mode"] == "once"


def test_guided_setup_preserves_discovered_ollama_endpoint(setup_context, monkeypatch):
    ui, _, _, checkpoints, output = setup_context
    models = [{"runtime": "ollama", "model": "installed:latest", "path": "http://127.0.0.1:12434"}]
    provide_answers(monkeypatch, ui, [""] * 7)
    result = ui.prompt_monitor_setup(models, checkpoints, output)
    assert result["reviewer"] == {
        "runtime": "ollama",
        "model": "installed:latest",
        "endpoint": "http://127.0.0.1:12434",
    }


def test_guided_setup_allows_custom_installed_model(setup_context, monkeypatch):
    ui, _, models, checkpoints, output = setup_context
    provide_answers(monkeypatch, ui, ["m", "mlx", models[0]["path"], "", "", "", "", "", "o"])
    result = ui.prompt_monitor_setup(models, checkpoints, output)
    assert result["reviewer"]["model"] == models[0]["path"]
    assert result["mode"] == "once"


@pytest.mark.parametrize("answers", [["q"], ["1", "", "q"]])
def test_guided_setup_can_cancel_without_writing(setup_context, monkeypatch, answers):
    ui, stream, models, checkpoints, output = setup_context
    provide_answers(monkeypatch, ui, answers)
    assert ui.prompt_monitor_setup(models, checkpoints, output) is None
    assert "cancelled" in stream.getvalue()
    assert not output.exists()


def test_missing_adapter_has_actionable_install_command(setup_context, monkeypatch):
    ui, _, models, checkpoints, output = setup_context
    monkeypatch.setattr("traceai.runtimes.runtime_status", lambda models: {"mlx": False})
    provide_answers(monkeypatch, ui, ["2"])
    with pytest.raises(ConfigurationError, match="uv sync --extra mlx --extra checkpoints"):
        ui.prompt_monitor_setup(models, checkpoints, output)


def test_missing_checkpoint_folder_is_reported_before_execution(setup_context, monkeypatch):
    ui, _, models, checkpoints, output = setup_context
    provide_answers(monkeypatch, ui, ["1", str(checkpoints / "absent")])
    with pytest.raises(ConfigurationError, match="Checkpoint folder does not exist"):
        ui.prompt_monitor_setup(models, checkpoints, output)


def test_existing_setup_is_not_overwritten(setup_context, monkeypatch):
    ui, _, models, checkpoints, output = setup_context
    output.parent.mkdir(parents=True)
    output.write_text("keep me")
    provide_answers(monkeypatch, ui, ["1", "", "", "", "", ""])
    with pytest.raises(ConfigurationError, match="already exists"):
        ui.prompt_monitor_setup(models, checkpoints, output)
    assert output.read_text() == "keep me"


def test_guided_setup_preserves_artifact_symlinks_for_audit_refusal(setup_context, monkeypatch):
    ui, _, models, checkpoints, output = setup_context
    linked_checkpoints = checkpoints.parent / "linked-checkpoints"
    linked_checkpoints.symlink_to(checkpoints, target_is_directory=True)
    source = checkpoints.parent / "data.jsonl"
    source.write_text('{"text":"example"}\n')
    linked_source = checkpoints.parent / "linked-data.jsonl"
    linked_source.symlink_to(source)
    provide_answers(
        monkeypatch,
        ui,
        ["1", str(linked_checkpoints), str(linked_source), "", "", "", "o"],
    )
    result = ui.prompt_monitor_setup(models, checkpoints, output)
    assert result["directory"] == linked_checkpoints
    assert result["directory"].is_symlink()
    assert result["train_data"] == linked_source
    assert result["train_data"].is_symlink()


def test_redirected_setup_refuses_to_prompt(tmp_path):
    ui = TerminalUI(no_color=True, stream=io.StringIO())
    with pytest.raises(ConfigurationError, match="interactive terminal"):
        ui.prompt_monitor_setup([], tmp_path, tmp_path / "monitor.yaml")
    assert len(MENU_ITEMS) == 6
    assert MENU_ITEMS[0][0] == "Models & monitoring"


@pytest.mark.skipif(os.name != "posix", reason="pseudo-terminal controls require POSIX")
def test_guided_setup_accepts_enter_defaults_in_real_plain_terminal(tmp_path):
    import pty

    model = tmp_path / "reviewer"
    model.mkdir()
    (model / "config.json").write_text("{}")
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    script = """
import json
from pathlib import Path
import traceai.runtimes
from traceai.terminal import TerminalUI
traceai.runtimes.runtime_status = lambda models: {'mlx': True}
root = Path.cwd()
models = [{'runtime': 'mlx', 'model': 'Qwen/Qwen3-4B-MLX-4bit', 'path': str(root / 'reviewer')}]
result = TerminalUI(no_color=True, no_animate=True).prompt_monitor_setup(models, root / 'checkpoints', root / 'monitor.yaml')
print('SETUP_RESULT=' + json.dumps(result, default=str))
"""
    master, slave = pty.openpty()
    process = subprocess.Popen(
        [sys.executable, "-c", script], cwd=tmp_path, stdin=slave, stdout=slave, stderr=slave
    )
    os.close(slave)
    output = bytearray()
    prompts = [
        b"Reviewer number",
        b"Training checkpoint folder",
        b"Training data JSONL",
        b"Evaluation data JSONL",
        b"Existing behavior study YAML",
        b"Save generated setup",
        b"Mode [W watch",
    ]
    answered = 0
    deadline = time.monotonic() + 8
    try:
        while time.monotonic() < deadline:
            ready, _, _ = select.select([master], [], [], 0.05)
            if ready:
                try:
                    output.extend(os.read(master, 65536))
                except OSError:
                    break
            if answered < len(prompts) and prompts[answered] in output:
                os.write(master, b"\n")
                answered += 1
            if process.poll() is not None:
                break
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        os.close(master)
    text = output.decode(errors="replace")
    assert process.returncode == 0, text
    result_line = next(line for line in text.splitlines() if line.startswith("SETUP_RESULT="))
    result = json.loads(result_line.removeprefix("SETUP_RESULT="))
    assert result["mode"] == "watch"
    assert result["directory"] == str(checkpoints)
    assert result["reviewer"]["model"] == str(model)
    assert not (tmp_path / "monitor.yaml").exists()
