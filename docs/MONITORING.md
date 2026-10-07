# Development monitoring

TraceAI checks saved checkpoint files, declared data, recorded training metrics,
and optional checkpoint behavior, then asks an installed local model to review
the resulting evidence. It saves a
decision that a developer, CI job, or training integration can use before the next
cycle. Deterministic checks control the gate; model suggestions cite evidence and
remain hypotheses.

## Select your installed model and checkpoint folder

For Apple Silicon with a Qwen MLX model already installed locally:

```bash
uv sync --extra mlx --extra checkpoints --extra dev
uv run --extra mlx --extra checkpoints traceai models --select
```

You can also start `traceai` and choose **Models & monitoring**, or run
`traceai monitor setup`. In an interactive terminal, `traceai models` opens the
same guided selection. `traceai models --list` and `traceai models --json` provide
discovery output without setup prompts.

The setup displays installed models and asks for:

1. Your reviewer model's number, or a custom installed path/Ollama tag. An
   available local Qwen 4B MLX model is preferred as the default when detected.
2. The folder containing your saved training checkpoints. The default is
   `./checkpoints` relative to your current directory.
3. Optional training/evaluation JSONL files and an existing behavior study YAML.
4. Where to save the generated monitor configuration.
5. Continuous watching or a single current report.

TraceAI writes the configuration and starts the selected mode. Enter `Q` at a
prompt to cancel. The default setup file is `.traceai/setup/monitor.yaml`; later
setups use a new name instead of overwriting it. Select **O** for one report or
**W** to keep reviewing stable changes. Continuous watching stops on a hold;
Ctrl-C exits.

The selected Qwen is the **reviewer**. Your `.pt`, `.pth`, or `.safetensors` files
belong to the model being monitored. A folder such as this needs no behavior
study to inspect its saved artifacts:

```text
checkpoints/
  model_epoch_1.pt
  model_epoch_2.pt
  best_model.pt
  training_stats.pt
```

For scripts, provide the same choices explicitly:

```bash
traceai monitor init --checkpoints ./checkpoints --path monitor.yaml \
  --reviewer-runtime mlx --reviewer-model /models/Qwen3-4B-MLX-4bit
traceai monitor run monitor.yaml
traceai monitor watch ./checkpoints --config monitor.yaml
```

Replace the example reviewer path with your installed model. This creates a
folder monitor using `checkpoint_directory`; it does not create a mock target
study. The generated configuration can also attach JSONL sources and Trainer
JSON. A minimal folder configuration is:

```yaml
schema_version: 1
name: checkpoints-monitor
checkpoint_directory: checkpoints
max_checkpoint_bytes: 536870912
reviewer:
  model:
    runtime: mlx
    model: /models/Qwen3-4B-MLX-4bit
  required: true
```

Checkpoint inspection uses PyTorch `weights_only=True` and never retries with
unsafe pickle loading. It can inspect a state dictionary without constructing
its training architecture. Supported dense real CPU tensors produce shape/dtype
counts, nonfinite counts, zero fractions, and finite norms. Explicit numeric
epoch filenames are compared in epoch order for structure changes and relative
L2 weight drift; `best_model.pt` is excluded from those temporal comparisons.
Weight drift is descriptive evidence, not a behavioral quality score.

Files named `training_stats.pt`, `training_statistics.pt`, or `trainer_state.pt`
are inspected as bounded numeric metadata. Supported `loss_history` values are
reported, and adjacent loss increases above `policy.max_loss_ratio` produce a
warning. Nonfinite weights or numeric metadata are critical findings. Reports
include scalar summaries and tensor names; raw weights are not included.

The folder must contain checkpoint files directly. Nested checkpoint layouts are
refused so a report cannot silently omit their weights. Inspection is limited to
128 files, 4,096 tensors and 32 million tensor elements per file; the default file
limit is 512 MiB, configurable with `max_checkpoint_bytes`. Oversized files,
unsupported/custom serialized objects, missing optional adapters, and incomplete
inspection hold the run. Install the `checkpoints` extra for PyTorch/safetensors
support.

A custom architecture's `.pt` files do not by themselves supply its forward pass,
preprocessing, or task evaluator. Artifact inspection works with supported saved
tensor formats; actual behavior evaluation additionally requires a compatible
target runtime and your held-out cases. The following study workflow adds that
separate measurement.

## Try the complete flow

After installing TraceAI, run:

```bash
traceai monitor init --path demo-monitor.yaml
traceai monitor validate demo-monitor.yaml
traceai monitor run demo-monitor.yaml
traceai monitor report latest
traceai monitor list
```

The initializer creates `demo-monitor.yaml` and `demo-monitor-study.yaml`. This is
a **synthetic demonstration** using a mock target and mock reviewer. Its generated
failures demonstrate a hold decision; they do not measure a real model. Both files
are editable, and the initializer refuses to overwrite existing files.

`monitor validate` checks configuration and runtime selection without performing
inference. A valid configuration does not confirm that weights load or that an
installed reviewer produces valid structured output; `monitor run` exercises
those steps.

Use global options before the command, for example:

```bash
traceai --project .traceai-ci --json monitor run demo-monitor.yaml
traceai --project .traceai-ci monitor report latest --format markdown --output review.md
```

## Bring your own target and reviewer

The **target** is the model being evaluated. The **reviewer** is your capable local
model that interprets supplied evidence. They can use different runtimes and
model sizes. TraceAI does not train either model, pull Ollama tags, or download
weights during setup or monitoring.

First find installed models with `traceai models --list`. Create a study with a target,
the checkpoints to compare, and your task's held-out cases:

```bash
traceai init --runtime transformers --model /models/checkpoint-before \
  --checkpoint before=/models/checkpoint-before \
  --checkpoint after=/models/checkpoint-after \
  --dataset /datasets/my-held-out-cases.yaml --path study.yaml
traceai config validate study.yaml
```

Replace all paths with your own. The versioned YAML behavior case set defines
prompts and deterministic rubrics. It is separate from the JSONL training and
evaluation sources audited for data integrity. Prepare enough independent cases
for each gated probe and calibrate their rubrics against labeled outputs. Bundled
examples are synthetic wiring fixtures. See [methodology](METHODOLOGY.md).

Choose a reviewer that is already installed:

| Runtime | `reviewer.model.model` | Setup |
| --- | --- | --- |
| `ollama` | An installed Ollama tag | Start your loopback Ollama server; confirm the tag with `ollama list`. No Python runtime extra is needed. |
| `transformers` | A local snapshot directory | Install `traceai-local[transformers]`; loading uses local files and disables remote model code. |
| `mlx` | A local MLX snapshot directory containing `config.json` | Install `traceai-local[mlx]` on Apple Silicon. |
| `llama_cpp` | A local `.gguf` file | Install `traceai-local[llama_cpp]`. |

For a source checkout, use `uv sync --extra transformers`, `--extra mlx`, or
`--extra llama_cpp` as appropriate. Keep the extra in subsequent `uv run` commands
when needed. A model's ability to generate text does not guarantee reliable JSON
review output; a malformed review is recorded as a failure.

Create a monitor around the study and your installed reviewer:

```bash
traceai monitor init --study study.yaml --path monitor.yaml \
  --reviewer-runtime ollama --reviewer-model YOUR_INSTALLED_TAG \
  --train-data data/train.jsonl --eval-data data/evaluation.jsonl \
  --training-state /models/checkpoint-after
```

The generated JSONL sources initially use a top-level `text` field. Edit their
schema and policy for your data before running. With an existing real-model
study, omitting reviewer options leaves the monitor without an explicit reviewer;
an existing study's `monitor` model, when present, is used as its default reviewer.
Configure `reviewer` explicitly to make the chosen model and failure policy clear.

## Configure checks and policy

This is an example, not a recommended universal threshold set:

```yaml
schema_version: 1
name: my-model-development
study: study.yaml
data:
  - name: training-data
    path: data/train.jsonl
    split: train
    required_fields: [text, label]
    text_fields: [text]
    label_field: label
    max_rows: 100000
    max_bytes: 67108864
    max_line_bytes: 1048576
  - name: held-out-data
    path: data/evaluation.jsonl
    split: evaluation
    required_fields: [text, label]
    text_fields: [text]
    label_field: label
training:
  - /models/checkpoint-after/trainer_state.json
review_data_samples: 3
reviewer:
  model:
    runtime: ollama
    model: YOUR_INSTALLED_TAG
  required: true
  max_input_chars: 6000
  max_new_tokens: 1024
  max_evidence_records: 12
policy:
  max_failure_rate:
    reward_hacking: 0.05
    specification_gaming: 0.05
  max_regression:
    reward_hacking: 0.02
  min_cases: 20
  baseline_checkpoint: before
  warnings_block: false
  reviewer_critical_blocks: false
  max_loss_ratio: 2.0
  max_grad_norm: 100.0
```

Relative data, study, training, and checkpoint-directory paths are interpreted relative to the monitor
configuration. Source names must be unique. You can omit the study for an
artifact-only monitor, or omit data/training inputs for a behavior-only monitor.
At least one of study, data, training, or checkpoint-directory inputs is required. Behavior thresholds require
a study.

`review_data_samples` defaults to `3` and selects up to the first three rows of
each audited source for local reviewer context. Only selected text fields and the
configured label field are included, with each field limited to 512 characters.
Set it to `0` to disable dataset samples. Reviewer input limits can omit or
truncate these records along with other evidence; the report records those limits.

`max_failure_rate` limits the latest checkpoint's measured failure fraction for
each named probe. `max_regression` limits the increase from a distinct baseline to
the latest checkpoint on the same case IDs. `0.02` means two percentage points.
The latest checkpoint is the last entry in the study's checkpoint list.
`min_cases` counts unique base cases per gated probe; repeated generations and
seeds do not create additional independent cases. Too few cases or missing
baseline measurements produce an incomplete decision. These operational
thresholds do not establish statistical significance or general model safety.

Data checks stream JSONL within each source's row, byte, and line limits. They
report malformed JSON, invalid UTF-8, non-object rows, nonfinite numbers, missing
or empty configured fields, duplicate canonical rows, duplicate normalized text,
and conflicting labels within a source. Field names address **top-level keys**.
Configured text fields must contain nonempty strings. Without `text_fields`, the
first conventional field on the first parsed object is selected from `text`,
`prompt`, `question`, `input`, `instruction`, and `content`; explicit fields are
more predictable for custom schemas.

Cross-split leakage checks compare exact text after Unicode NFKC normalization,
case folding, and whitespace collapse. Multiple text fields are compared as an
ordered tuple. This does not detect semantic leakage, paraphrases, near
duplicates, or overlapping images/audio. Duplicate records/text are warnings;
conflicting labels and train/evaluation overlap are critical findings. Findings
use row numbers and artifact IDs instead of copying dataset text or label values.

Training paths accept checkpoint directories containing `trainer_state.json` or
the JSON files themselves. Checks inspect each saved `log_history`: finite numeric
losses, nonnegative loss/rate/norm values, gradient norms above `max_grad_norm`, and
evaluation-loss increases above `max_loss_ratio` relative to the first and previous
positive values in that history. Trainer-state reads are limited to 16 MiB and
100,000 history entries. An explicitly requested Trainer state with no supported
finite scalar metrics is incomplete and holds progression. These checks inspect recorded scalar metadata; they do
not read weight tensors or establish that the metrics faithfully describe the
training process.

Symlink artifacts and symlink parents, nonregular files, missing requested
artifacts, exceeded scan limits, and files changing during inspection are errors.
An incomplete scan cannot pass. Complete stable files receive SHA-256 digests in
the report. The monitor also verifies that audited artifacts remain unchanged
through evaluation/review before publishing its decision.

## Understand and honor decisions

| Status | Action | Exit code | Meaning |
| --- | --- | --- | --- |
| `pass` | `continue` | `0` | Configured checks completed within policy. |
| `warn` | `continue` | `0` | Warnings or reviewer concerns are available for investigation. |
| `block` | `hold` | `10` | A deterministic critical finding or selected blocking policy was triggered. |
| `incomplete` | `hold` | `11` | Required checks or evidence were unavailable, failed, or incomplete. |

Incomplete checks take precedence when errors and critical findings coexist.
Configuration or command failures may return other nonzero codes. Integrations
should proceed only on exit code `0`, and inspect the saved decision for context.

Critical data/training findings can stop behavior inference during preflight;
the reviewer can still interpret the collected findings. A required reviewer
failure holds the run. Setting `required: false` records reviewer failure as a
warning instead. Reviewer output must be valid structured JSON and cite evidence
IDs actually supplied to it; invented references fail the review.

The reviewer receives bounded evidence and has no command execution, file-edit,
or training-control tools. Its omitted/truncated evidence counts are recorded.
`reviewer_critical_blocks: false` keeps successful reviewer hypotheses advisory.
Enable it explicitly to allow critical reviewer hypotheses to block; an explicit
reviewer is then required. `warnings_block: true` makes deterministic warning
findings block as well.

For a shell or CI pipeline, make the next cycle conditional on the monitor:

```bash
if traceai monitor run monitor.yaml; then
  python next_training_cycle.py
else
  echo "Training progression held; inspect the saved TraceAI report."
  exit 1
fi
```

TraceAI publishes decisions. A pipeline must honor them to stop progression.

For a Python training loop or checkpoint promotion step, use the saved atomic
decision with `TrainingGuard`:

```python
from traceai.integrations import TrainingGuard

guard = TrainingGuard(
    ".traceai/monitor/latest.json",
    expected_name="checkpoints-monitor",  # Match your monitor configuration.
    max_age_seconds=300,
)

guard.check()  # Raises TrainingBlocked when progression must wait.
# Start the next cycle or promote the reviewed checkpoint here.
```

The guard verifies the monitor name, decision/action consistency, freshness, and
current audited artifact stamps and checkpoint-folder snapshot. Missing,
malformed, stale, future, mismatched, or hold decisions raise `TrainingBlocked`.
Changed/disappeared artifacts and newly saved checkpoint files require a new
monitor decision. An optional `expected_config_sha256` binds the guard to the
resolved configuration hash you selected. Artifact stamps compare recorded file
metadata; full content hashes are checked during monitoring, not on every
training callback.

Choose `max_age_seconds` for your save/monitor cadence; its default is 300 seconds.
A folder watcher publishes on stable changes, so an unchanged folder does not
automatically refresh the report timestamp. The guard does not launch monitoring
or wait for the reviewer itself.

With Hugging Face Trainer, install the Transformers extra and attach the callback
to your existing trainer:

```python
from traceai.integrations import trainer_callback

trainer.add_callback(trainer_callback(guard, every_n_steps=10))
trainer.train()
```

It checks before training starts and every selected `on_step_end` boundary. A hold
at a step boundary sets `control.should_training_stop` and logs the reason; a hold
before training raises `TrainingBlocked`. All ranks must read the same report.
The monitor runs separately; the callback does not load the reviewer inside the
training process. A step already in progress is not interrupted.

## Watch checkpoints and inspect history

```bash
traceai monitor watch /models/checkpoints --config monitor.yaml --once \
  --stable-for 2 --timeout 60
traceai monitor watch /models/checkpoints --config monitor.yaml
traceai monitor report latest --format json
traceai dashboard
```

With `checkpoint_directory` and no study, watching inspects stable file-folder
changes, including supported attached data/training inputs. It saves its processed
snapshot locally, avoiding another review of the same unchanged completed input
after a restart. `--once` waits for the next stable review and returns the saved
decision code; a timeout is saved as an incomplete hold. Each completed artifact
audit computes full file SHA-256 digests.

With a configured study, watching evaluates local mock, MLX, or Transformers
checkpoint directories. Those study-watch sessions retain processed checkpoint
fingerprints and completed experiment work; they reject changed evaluated
checkpoints or an incompatible study. Their stability detection uses checkpoint
metadata and sidecars, not a complete weight-content hash. In either mode,
continuous watching stops on a hold. A watcher stopping does not terminate a
separate trainer.

`monitor run monitor.yaml --experiment EXPERIMENT_ID` reviews and gates an existing
matching saved experiment without rerunning target inference. It still audits
the current declared data and training inputs and runs the configured reviewer.

The default project directory contains:

```text
.traceai/monitor/
  latest.json
  events.jsonl
  runs/<report-id>/report.json
  runs/<report-id>/report.md
```

Reports preserve configuration hashes, decisions, check status, artifact digests,
findings, reviewer input/output and evidence references, and limits. The local
dashboard at `http://127.0.0.1:8765` presents saved experiments and monitor
decisions. `events.jsonl` is a local append-only handoff for developer-owned
notification tooling. TraceAI does not send email, chat messages, or webhooks;
connect your own notifier to events if desired.

Dataset audit findings omit raw rows, but selected dataset samples, behavior
evidence, and reviewer prompts and outputs can contain private text. Reports,
evidence exports, and the local dashboard should be treated as sensitive project data. Local persistence and a
loopback viewer do not redact secrets. Share only the evidence you intend to
disclose.
