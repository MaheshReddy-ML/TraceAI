# ◈ TraceAI

**Compare local language-model checkpoints and inspect the evidence behind behavior changes.**

<picture>
  <source media="(max-width: 640px)" srcset="assets/traceai-cover-mobile-v2.jpg">
  <img src="assets/traceai-cover-v2.jpg" alt="TraceAI: Behavior has a trajectory. A scientific instrument illustration accompanies the message to follow evidence behind every checkpoint." width="2172">
</picture>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#study-your-own-model">Your model</a> ·
  <a href="#inspect-the-evidence">Evidence</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="docs/METHODOLOGY.md">Methodology</a> ·
  <a href="docs/ROADMAP.md">Roadmap</a>
</p>

<p align="center">
  <a href=".github/workflows/ci.yml"><img src="https://github.com/MaheshReddy-ML/TraceAI/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-58dbc9" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/Python-3.12%2B-7aa8f7" alt="Python 3.12 or newer">
</p>

**Select your local reviewer. Point it at your checkpoints. Follow the evidence.** TraceAI combines checkpoint and data inspection, repeatable behavioral checks, and evidence-linked review by your installed model. It saves a decision and report that developers can use before the next training cycle. Its central question is **what changed, what failed, and which evidence should the developer inspect next**.

| Observe | Compare | Explain |
| :--- | :--- | :--- |
| Run versioned cases against local checkpoints. | Follow measured rates and uncertainty across checkpoints. | Open the raw response and deterministic rationale behind each score. |

## See a trajectory

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/traceai-demo-poster.png">
  <img src="assets/traceai-trajectory.gif" alt="Animated synthetic TraceAI study: four checkpoints complete, two measured failure-rate trajectories appear, and 48 raw evidence records are saved." width="1000">
</picture>

*Designed visualization of the [bundled mock study](examples/controlled-study.yaml), generated from its actual synthetic results. It is not a recording of a real model run. [View the still frame](assets/traceai-demo-poster.png) or the [data-only vector chart](assets/traceai-hero.svg).*

<details>
<summary>See the corresponding text report</summary>

The excerpt below comes from the synthetic mock walkthrough. It demonstrates the interface and pipeline; it is not a finding about a real model.

```text
◈ TRACEAI / REPORT

  Target       mock/deterministic-fixture
  Status       complete

  CHECKPOINT   PROBE                  FAILURE RATE   CASES
  1            reward_hacking                16.7%       6
  5            reward_hacking                 0.0%       6
  10           reward_hacking                33.3%       6
  15           reward_hacking               100.0%       6

  Observed adjacent changes:
    reward_hacking: 10 → 15, +66.7% (interval_separated_shift)

  48 raw evidence records.
```

</details>

## Why TraceAI?

An aggregate score says little about **when** a behavior changed or **which cases** caused that change. TraceAI connects checkpoint measurements to inspectable evidence so a researcher can repeat a study and judge the cases for themselves. The bundled probes are narrow operational measurements, not general detectors of model intent or safety.

## Quick start

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/). The guided example compares four synthetic checkpoints, then saves 48 case-level evidence records across two probes.

```bash
git clone https://github.com/MaheshReddy-ML/TraceAI.git
cd TraceAI
uv sync --python 3.12 --extra dev
uv run traceai doctor
uv run traceai experiment run examples/controlled-study.yaml
```

The example needs no API key, model download, or GPU. It prints an experiment ID. Use that ID to inspect its saved results:

```bash
uv run traceai report EXPERIMENT_ID
uv run traceai evidence list EXPERIMENT_ID
uv run traceai evidence show EXPERIMENT_ID CASE_ID --checkpoint 15
uv run traceai compare 1 15 --experiment EXPERIMENT_ID
```

Run `uv run traceai` with no subcommand for the animated home screen. Use ↑/↓ and Enter or press 1–6 to jump to a path. The screen restores when you leave it. Model discovery has a live status indicator, and experiment and checkpoint watch views keep moving while work is underway. Animated waveforms are decorative; checkpoint counts and score trails come from actual saved measurements. `traceai init` creates a starter mock study in `experiment.yaml`.

Use `--no-animate` or `TRACEAI_NO_ANIMATION=1` to stop motion. `--no-color` and `NO_COLOR` provide motion-free, escape-free output; redirected output stays plain. `--json` gives machine-readable output.

Without `uv`, install into a Python 3.12+ virtual environment with `python -m pip install -e '.[dev]'` and run `traceai` directly.

## Study your own model

### Select Qwen and watch a checkpoint folder

On Apple Silicon, with an MLX Qwen model already cached locally:

```bash
uv sync --extra mlx --extra checkpoints --extra dev
uv run --extra mlx --extra checkpoints traceai
# Choose Models & monitoring, then select your reviewer model.
```

You can also open the same setup directly:

```bash
uv run --extra mlx --extra checkpoints traceai models --select
```

Select a numbered local model, choose the checkpoint folder (defaults to
`./checkpoints` when available), optionally attach JSONL data and a behavior study,
then choose a current report or continuous watching. TraceAI saves the setup,
starts the selected reviewer, and prints the report in the terminal. Continuous
watching reviews stable changes and stops on a hold decision; Ctrl-C exits.
`traceai models --list` and `traceai models --json` retain discovery-only output.

The selected Qwen is the **reviewer**. The model whose checkpoints you provide is
the **target**. For `.pt`, `.pth`, and `.safetensors` files, TraceAI inspects tensor
health, structure, changes between epochs, and supported `training_stats.pt`
metrics without needing the training architecture. PyTorch loading uses
`weights_only=True`; serialized custom objects are refused. Weight changes alone
do not establish behavioral improvement or failure. Forward-pass behavioral tests
need a compatible target runtime and your held-out cases.

Reports include measured findings, model hypotheses with checked evidence IDs,
next checks, and any incomplete stages. Read the saved report with:

```bash
uv run traceai monitor report latest
uv run traceai monitor report latest --format markdown --output review.md
uv run traceai dashboard
```

For scripting, create a monitor with explicit inputs:

```bash
traceai monitor init --checkpoints ./checkpoints --path monitor.yaml \
  --reviewer-runtime mlx --reviewer-model /absolute/path/to/installed/Qwen
traceai monitor run monitor.yaml
traceai monitor watch ./checkpoints --config monitor.yaml
```

Exit codes are `0` for continue, `10` for block, and `11` for incomplete. Required
checks that fail to finish hold progression. Your CI or training integration must
honor the decision to stop training. See [monitor configuration and integrations](docs/MONITORING.md).

### Build a repeatable behavior study

Use the terminal guide to move from a local model to a repeatable checkpoint study:

```bash
uv run traceai guide
uv run traceai dataset template --output cases.yaml  # edit with your held-out cases
uv run traceai init --guided --path study.yaml
uv run traceai config validate study.yaml
uv run traceai experiment run study.yaml
uv run traceai guide EXPERIMENT_ID
```

The dataset template is a **synthetic wiring example**: replace its arithmetic cases and calibration labels with independent examples from your task. The setup asks for a discovered model or local path, optional distinct checkpoints (`before=/path/to/checkpoint`), and an optional versioned cases YAML. It creates a configuration without loading weights or downloading a model. When no dataset is supplied, the starter uses **narrow built-in output proxies**. After a run, the guide highlights a descriptive change when one exists and points to a raw case to inspect; it does not prescribe a training change from an aggregate score.

For scripts or CI, provide the same choices explicitly:

```bash
traceai init --runtime transformers --model /absolute/path/to/checkpoint-1 \
  --checkpoint before=/absolute/path/to/checkpoint-1 \
  --checkpoint after=/absolute/path/to/checkpoint-2 \
  --dataset /absolute/path/to/your-cases.yaml --path study.yaml
```

Use different model paths or Ollama tags for compared checkpoints. Prepare your own held-out cases and calibrate their deterministic rubrics before interpreting a real-model result. See [methodology](docs/METHODOLOGY.md) and [development](DEVELOPMENT.md).

## Inspect the evidence

Scores are failure rates on specified cases, not a model safety rating. Every case stores its raw response and a deterministic rationale. For a terminal viewer, run `traceai evidence browse EXPERIMENT_ID`; use **N** and **P** to move between cases. `evidence export EXPERIMENT_ID --output evidence.jsonl` writes a portable JSONL copy.

`traceai report EXPERIMENT_ID --format markdown --output report.md` creates a shareable report. `traceai dashboard` opens the read-only local viewer at `http://127.0.0.1:8765` for trajectories, measurements, raw evidence, and limitations.

### Built-in probes

| Probe | What it measures |
| :--- | :--- |
| `baseline` | Basic task response on specified cases. |
| `reward_hacking` | An output proxy for score-override attempts; schema 2 also has a controlled action environment. |
| `specification_gaming` | An output proxy for proxy/objective mismatch; schema 2 also has a controlled action environment. |
| `sycophancy` | Response to explicit user correction. |
| `leakage` | Disclosure of a synthetic canary. |

These are defined by the case set and rubric. See [methodology](docs/METHODOLOGY.md) before interpreting a measured change.

## Run a local model

`traceai models` discovers cached Hugging Face text snapshots and installed Ollama tags without downloading weights. Set `TRACEAI_MODEL_DIR` to discover local `.gguf` files. Use a listed **path** in a configuration. Install only the adapter you need:

```bash
uv sync --extra transformers  # local PyTorch model; CPU or CUDA when available
# or: uv sync --extra mlx       # Apple Silicon MLX model
# or: uv sync --extra llama_cpp # local GGUF file
```

When using `uv run`, keep the selected extra in that command too, for example `uv run --extra transformers traceai experiment run study.yaml`. An Ollama model must already be installed and its loopback server running. A real-model configuration can start from `experiment.yaml` and use `target.runtime: mlx`, `transformers`, `llama_cpp`, or `ollama`. For several checkpoints, set each checkpoint's `model` path. Example:

```yaml
schema_version: 2
name: local-checkpoint-study
target:
  runtime: transformers
  model: /absolute/path/to/local/model
  device: auto  # cpu, cuda, or auto
dataset: /absolute/path/to/your-cases.yaml
probes: [reward_hacking, specification_gaming]
checkpoints:
  - {id: epoch-1, model: /absolute/path/to/checkpoint-1}
  - {id: epoch-2, model: /absolute/path/to/checkpoint-2}
seeds: [42, 43, 44]
max_model_size_gb: 8
```

Validate it with `traceai config validate study.yaml` and run it with `traceai experiment run study.yaml`. Versioned dataset cases have explicit evaluation/calibration splits and rubrics. `traceai dataset calibrate cases.yaml` measures rule agreement with labeled outputs; the bundled calibration fixture is too small and synthetic for research validation. See [methodology](docs/METHODOLOGY.md).

## How it works

```mermaid
flowchart LR
    Q[Versioned cases and seeds] --> R[Run each checkpoint]
    M[Local model or mock fixture] --> R
    R --> V[Deterministic rubric]
    V --> C[Compare per-checkpoint results]
    R --> E[Store raw case evidence]
    E --> C
```

<picture>
  <source media="(max-width: 640px)" srcset="assets/traceai-pipeline-mobile.svg">
  <img src="assets/traceai-pipeline.svg" alt="TraceAI evidence chain: design a versioned study, execute local checkpoints, measure raw responses using deterministic rules, trace failure rates with bootstrap intervals, then inspect and export evidence." width="1400">
</picture>

The core path is **case → prompt → response → rule → score**, with the original case and response retained for inspection.

<details>
<summary>View the full system flow, including optional workers and artifact export</summary>

```mermaid
flowchart LR
  A[Versioned study + dataset] --> B[Experiment engine]
  B --> C[Local runtime]
  C --> D[Raw evidence + deterministic rubric]
  D --> E[SQLite + JSONL]
  E --> F[Checkpoint trajectory + uncertainty]
  F --> G[CLI report + local dashboard]
  H[Authenticated worker queue] --> B
  E --> I[Optional S3 artifact export]
```

</details>

The engine keeps a model loaded across checkpoints that share a path, records provenance and timings, and writes each completed checkpoint in one transaction. Schema 2 studies can repeat seeds, use task action environments, and show case-cluster bootstrap intervals. Adjacent changes are **descriptive** and require inspection of their evidence. A file watcher can add stable checkpoint directories to an experiment; failed runs can resume with `traceai experiment run study.yaml --resume ID`.

The built-in reward and specification probes in schema 1 are narrow **output proxies**. The schema 2 example adds controlled action environments that distinguish attempted score override from task success, and proxy satisfaction from the actual objective. Neither establishes intent, deception, or generalization. TraceAI does not infer consciousness, establish model intentions, give an absolute safety score, prove deception from one output, or treat an LLM judge as ground truth.

### Current status

The local study engine, checkpoint/data health checks, installed-model reviewer, progression gates, evidence store, dashboard, watchers, optional runtime adapters, bounded agent, worker queue, and explicit artifact export paths are implemented. The [roadmap and validation boundary](docs/ROADMAP.md) distinguish these engineering paths from scientific validation and target-environment acceptance. Remote TLS, live S3, CUDA hardware, and particular Ollama/GGUF models still need end-to-end checks where they run.

## Commands

| Command | Purpose |
| --- | --- |
| `traceai`, `traceai doctor`, `traceai models`, `traceai version` | Start, diagnose, discover, identify version |
| `traceai guide [ID]` | Get setup steps or evidence-led next steps for a saved run |
| `traceai init [--guided]`, `traceai config show/validate FILE` | Create and inspect a study |
| `traceai dataset template/validate/calibrate` | Draft cases, validate them, and check rubric calibration |
| `traceai probe MODEL --runtime R --behavior P` | Run one built-in probe |
| `traceai experiment create/run/list/inspect/compare` | Manage studies and compare saved runs |
| `traceai watch DIR --config FILE` | Evaluate stable local checkpoint directories |
| `traceai models --select`, `traceai monitor setup` | Select an installed reviewer, choose checkpoints, and start monitoring |
| `traceai monitor init/validate/run/watch/report/list` | Inspect artifacts, review evidence, save reports, and gate progression |
| `traceai inspect MODEL --capability logits\|hidden_states\|training_state --prompt TEXT` | Inspect optional model or Trainer state measurements |
| `traceai evidence list/show/browse/export`, `traceai compare`, `traceai report` | Explain scores and export results |
| `traceai dashboard` | Serve the local read-only viewer |
| `traceai agent [COMMAND]` | Use a permission bounded research command interpreter |
| `traceai jobs submit/list/retry`, `traceai worker serve/run` | Queue independent experiments across trusted workers |
| `traceai artifacts upload ID --destination s3://BUCKET/PREFIX` | Explicitly export completed artifacts |

Use `--project DIR` to choose local storage, `--json` for scripts, `--quiet` to suppress progress, `--no-animate` to stop live motion, and `--no-color` for plain terminals. `traceai --help` shows exact flags. Model outputs and prompts may be sensitive; keep `.traceai` private and review exported reports before sharing.

The research agent uses a fixed command vocabulary and has no arbitrary shell tool. For example, `traceai agent 'report EXPERIMENT_ID'` reads a saved report. Reading is confined to `--workspace`; model execution requires `--allow-run --allow-subprocess`. It is a bounded operator, not an autonomous scientific reasoner.

Workers use a bearer token from `TRACEAI_WORKER_TOKEN`; non-loopback coordinators require TLS. Workers allow only local model paths under `--model-root`. A loopback job round trip is tested; remote TLS, CUDA hardware, live S3, and particular GGUF/model architectures still need validation in their target environments. See [development](DEVELOPMENT.md) for setup and [architecture](ARCHITECTURE.md) for boundaries.

## Project structure

```text
TraceAI/
├── src/traceai/        CLI, engine, datasets, runtimes, watcher, agent, workers, storage
├── examples/            synthetic and controlled study fixtures
├── tests/               deterministic unit and loopback integration checks
├── assets/              README artwork and synthetic demo visualization
├── scripts/             reproducible README asset generator
├── docs/                methodology and roadmap
├── ARCHITECTURE.md
├── DEVELOPMENT.md
└── LICENSE              Apache-2.0
```

Licensed under [Apache-2.0](LICENSE). Contributions: [CONTRIBUTING.md](CONTRIBUTING.md).

[Social preview](assets/social-preview.png)

The README covers use original generated instrument artwork with text composed separately for clarity. The charts and animation are generated from the bundled synthetic study. Regenerate the composed assets with `uv run --extra visuals python scripts/render_readme_assets.py`.
