# V8 experiments

Run the commands in this guide from the repository root. All V8 games in this
release use the individual objective. Round 0 is an assigned state. The next
15 rounds are synchronous decisions, and cumulative correctness (CC) averages
rounds 1 through 15. The informed source contributes to the initial support
count and is excluded from CC. In mixtures, CC is computed separately for the
agent group being scored.

## Inspect the design

Use Python 3.11 or newer. Install the analysis dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

The following commands print the registered experiment schedule, the frozen
prompt contract, and the exact baseline instruction text. They need neither
credentials nor a model server.

```bash
python -m consensus_dynamics.pnas_individual_v8
python -m consensus_dynamics.pnas_individual_v8 --prompts
python -c 'from consensus_dynamics.pnas_individual_v8 import render; print(render())'
```

For an instruction treatment, pass its registered identifier to
`render(condition=...)`. The game engine adds the registered action schema and
renders the per-round observations. The fixed seed sequence and additional
scripted-control seed derivation are in
[`pnas_individual_v8.py`](../../consensus_dynamics/pnas_individual_v8.py).
The [model registry](../../consensus_dynamics/vllm_model_registry.py)
specifies checkpoint names, sampling settings, and runtime compatibility
profiles. API initialization uses the same registered seed schedule. API
responses are sampled by the provider.

## Preview and run a game

Choose a directory for generated outputs. For local inference, stage the
registered checkpoint under `AMOS_MODEL_ROOT` using its registry directory
name. The launcher requires its config, complete safetensors files, and
`.download-complete` marker. Keep checkpoint downloads and outputs separate
from the Git checkout.

```bash
export RUNS="$PWD/runs"
export AMOS_MODEL_ROOT="/path/to/checkpoints"
export AMOS_INFERENCE_ENV="/path/to/vllm-environment"
export V8_GPU_PARTITION="gpu"
export V8_CPU_PARTITION="cpucourt"
# Set SLURM_ACCOUNT if your cluster requires an explicit account.
```

Install [`requirements-vllm.txt`](../../requirements-vllm.txt) in the
separate inference environment. The registered local runs use H100 GPUs,
CUDA 13.0, BF16, and vLLM 0.26.0. The Slurm launcher uses the
`cuda/13.0` module by default where a module system is available. Set
`AMOS_CUDA_MODULE` if the local name differs. The registry determines GPU
count and the model-specific exceptions. See the dry run for the resulting
Slurm command.

```bash
python -m scripts.experiments.pipelines.submit_pnas_individual_v8 \
  --family baseline --models gemma4-31b --campaign-tag release-v8-smoke \
  --smoke --walltime-minutes 120 --artifact-root "$RUNS" --dry-run
```

The smoke selects one full-length game. A dry run prints the plan and exits.
Create the launch policy file, then repeat the planner command with
`--preflight` to check the native definition and available checkpoint. For a
live submission, replace `--dry-run` with
`--launch --response-plan "$RUNS/smoke-plan/response-plan.json"`. Live jobs
require a clean Git checkout.

```bash
python -m scripts.experiments.pipelines.prepare_pnas_individual_v8 \
  --stage smoke-baselines --campaign-tag release-v8-smoke \
  --walltime-minutes 120 --artifact-root "$RUNS" \
  --write --output-root "$RUNS/smoke-plan"
```

For GPT-6 Luna, use `--models gpt-6-luna`, create a mode-0600 `.env` from
[`.env.example`](../../.env.example), and supply
`--wave-ledger "$RUNS/v8-wave.json"` on launch. The runner uses the Responses
API with medium reasoning effort. The planner reserves the per-game cap of
$0.25 for each selected game. For an API clue condition, specify the exact
reservation with `--max-cost-usd 10`. Gemma–Luna mixtures use
`--max-cost-usd 80` for all 320 games. Launches write a submission receipt
under `$RUNS/vllm-logs/pnas-v8/`. Use its exact path with
`python -m scripts.experiments.pipelines.pnas_v8_controller audit --help`
to verify task coverage, and use the same controller's `settle` command
to record settled API usage. A scheduler completion alone does not validate a
game.

## Reproduce a campaign

Use a fresh campaign tag and remove `--smoke` for the complete family. Use
`--dry-run` or `--preflight` before each submission. Specify the walltime
for your allocation with `--walltime-minutes`. The full baseline has 40 games
per model at supports 1–4. Run `baseline-remaining` for another 50 games per
model at supports 5–9. For Luna, pass the first campaign's tag as
`--initial-baseline-tag` so the remaining campaign can verify its parent.
Keep both baseline roots for the `baseline-all` analysis.

| Family | Inputs or selectors |
| --- | --- |
| `baseline`, `baseline-remaining` | Gemma4-31B and GPT-6 Luna, ten seeds per support |
| `fixed-shadow`, `memory`, `belief-probes`, `rationale-probes` | Gemma baseline `cohort-manifest.json` as `--parent-manifest` |
| `scripted-parents`, `arrivals`, `withdrawals` | Run in order. Pass the preceding validated cohort manifest to each continuation. |
| `clues`, `caution-punishment`, `ablations` | Registered prompt conditions. Use `--condition` for one treatment. |
| `scripted-mixtures`, `disclosed-mixtures`, `risk-random-mixtures` | Gemma with scripted counterparts, five seeds per support–composition cell |
| `gemma-luna-mixtures` | One through eight Luna agents, ten seeds per support–composition cell |
| `other-models` | Each model requires a native-valid one-game smoke audit before its full campaign. |
| `population-n20`, `population-n30` | Gemma and Luna, four wrong-majority supports and ten seeds per support at each size |

Use `--family FAMILY --dry-run` to list the conditions and tasks before
submitting. The scripted-parent schedule uses 50 seeds per support. For
withdrawal or response-window experiments, keep the generated task definitions
together with the saved games. Use each control runner’s generated
`parent-manifest.json` for its downstream continuations and the selection flags shown in
the planner help. Population scaling has its own protocol fingerprints and
uses 40 games per model and population size. Use a separate wave ledger for
the scaling campaign's API budget.

### Figure 5 support extensions

The original mixture grid covers supports 1–4. The extensions add supports
5–9 to scripted mixtures, disclosures, and the caution treatment for random
agents. Caution with majority followers runs at supports 1–9. The zero-agent
caution control at supports 5–9 has its own extension plan. Use the exact
registered extension task list in each job:

```bash
python -m experiments.v8.plan_extension risk-majority \
  --campaign-tag release-v8-risk-majority \
  --output "$RUNS/risk-majority-plan.json"

python -m scripts.experiments.pipelines.submit_pnas_individual_v8 \
  --family risk-majority-mixtures --condition v8_caution --models gemma4-31b \
  --campaign-tag release-v8-risk-majority --walltime-minutes 720 \
  --extension-plan "$RUNS/risk-majority-plan.json" --artifact-root "$RUNS" --dry-run
```

Run `python -m experiments.v8.plan_extension --help` for the other treatments
and shard options. If a full extension exceeds your allocation, use a common
`--shard-count` and one `--shard-index` per job, with a distinct tag and plan
path per shard. The launcher records the plan's SHA-256 and binds the job to
its selected cells.

For all nine supports, pass the original and extension output roots together
to the analyzer with `--family scripted-mixtures-all`,
`disclosed-mixtures-all`, or `risk-random-mixtures-all`. For the majority
caution treatment, use `risk-majority-mixtures`. To score the zero-agent
caution control, use `caution-all` with the first five seeds from the
homogeneous caution run and the extension. The analyzer checks the native
protocol of each support separately.

## Validate, score, and fit

Use the saved output path from the planner as `--raw-root`. Supply all
same-family shard or recovery roots in the same invocation. The analyzer checks
the registered identities and marks missing cells explicitly.

```bash
python -m scripts.analysis.analyze_pnas_individual_v8 \
  --family baseline --models gemma4-31b --raw-root "$RAW_GEMMA_BASELINE" \
  --output-root "$RUNS/gemma-baseline-analysis" --write

python -m scripts.plotting.plot_pnas_individual_v8 \
  --analysis-root "$RUNS/gemma-baseline-analysis" --output-root "$RUNS/gemma-baseline-plots"
```

The analyzer writes a hash-bound cohort manifest, coverage report, and scoring
tables. The cohort manifest is also the input to saved-history experiments.
Plotting verifies the saved summaries before rendering. Numerical tables use CC
on a 0–100 scale.

The seven-parameter policy command takes the 40 Gemma baseline games. It
selects an outcome-balanced split of five training and five evaluation seeds,
fits the full policy and ablations, replays held-out decisions, and simulates
successive actions from the fitted policies. Run the full simulation on an
allocated CPU. Set `--simple-fit mle` for the unpenalized sensitivity
comparison of the simpler policies.

```bash
python -m experiments.v8.refit_policy \
  --manifest "$RUNS/gemma-baseline-analysis/cohort-manifest.json" \
  --output-root "$RUNS/fitted-policy" --rollouts 5000 --workers 4
```

All fits, scores, uncertainty estimates, and simulated curves are written to
the chosen output directory. The original artifacts remain available for audit.

## Offline checks

```bash
python -m unittest discover -s tests -p 'test_pnas_v8*.py'
```

The tests exercise exact prompt contracts, write-free schedules, structured
actions, local and API runner fixtures, mixture assignments, and saved-data
analysis. They use synthetic responses and make no paid API calls.
