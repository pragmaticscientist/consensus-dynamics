# V10 experiments

The V10 individual-objective experiments start from an assigned round 0 and
run 15 synchronous decisions. Cumulative correctness averages rounds 1–15 and
excludes the informed source. Each model or role is scored within its own
agent group in the mixed-population comparisons.

## Inspect the protocol and preview a run

Use the Python and vLLM environments described in the [V8 setup guide](../v8/README.md#inspect-the-design). Run commands from the repository root.
The V10 prompt module defines the [baseline wording, clues, ablations, and
seed schedules](../../consensus_dynamics/pnas_individual_v10.py).

```bash
python -c 'from consensus_dynamics import pnas_individual_v10 as v10; v10.check_prompt_contract(); print(v10.role_instructions(False))'
python -m scripts.experiments.pipelines.submit_pnas_individual_v10 --help

export RUNS="$PWD/runs/v10"
export AMOS_MODEL_ROOT="/path/to/checkpoints"
export AMOS_INFERENCE_ENV="/path/to/vllm-environment"
export V10_GPU_PARTITION="gpu"
export V10_CPU_PARTITION="cpucourt"

python -m scripts.experiments.pipelines.submit_pnas_individual_v10 \
  --family all-supports --models gemma4-31b --campaign-tag release-v10-baseline \
  --artifact-root "$RUNS" --dry-run
```

A dry run prints the task count and scheduler commands. `--preflight` checks
the registered plan and the required checkpoint files. Local runs use the
registered H100, BF16, compiled vLLM 0.26.0 settings. For live submission,
supply your cluster account via `SBATCH_ACCOUNT` when needed and use a clean
source checkout, `--launch`, `--response-plan`, and `--wave-ledger`. API jobs
also require their explicit budget and a mode-0600 `.env` based on
[`.env.example`](../../.env.example). Create the response plan from a local
approval file after reviewing the printed scheduler commands. A local-only
approval has this form:

```json
{"prompt_version":"v10","launch_authorized":true,"api_spend_authorized":false}
```

```bash
python -m experiments.v10.prepare_controls launch-plan \
  --approval "$RUNS/launch-approval.json" --output "$RUNS/response-plan.json"
```

For API campaigns, set `api_spend_authorized` to `true`, and include
`"api_bucket_caps_usd":{"main-baseline":25,"clues":30,"hybrid":80}` and
`"total_api_cap_usd":135` in the approval. Keep the same ledger
across a run and its continuations. A separately budgeted campaign can have
its own ledger. The [shared launch policy](../../scripts/experiments/pipelines/pnas_v9_policy.py)
holds the ceilings. Plan from scratch for each machine, with outputs outside
the source tree.

| Campaign | Planner family | Schedule |
| --- | --- | --- |
| Main baseline | `all-supports` for Gemma, `wrong-majority` then `remaining` for Luna | Ten seeds at each initial correct support 1–10. Manuscript comparisons use support subsets. |
| Prompt clues | `clues` | Five conditions for Gemma and Luna at supports 1–4, ten seeds each. |
| Wording changes | `ablations` | Four Gemma treatments at supports 1–4, ten seeds each. |
| Other open-weight models | `other-models` | A one-game smoke, followed by the 40-game grid per model. |
| Scripted population mixtures | `scripted-mixtures`, `disclosed-mixtures`, `risk-random-mixtures`, `risk-majority-mixtures`, `figure5-caution-controls` | Five seeds at each support and composition on the registered mixture axes. The main mixture grid spans supports 1–9. |
| Gemma–Luna mixtures | `gemma-luna-mixtures` | One to eight Luna agents, supports 1–4 and ten seeds per support. |
| Larger populations | `population-n20`, `population-n30` | Four supports at 10%, 20%, 30%, and 40% initially correct, with ten seeds each. |

Use a separate tag for each run. Keep both Luna baseline output roots and
pass `--initial-baseline-tag` when planning `remaining`. Use the source
receipt(s) and `pnas_v10_controller audit --help` to build a hash-pinned
native audit from terminal jobs. Preserve the native definitions and audits
together with the generated games.

## Figure 2: Replacing one Gemma agent with a majority follower

Run this offline workflow with the native terminal audit of the dedicated
40-game V10 `one-majority-follower` campaign. That audit pins the original
all-Gemma baseline audit and the assigned follower in each pair through its
native `definition.json`. Keep the referenced files accessible at their
recorded paths. The audited game artifacts are inputs to this workflow.

```bash
python -m scripts.analysis.reproduce_pnas_v10_figure2 \
  --wrong-majority-audit "$RUNS/one-majority-follower-native-audit.json" \
  --output-dir "$RUNS/figure2"
```

The command writes `one-majority-follower.pdf`, `plotted-data.csv`,
`paired-games.csv`, and `summary.json`. The figure compares the same agent
position in 40 matched pairs with initial correct supports 1–4 and ten seeds
per support. Each curve averages R1 through the displayed round at that
position. Whiskers show one SEM across the ten seed means after averaging the
four supports within each seed. At R15, mean CC is 35.2% for Gemma4-31B and
19.0% for the majority follower.

Add `--mixture-audit "$RUNS/scripted-mixtures-native-audit.json"` to reproduce
the manuscript's separate comparison across all nine initial supports. Use
the archived mixture union audit or a terminal audit from the V10
`scripted-mixtures` campaign. This comparison uses the first five seeds from
the dedicated campaign at supports 1–4 and the audited one-follower mixtures
at supports 5–9, all paired with the same audited all-Gemma baseline. The
45 pairs give 71.0% for Gemma4-31B and 62.5% for the follower, a decrease of
8.4 percentage points. The plotted cohort remains the 40 wrong-majority
pairs. Both analyses run locally from saved games and require no inference.

## Shadow experiments and the Methods table

The batch-invariant comparison first regenerates 40 unmasked Gemma games
from supports 1–4 of the audited 100-cell `all-supports` baseline. Use the
registered `pnas-v10-fig2a-batch-invariant-r1` tag for this rerun and for the
single-shadow games. The two- and three-shadow games use
`pnas-v10-multi-focal-shadow-20261130`. Each shadow condition runs 360 games.
There are nine assignments per starting game. The two- and three-focal
assignments use consecutive windows in the same seed-specific circular order.

```bash
python -m experiments.v10.prepare_controls parents \
  --audit "$RUNS/native-gemma100-audit.json" --output "$RUNS/original-parents.json"

export AMOS_PROJECT_DIR="$PWD"
export AMOS_PNAS_V10_DRIVER=controls
export AMOS_PNAS_V10_PARENT_MANIFEST="$RUNS/original-parents.json"
export VLLM_BATCH_INVARIANT=1
export AMOS_LOG_DIR="$RUNS/server-logs"

python -m scripts.experiments.control.probes.run_pnas_v10_controls \
  --family unmasked-baseline --model gemma4-31b \
  --campaign-tag pnas-v10-fig2a-batch-invariant-r1 \
  --checkpoint "$AMOS_MODEL_ROOT/gemma-4-31B-it" \
  --parent-manifest "$AMOS_PNAS_V10_PARENT_MANIFEST" \
  --output-root "$RUNS/unmasked" --preflight > "$RUNS/unmasked-preflight.json"

export AMOS_PNAS_V10_FIGURE2_READY="$RUNS/unmasked-ready.json"
python -m experiments.v10.prepare_controls ready \
  --definition "$RUNS/unmasked-preflight.json" "$RUNS/unmasked/gemma4-31b/shard-0" \
  --output "$AMOS_PNAS_V10_FIGURE2_READY"

sbatch --partition="$V10_GPU_PARTITION" --time=06:00:00 \
  vllm/run_pnas_individual_v10_local.sbatch \
  unmasked-baseline gemma4-31b none pnas-v10-fig2a-batch-invariant-r1 "$RUNS/unmasked"
```

When the rerun finishes, repeat its native command with `--audit` in place
of `--preflight` and save the complete audit. Run `prepare_controls parents`
with that audit and `--reference "$RUNS/original-parents.json"` to prepare
matched shadow parents. In each shadow preflight, pass those parents and use
`--family fixed-shadow`, shard count 4, and shard indices 0 through 3. Use
`--condition two-focal` or `--condition three-focal` for the multi-focal
campaign. The single-shadow run uses one game at a time. The multi-focal run
uses the registered two-game profile. Bind each shadow preflight with
`prepare_controls ready`, passing the unmasked job's `batch-invariant-*.json`
proof as `--runtime`. Point the wrapper at the matching ready file and parent
manifest before submitting each shard. Audit each shard with the native
runner after it finishes.

Save the native shard audits as `one-shadow-{0,1,2,3}.json`,
`two-shadow-{0,1,2,3}.json`, and `three-shadow-{0,1,2,3}.json` under `$RUNS`.
Combine the unmasked audit and these twelve shard audits before scoring the
Methods table. Keep the hash-bound artifacts accessible at the paths in their
audits.

```bash
shadow_audits=()
for shard in 0 1 2 3; do
  shadow_audits+=(--single "$RUNS/one-shadow-$shard.json")
  shadow_audits+=(--multi "$RUNS/two-shadow-$shard.json" --multi "$RUNS/three-shadow-$shard.json")
done
python -m experiments.v10.prepare_controls shadow-audit \
  --unmasked "$RUNS/unmasked-audit.json" "${shadow_audits[@]}" \
  --single-output "$RUNS/native-single-shadow-audit.json" \
  --output "$RUNS/native-multi-shadow-audit.json"
python -m scripts.analysis.summarize_pnas_v10_shadow_correctness \
  --audit "$RUNS/native-multi-shadow-audit.json"
```

The scoring command averages nine assignments within each starting game and
the four supports within each seed. It reports mean correctness and the SEM
across ten seed means. It also reports whether trajectories differ before the
first shadowed opinion change could affect the counts seen by peers.

## Fitted policy

Use the unmasked original V10 baseline audit for the fitted-policy comparison.
Run the full fit and 5,000 simulations per cell on an allocated CPU node.

```bash
python -m experiments.v8.refit_policy \
  --v10-native-audit "$RUNS/native-gemma100-audit.json" \
  --output-root "$RUNS/v10-figure3-refit"
```

## Other controlled continuations

Use `run_pnas_v10_controls` for `caution`, `belief-probes`, `memory`, and
`scripted-parents`. The first two use the ordinary baseline parents, with
`departure` or `supported` selecting the saved-history probe. The memory
conditions are `no_thinking_history` and `last_state_only`. For these controls,
leave `VLLM_BATCH_INVARIANT` unset. `scripted-parents` derives its own 200
starting assignments from 50 seeds and four supports. It takes no parent
manifest. Use campaign tag `pnas-v10-figure3-r1` for the memory and
scripted-parent controls, and `pnas-v10-figure2-r1` for the Figure 2 probes
and caution run.

For arrivals and withdrawals, see `run_pnas_v10_figure3_forks --help` and
`prepare_controls fork-parents --help`. The arrival and spontaneous-entry
withdrawal continuations consume complete scripted-parent audits. The
`sweep` withdrawals consume complete audits for simultaneous and consecutive
arrivals. Use `prepare_controls ready` to bind each fork preflight to its
planned model output directory before running it through the same Slurm
wrapper.

## Source provenance

The release combines the frozen V10 control and batch-invariant runtime
sources with the V10 supplement definitions. The research snapshots were
`064ed811` for the batch-invariant shadows, `52af6d6c` for the scripted
continuations, and `3eafecaa` for the mixture and appendix runners. This
checkout supplies portable path, preflight, and audit commands. Each run
saves its own release commit, source hashes, and native definitions.

## Offline checks

```bash
python -m unittest discover -s tests -p 'test_pnas_v10*.py'
```
