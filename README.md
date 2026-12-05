# Consensus dynamics

Reproduction code for experiments on how language-model agents reach agreement
when each agent sees only how many peers agree or disagree with it. One informed
source holds the correct opinion throughout. The other agents choose whether
to stay or switch, and all choices take effect at the same time.

Start with the [V10 reproduction guide](experiments/v10/README.md) for the
current experiments, including matched batch-invariant shadow runs. The
[V8 reproduction guide](experiments/v8/README.md) covers the earlier protocol
and its fitting and analysis commands.

| Directory | Contents |
| --- | --- |
| [`experiments/v10/`](experiments/v10/) | V10 schedules, shadow preparation, and reproduction commands |
| [`experiments/v8/`](experiments/v8/) | Reproduction guide, extension schedules, and fitted-policy comparison |
| [`consensus_dynamics/`](consensus_dynamics/) | Game engine, prompt and seed contracts, serving registry, and validation |
| [`scripts/`](scripts/) | Experiment, analysis, and plotting commands |
| [`vllm/`](vllm/) | Open-weight model serving and Slurm launchers |
| [`model/`](model/) | Behavioral policy models and simulation code |
| [`tests/`](tests/) | Offline protocol and runner checks |

This release contains source code and experiment definitions. Running the
experiments produces game data, fitted parameters, and plots locally. Model
weights are obtained separately from their providers.

The code is available under the [MIT License](LICENSE).
