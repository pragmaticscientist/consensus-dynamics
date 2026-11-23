"""Print or save a Figure 5 extension plan without making model calls."""

from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import json

from consensus_dynamics import pnas_individual_v8 as v8
from consensus_dynamics.pnas_v8_figure5_extension import EXTENSIONS, SCHEMA
from scripts.experiments.pipelines.pnas_v8_policy import write_exclusive
from scripts.experiments.pipelines.run_pnas_individual_v8_local import LocalTask

TREATMENTS = {
    "scripted": ("scripted-mixtures", None, "scripted"),
    "disclosed-random": ("disclosed-mixtures", "random", "disclosed"),
    "disclosed-majority": ("disclosed-mixtures", "majority", "disclosed"),
    "risk-random": ("risk-random-mixtures", "v8_caution", "risk_random"),
    "risk-majority": ("risk-majority-mixtures", "v8_caution", "risk_majority"),
    "caution": ("caution-punishment", "v8_caution", "caution"),
}


def build_plan(treatment, tag, shard_index=0, shard_count=1):
    v8.validate_tag(tag)
    if not 0 <= shard_index < shard_count:
        raise ValueError("shard index must be in [0, shard count)")
    family, condition, kind = TREATMENTS[treatment]
    design_id, supports = next(
        (key, supports) for key, (name, supports) in EXTENSIONS.items()
        if name == kind
    )
    if kind == "scripted":
        pairs = [(kr, km) for kr in range(9) for km in range(9 - kr)]
    elif kind == "caution":
        pairs = [(0, 0)]
    elif kind == "risk_random" or condition == "random":
        pairs = [(count, 0) for count in range(1, 9)]
    else:
        pairs = [(0, count) for count in range(1, 9)]
    tasks = [
        LocalTask(
            family, design_id, support, replicate, seed,
            "v8_caution" if condition == "v8_caution" else None, None, 10,
            kr, km, condition if kind == "disclosed" else None,
            kr + km if kind == "disclosed" else None,
        )
        for support in supports
        for kr, km in pairs
        for replicate, seed in enumerate(v8.SEEDS[:5], 1)
    ]
    selected = tasks[shard_index::shard_count]
    if not selected:
        raise ValueError("empty shard")
    return dict(schema_version=SCHEMA, api_calls_authorized=0, tag=tag,
                family=family, condition=condition, design=design_id,
                tasks=[asdict(task) for task in selected])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("treatment", choices=TREATMENTS)
    parser.add_argument("--campaign-tag", required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plan = build_plan(args.treatment, args.campaign_tag, args.shard_index, args.shard_count)
    if args.output:
        write_exclusive(args.output, plan)
    else:
        print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
