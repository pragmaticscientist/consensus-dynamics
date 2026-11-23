#!/usr/bin/env python3
"""Create an audited temporary chat template with all-turn reasoning replay."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from consensus_dynamics.vllm import (  # noqa: E402
    REASONING_HISTORY_TEMPLATE_PATCHES,
    prepare_reasoning_history_chat_template,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-key",
        choices=tuple(REASONING_HISTORY_TEMPLATE_PATCHES),
        required=True,
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--source-kind",
        choices=("raw", "tokenizer_config"),
        default="raw",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output_sha256 = prepare_reasoning_history_chat_template(
        args.source,
        args.output,
        model_key=args.model_key,
        source_kind=args.source_kind,
    )
    print(f"output={args.output}")
    print(f"sha256={output_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
