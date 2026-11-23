#!/usr/bin/env python3
"""Check pinned Nemotron reasoning and action-content parser behavior."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any


EXPECTED_VLLM_VERSION = "0.26.0"
EXPECTED_ACTION = '{"action":"stay"}'


def validate_reasoning_split(
    parser_class: Any,
    tokenizer: Any,
) -> None:
    """Exercise the registered parser's tool-free reasoning split semantics."""
    parser = parser_class(
        tokenizer,
        tools=None,
        chat_template_kwargs={
            "enable_thinking": True,
            "force_nonempty_content": True,
        },
    )
    request = SimpleNamespace(
        chat_template_kwargs={
            "enable_thinking": True,
            "force_nonempty_content": True,
        }
    )
    reasoning, final = parser.extract_reasoning(
        f"<think>probe reasoning</think>{EXPECTED_ACTION}", request
    )
    if reasoning is None or reasoning.strip() != "probe reasoning":
        raise RuntimeError("nemotron_v3 did not extract text between <think> tags")
    if final is None or final.strip() != EXPECTED_ACTION:
        raise RuntimeError("nemotron_v3 did not preserve the final JSON after </think>")

    reasoning, final = parser.extract_reasoning(EXPECTED_ACTION, request)
    if reasoning not in (None, "") or final is None or final.strip() != EXPECTED_ACTION:
        raise RuntimeError("nemotron_v3 did not return plain JSON as final content")

    reasoning, final = parser.extract_reasoning("<think>probe reasoning", request)
    if reasoning not in (None, "") or final is None or final.strip() != "probe reasoning":
        raise RuntimeError("nemotron_v3 unexpected unterminated-reasoning fallback")


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def validate_text_boundary_gate(parser_class: Any, tokenizer: Any) -> None:
    """Check replay safety and chunked split-token closure through the gate."""

    parser = parser_class(tokenizer, tools=None)
    history_and_open_prompt = (
        '<think>historical trace</think>{"action":"stay"}\n<think>\n'
    )
    prompt_ids = _encode(tokenizer, history_and_open_prompt)
    if parser.is_reasoning_end(prompt_ids):
        raise RuntimeError("a replayed historical </think> opened the JSON grammar")

    generated_ids = list(prompt_ids)
    for token_id in _encode(tokenizer, "probe reasoning"):
        generated_ids.append(token_id)
        if parser.is_reasoning_end_streaming(generated_ids, [token_id]):
            raise RuntimeError("the JSON grammar opened before the reasoning close")

    closing_ids = _encode(tokenizer, "</think>")
    if len(closing_ids) < 2:
        raise RuntimeError(
            "the pinned tokenizer no longer splits </think>; review this compatibility profile"
        )
    for index, token_id in enumerate(closing_ids):
        generated_ids.append(token_id)
        detected = parser.is_reasoning_end_streaming(generated_ids, [token_id])
        expected = index == len(closing_ids) - 1
        if detected is not expected:
            raise RuntimeError(
                "the Nemotron boundary hook did not wait for the complete </think> "
                f"sequence at token {index + 1}/{len(closing_ids)}"
            )

    for token_id in _encode(tokenizer, '{"action":"stay"}'):
        generated_ids.append(token_id)
        if not parser.is_reasoning_end_streaming(generated_ids, [token_id]):
            raise RuntimeError("the JSON grammar gate did not remain active after </think>")

    chunked_parser = parser_class(tokenizer, tools=None)
    chunked_prompt = _encode(tokenizer, '<think>\n')
    if chunked_parser.is_reasoning_end(chunked_prompt):
        raise RuntimeError("the grammar gate opened before the chunked reasoning close")
    chunked_decode = _encode(tokenizer, f'probe reasoning</think> \n{EXPECTED_ACTION}')
    if not chunked_parser.is_reasoning_end_streaming(
        chunked_prompt + chunked_decode, chunked_decode
    ):
        raise RuntimeError(
            "the reasoning adapter missed </think> when later content shared its decode chunk"
        )


def validate_open_thinking_generation_prefix(
    parser_class: Any,
    tokenizer: Any,
    chat_template: str,
) -> None:
    """Render the exact serving template and require an open native-think span."""

    rendered_prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "preflight system message"},
            {"role": "user", "content": "preflight user message"},
        ],
        tokenize=False,
        add_generation_prompt=True,
        chat_template=chat_template,
        enable_thinking=True,
        preserve_thinking=True,
        force_nonempty_content=True,
    )
    if not rendered_prompt.endswith("<think>\n"):
        raise RuntimeError(
            "the active Nemotron chat template does not open the native reasoning "
            "span before generation"
        )

    parser = parser_class(tokenizer, tools=None)
    if parser.is_reasoning_end(_encode(tokenizer, rendered_prompt)):
        raise RuntimeError(
            "the Nemotron structured-output gate is already open at the reasoning prefix"
        )


def validate_structured_outputs_in_reasoning(config_class: Any) -> None:
    """Check the pinned vLLM config exposes the first-token grammar setting."""

    config = config_class(enable_in_reasoning=True)
    if config.enable_in_reasoning is not True:
        raise RuntimeError(
            "vLLM did not enable structured-output constraints in reasoning mode"
        )


def verify(
    model_path: Path,
    compat_plugin: Path | None = None,
    chat_template_path: Path | None = None,
    structured_outputs_in_reasoning: bool = False,
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    import vllm
    from transformers import AutoTokenizer
    from vllm.parser.parser_manager import ParserManager

    runtime_version = getattr(vllm, "__version__", None)
    if runtime_version != EXPECTED_VLLM_VERSION:
        raise RuntimeError(
            f"expected vLLM {EXPECTED_VLLM_VERSION}, found {runtime_version!r}"
        )
    parser_class = ParserManager.get_reasoning_parser("nemotron_v3")
    if parser_class is None:
        raise RuntimeError("the pinned vLLM runtime has no nemotron_v3 parser")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), trust_remote_code=True, local_files_only=True
    )
    validate_reasoning_split(parser_class, tokenizer)
    if compat_plugin is not None:
        from consensus_dynamics.nemotron_reasoning_compat import is_parser_patched
        from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager

        if not compat_plugin.is_file():
            raise RuntimeError(f"Nemotron parser plugin is missing: {compat_plugin}")
        ReasoningParserManager.import_reasoning_parser(str(compat_plugin.resolve()))
        from vllm.parser.nemotron_v3 import NemotronV3Parser

        if not is_parser_patched(NemotronV3Parser):
            raise RuntimeError(
                "the pinned Nemotron parser plugin did not install both guarded boundary methods"
            )
        validate_text_boundary_gate(parser_class, tokenizer)
    if chat_template_path is not None:
        if compat_plugin is None:
            raise RuntimeError(
                "the open-thinking template check requires the Nemotron boundary plugin"
            )
        if not chat_template_path.is_file():
            raise RuntimeError(
                f"the active Nemotron chat template is missing: {chat_template_path}"
            )
        validate_open_thinking_generation_prefix(
            parser_class,
            tokenizer,
            chat_template_path.read_text(encoding="utf-8"),
        )
    if structured_outputs_in_reasoning:
        from vllm.config import StructuredOutputsConfig

        validate_structured_outputs_in_reasoning(StructuredOutputsConfig)


def main() -> int:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("model_path", type=Path)
    argument_parser.add_argument("--compat-plugin", type=Path)
    argument_parser.add_argument("--chat-template", type=Path)
    argument_parser.add_argument(
        "--structured-outputs-in-reasoning", action="store_true"
    )
    args = argument_parser.parse_args()
    verify(
        args.model_path,
        compat_plugin=args.compat_plugin,
        chat_template_path=args.chat_template,
        structured_outputs_in_reasoning=args.structured_outputs_in_reasoning,
    )
    if args.structured_outputs_in_reasoning:
        print(
            "PASS Nemotron parser and vLLM structured-output-in-reasoning config"
        )
    elif args.compat_plugin is None:
        print("PASS nemotron_v3 tagged reasoning and force-nonempty-content behavior")
    else:
        print(
            "PASS Nemotron reasoning boundary compatibility, replay guard, "
            "split-token close, constrained-content transition, and active "
            "open-thinking chat-template prefix"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
