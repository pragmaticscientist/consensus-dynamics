#!/usr/bin/env python3
"""Write-free pinned-runtime preflight for Nemotron thinking compatibility."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from consensus_dynamics import nemotron_thinking_compat as compat
from verify_nemotron_parser import validate_reasoning_split


def verify(model_key: str, model_path: Path, chat_template: Path, *, eos_guard: bool = False,
           handoff_v4: bool = False) -> None:
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager
    from vllm.v1.sample.logits_processor.interface import BatchUpdate, MoveDirectionality
    import vllm.utils.torch_utils as torch_utils

    # Only this CPU preflight process; GPU workers retain stock pinned transfers.
    torch_utils.PIN_MEMORY = False
    if model_key not in compat.MODEL_KEYS:
        raise RuntimeError("thinking compatibility preflight requires Nano or Super")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=True)
    plugin = Path(__file__).with_name("nemotron_thinking_compat_plugin.py")
    ReasoningParserManager.import_reasoning_parser(str(plugin))
    parser_class = ReasoningParserManager.get_reasoning_parser("nemotron_v3")
    validate_reasoning_split(parser_class, tokenizer)
    if handoff_v4:
        if model_key != "nemotron-super-49b-v1-5-fp8":
            raise RuntimeError("handoff v4 preflight is restricted to Nemotron Super")
        from consensus_dynamics.nemotron_thinking_handoff import install_handoff_compatibility
        install_handoff_compatibility()
    encode = lambda text: list(tokenizer.encode(text, add_special_tokens=False))
    config = SimpleNamespace(reasoning_start_token_ids=encode(compat.START),
                             reasoning_end_token_ids=encode(compat.END))
    # Exercise the explicit worker's factory installation without initializing a
    # GPU, loading weights, or modifying the stock factory outside this context.
    from unittest.mock import patch
    from vllm.v1.worker import gpu_input_batch
    from vllm.v1.worker.gpu_worker import Worker
    if eos_guard:
        from consensus_dynamics.nemotron_thinking_eos_guard import make_budget_holder_class
        from consensus_dynamics.nemotron_thinking_eos_guard_worker import NemotronThinkingEOSGuardWorker
        selected_worker = NemotronThinkingEOSGuardWorker
        holder_class = make_budget_holder_class()
    else:
        from consensus_dynamics.nemotron_thinking_worker import NemotronThinkingWorker
        selected_worker = NemotronThinkingWorker
        holder_class = compat.make_budget_holder_class()
    from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS
    eos_token_ids = AutoConfig.from_pretrained(
        str(model_path), local_files_only=True, trust_remote_code=True
    ).eos_token_id
    eos_token_ids = tuple(eos_token_ids if isinstance(eos_token_ids, list) else [eos_token_ids])

    def make_holder(max_num_seqs: int):
        holder_kwargs = {"tokenizer": tokenizer}
        if eos_guard:
            holder_kwargs["eos_token_ids"] = eos_token_ids
        return holder_class(config, max_num_seqs, 0, torch.device("cpu"), False, **holder_kwargs)

    worker_config = SimpleNamespace(
        model_config=SimpleNamespace(model=str(model_path), hf_config=SimpleNamespace(
            architectures=[VLLM_MODEL_SPECS[model_key].architecture], eos_token_id=eos_token_ids)),
        structured_outputs_config=SimpleNamespace(reasoning_parser="nemotron_v3",
            enable_in_reasoning=False, backend="xgrammar", disable_any_whitespace=True),
        reasoning_config=SimpleNamespace(reasoning_start_str=compat.START, reasoning_end_str=compat.END),
        speculative_config=None)
    original_factory = gpu_input_batch.maybe_create_thinking_budget_state_holder
    with patch.object(Worker, "__init__", return_value=None), \
         patch("vllm.tokenizers.cached_tokenizer_from_config", return_value=tokenizer), \
         patch.object(gpu_input_batch, "maybe_create_thinking_budget_state_holder", original_factory):
        selected_worker(worker_config)
        factory = gpu_input_batch.maybe_create_thinking_budget_state_holder
        assert factory is not original_factory
        wired_holder = factory(config, 1, 0, torch.device("cpu"), False)
        assert type(wired_holder).__name__ == (
            "NemotronEOSGuardBudgetHolder" if eos_guard else "NemotronBudgetHolder"
        )
    assert gpu_input_batch.maybe_create_thinking_budget_state_holder is original_factory
    if eos_guard:
        budgeted = factory(config, 1, 0, torch.device("cpu"), False)
        budgeted.sync_batch(BatchUpdate(1, [], [(
            0, SimpleNamespace(thinking_token_budget=8), [], [filler := encode("test")[0]],
        )], []))
        budgeted.update_state([[filler]], None)
        eos_logits = budgeted.apply_to_logits(torch.zeros(1, len(tokenizer)), False, None)
        assert all(torch.isneginf(eos_logits[0, eos_id]) for eos_id in eos_token_ids)
        closed_output = encode("short reasoning</think>")
        closed = factory(config, 1, 0, torch.device("cpu"), False)
        closed.sync_batch(BatchUpdate(1, [], [(
            0, SimpleNamespace(thinking_token_budget=8), [], closed_output,
        )], []))
        closed.update_state([closed_output], None)
        closed_logits = closed.apply_to_logits(torch.zeros(1, len(tokenizer)), False, None)
        assert closed._state[0]["amos_closed"]
        assert all(torch.isfinite(closed_logits[0, eos_id]) for eos_id in eos_token_ids)
    if handoff_v4:
        verify_handoff_v4(tokenizer, parser_class)
    template = chat_template.read_text()
    suffix = ("<think>\n" if model_key == "nemotron-nano-9b-v2"
              else "<|start_header_id|>assistant<|end_header_id|>\n\n")
    messages = [{"role": "system", "content": "preflight"},
                {"role": "user", "content": "preflight"}]
    filler = encode("test")[0]
    for replay in (False, True):
        history = messages if not replay else messages + [
            {"role": "assistant", "content": '{"action":"stay"}', "reasoning": "previous trace"},
            {"role": "user", "content": "next preflight turn"}]
        rendered = tokenizer.apply_chat_template(
            history, tokenize=False, add_generation_prompt=True, chat_template=template,
            enable_thinking=True, preserve_thinking=True, force_nonempty_content=True)
        if not rendered.endswith(suffix):
            raise RuntimeError("native thinking template suffix changed")
        if replay and "previous trace" not in rendered:
            raise RuntimeError("prepared template lost reasoning history")
        prompt = encode(rendered)
        for opener in ("", "<think>\n"):
            for budget in (0, 1, 8, 2048):
                holder = make_holder(2)
                output = encode(opener)
                holder.sync_batch(BatchUpdate(1, [], [(0, SimpleNamespace(thinking_token_budget=budget), prompt, output)], []))
                gate = parser_class(tokenizer)
                assert not gate.is_reasoning_end(prompt), "history prematurely enabled JSON"
                for n in range(budget):
                    holder.update_state([output], None)
                    assert not holder._state[0]["force_index"], (budget, n)
                    output.append(filler)
                    assert not gate.is_reasoning_end_streaming(prompt + output, [filler])
                holder.update_state([output], None)
                assert holder._state[0]["force_index"] == [0], "budget was not enforced exactly"
                for index, expected in enumerate(config.reasoning_end_token_ids):
                    holder.update_state([output], None)
                    logits = holder.apply_to_logits(torch.zeros(1, len(tokenizer)), False, None)
                    token = int(logits.argmax())
                    assert token == expected, (index, token, expected)
                    output.append(token)
                    assert gate.is_reasoning_end_streaming(prompt + output, [token]) == (index == len(config.reasoning_end_token_ids) - 1)
                holder.update_state([output], None)
                assert holder._state[0]["amos_closed"]
                # Exercise the stock batch lifecycle after a completed budget.
                holder.sync_batch(BatchUpdate(1, [], [], [(0, 1, MoveDirectionality.UNIDIRECTIONAL)]))
                assert 0 not in holder._state and holder._state[1]["amos_closed"]
                holder.sync_batch(BatchUpdate(0, [1], [], []))
                assert not holder.has_tracked_requests()
        for close in ("</think>", "</think>\n", "</think>\n\n", '</think>{"action":"stay"}'):
            holder = make_holder(1)
            output = encode("short reasoning" + close)
            holder.sync_batch(BatchUpdate(1, [], [(0, SimpleNamespace(thinking_token_budget=2048), prompt, output)], []))
            gate = parser_class(tokenizer)
            assert not gate.is_reasoning_end(prompt)
            assert gate.is_reasoning_end_streaming(prompt + output, output)
            holder.update_state([output], None)
            assert holder._state[0]["amos_closed"] and not holder._state[0]["force_index"]
            output.extend([filler] * 2050)
            holder.update_state([output], None)
            assert not holder._state[0]["force_index"], "budget forced tokens into final content"
    print(f"PASS {model_key}: pinned parser/worker budget, native template/history, exact 2048-token cap, natural/forced split closes, JSON gate, batch moves/removals")


def verify_handoff_v4(tokenizer, parser_class) -> None:
    """Exercise the patched manager and real xgrammar matcher without weights."""
    import json
    import xgrammar as xgr
    from vllm.v1.structured_output import StructuredOutputManager
    from vllm.v1.structured_output.backend_types import StructuredOutputOptions
    from vllm.v1.structured_output.backend_xgrammar import XgrammarGrammar
    from consensus_dynamics.experiment import ACTION_FORMAT

    encode = lambda text: list(tokenizer.encode(text, add_special_tokens=False))
    decode = lambda ids: tokenizer.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tokenizer), max_threads=1)
    compiled = compiler.compile_json_schema(
        json.dumps(ACTION_FORMAT["schema"]), any_whitespace=False
    )
    prompt = encode("preflight prompt")

    def exercise(completion: str, *, expected_valid: bool) -> tuple[Any, Any]:
        reasoner = parser_class(
            tokenizer, tools=None,
            chat_template_kwargs={"enable_thinking": True, "force_nonempty_content": True},
        )
        manager = StructuredOutputManager.__new__(StructuredOutputManager)
        manager._get_reasoner = lambda _request: reasoner
        manager.enable_in_reasoning = False
        manager.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(model="/models/Llama-3_3-Nemotron-Super-49B-v1_5-FP8"),
            speculative_config=None,
        )
        grammar = XgrammarGrammar(
            vocab_size=len(tokenizer), matcher=xgr.GrammarMatcher(compiled), ctx=compiled
        )
        structured = SimpleNamespace(
            reasoning_ended=None,
            grammar=grammar,
            structured_output_key=(StructuredOutputOptions.JSON, json.dumps(ACTION_FORMAT["schema"])),
            reasoning_end_token_index=None,
        )
        request = SimpleNamespace(
            use_structured_output=True,
            structured_output_request=structured,
            prompt_token_ids=prompt,
            all_token_ids=list(prompt),
            num_computed_tokens=len(prompt),
            num_output_placeholders=0,
        )
        if manager.should_fill_bitmask(request):
            raise RuntimeError("native reasoning gate enabled JSON before the close")
        tokens = encode(completion)
        rejected = False
        advanced = False
        for token in tokens:
            request.all_token_ids.append(token)
            request.num_computed_tokens = len(request.all_token_ids) - 1
            if manager.should_advance(request):
                advanced = True
                accepted = grammar.accept_tokens(
                    "nemotron-handoff-preflight",
                    manager.trim_reasoning_for_advance(request, [token]),
                )
                if not accepted:
                    rejected = True
                    break
        if not advanced:
            raise RuntimeError("handoff preflight did not reach the structured-output phase")
        if rejected == expected_valid:
            raise RuntimeError(
                f"handoff preflight validity mismatch for completion {completion!r}"
            )
        return grammar, compiled

    # The first string forces Super's known mixed boundary token to be consumed
    # before the remaining JSON tokens are advanced by the manager.
    merged = 'short reasoning</think>{"action": "stay"}'
    grammar, _ = exercise(merged, expected_valid=True)
    duplicate = encode('{"action": "switch"}')
    if grammar.validate_tokens(duplicate):
        raise RuntimeError("handoff preflight accepted a second fresh JSON object")
    for close in ("</think>", "</think>\n", "</think>\n\n"):
        exercise('short reasoning' + close + '{"action": "stay"}', expected_valid=True)
    exercise('short reasoning</think>x{"action": "stay"}', expected_valid=False)
    print("PASS Nemotron Super v4 handoff: actual manager transition, xgrammar prefix consumption, clean/newline closes, malformed prefix rejection, duplicate-object rejection")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-key", required=True, choices=sorted(compat.MODEL_KEYS))
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--chat-template", required=True, type=Path)
    parser.add_argument("--eos-guard", action="store_true")
    parser.add_argument("--handoff-v4", action="store_true")
    args = parser.parse_args()
    verify(args.model_key, args.model_path, args.chat_template,
           eos_guard=args.eos_guard, handoff_v4=args.handoff_v4)


if __name__ == "__main__":
    main()
