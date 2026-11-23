"""Narrow vLLM 0.26.0 workaround for split Nemotron ``</think>`` tokens.

The registered Nemotron parser checks whether ``</think>`` is one tokenizer
ID. Nano v2 and Super encode that boundary as several IDs, so structured JSON
decoding never starts. This module patches only that boundary check for the
existing Nemotron parser class; the reasoning parser and action schema remain
unchanged.
"""

from __future__ import annotations

import hashlib
import inspect
import textwrap
from collections.abc import Iterable, Sequence
from typing import Any


EXPECTED_VLLM_VERSION = "0.26.0"
EXPECTED_PARSER_METHOD_SHA256 = (
    "27b19db9ad4a2a43b3421074216211f3ce3fef00401b3b15070e737f1b942744"
)
REASONING_START = "<think>"
REASONING_END = "</think>"
MAX_DECODE_LOOKBACK_TOKENS = 64
_PATCH_MARKER = "_amos_nemotron_text_boundary_compat_v1"


def method_source_sha256(method: Any) -> str:
    """Hash a normalized Python method body for the pinned-runtime guard."""

    source = textwrap.dedent(inspect.getsource(method)).strip()
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _decode_tail(tokenizer: Any, token_ids: Sequence[int]) -> str:
    return tokenizer.decode(
        list(token_ids[-MAX_DECODE_LOOKBACK_TOKENS:]),
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


def _observe_reasoning_state(parser: Any, token_ids: Sequence[int]) -> bool:
    """Track the newest open reasoning span and recognize a completed suffix."""

    text = _decode_tail(parser.model_tokenizer, token_ids)
    latest_start = text.rfind(REASONING_START)
    latest_end = text.rfind(REASONING_END)

    if latest_start > latest_end:
        setattr(parser, _PATCH_MARKER + "_open", True)
        setattr(parser, _PATCH_MARKER + "_ended", False)
    elif (
        getattr(parser, _PATCH_MARKER + "_open", False)
        and latest_end > latest_start
    ):
        setattr(parser, _PATCH_MARKER + "_open", False)
        setattr(parser, _PATCH_MARKER + "_ended", True)
        return True

    return bool(getattr(parser, _PATCH_MARKER + "_ended", False))


def patch_parser_class(
    parser_class: type,
    *,
    expected_method_sha256: str = EXPECTED_PARSER_METHOD_SHA256,
) -> None:
    """Patch the registered Nemotron parser's engine boundary methods."""

    current_method = parser_class.is_reasoning_end
    if getattr(current_method, _PATCH_MARKER, False):
        return

    actual_hash = method_source_sha256(current_method)
    if actual_hash != expected_method_sha256:
        raise RuntimeError(
            "Nemotron parser boundary source differs from the pinned vLLM 0.26.0 "
            f"implementation: expected {expected_method_sha256}, found {actual_hash}"
        )
    native_is_reasoning_end = current_method

    def compatible_is_reasoning_end(
        self: Any, input_ids: Sequence[int]
    ) -> bool:
        if _observe_reasoning_state(self, input_ids):
            return True
        if getattr(self, _PATCH_MARKER + "_open", False):
            return False
        return bool(native_is_reasoning_end(self, input_ids))

    def compatible_is_reasoning_end_streaming(
        self: Any, input_ids: Sequence[int], delta_ids: Iterable[int]
    ) -> bool:
        all_ids = list(input_ids)
        delta = list(delta_ids)
        if not delta:
            return compatible_is_reasoning_end(self, all_ids)

        if len(all_ids) >= len(delta) and all_ids[-len(delta) :] == delta:
            prefix = all_ids[: -len(delta)]
            if not getattr(self, _PATCH_MARKER + "_open", False):
                _observe_reasoning_state(self, prefix)
            for offset in range(1, len(delta) + 1):
                if _observe_reasoning_state(self, prefix + delta[:offset]):
                    return True
            return False

        return compatible_is_reasoning_end(self, all_ids)

    compatible_is_reasoning_end.__name__ = current_method.__name__
    compatible_is_reasoning_end.__qualname__ = current_method.__qualname__
    setattr(compatible_is_reasoning_end, _PATCH_MARKER, True)
    compatible_is_reasoning_end_streaming.__name__ = "is_reasoning_end_streaming"
    compatible_is_reasoning_end_streaming.__qualname__ = (
        parser_class.__qualname__ + ".is_reasoning_end_streaming"
    )
    setattr(compatible_is_reasoning_end_streaming, _PATCH_MARKER, True)
    parser_class.is_reasoning_end = compatible_is_reasoning_end
    parser_class.is_reasoning_end_streaming = compatible_is_reasoning_end_streaming


def is_parser_patched(parser_class: type) -> bool:
    """Return whether both engine boundary methods carry this exact patch."""

    return bool(
        getattr(parser_class.is_reasoning_end, _PATCH_MARKER, False)
        and getattr(parser_class.is_reasoning_end_streaming, _PATCH_MARKER, False)
    )


def install_for_vllm() -> None:
    """Install the guarded patch when vLLM loads this file as a parser plugin."""

    import vllm
    from vllm.parser.nemotron_v3 import NemotronV3Parser

    runtime_version = getattr(vllm, "__version__", None)
    if runtime_version != EXPECTED_VLLM_VERSION:
        raise RuntimeError(
            f"Nemotron compatibility plugin requires vLLM {EXPECTED_VLLM_VERSION}; "
            f"found {runtime_version!r}"
        )
    patch_parser_class(NemotronV3Parser)
