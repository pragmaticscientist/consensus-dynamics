"""vLLM Chat Completions transport for the active stay/switch protocol."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping

from .core import ExperimentError, MAX_OUTPUT_TOKENS
from .experiment import (
    ACTION_FORMAT,
    ActionResponse,
    CategoricalResponse,
    categorical_format,
    parse_action_response,
    parse_categorical_response,
)
from .vllm_activation import (
    CAPTURE_PROFILES,
    ActivationCaptureReference,
    activation_capture_reference,
    build_activation_request_id,
    request_seed_for_round,
    validate_activation_capture,
)
from .vllm_retry import (
    FAILURE_CLASS_TECHNICAL,
    FAILURE_CLASS_UNUSABLE_GENERATION,
    REQUEST_RETRY_PROFILE_NONE,
    derive_resample_seed,
    request_retry_policy,
)
from .vllm_model_registry import (
    INSTRUCTION_TRANSPORT_FIRST_USER_MESSAGE,
    INSTRUCTION_TRANSPORT_SYSTEM_MESSAGE,
)
from .memory_treatments import LAST_STATE_ONLY, MEMORY_TREATMENTS, NO_THINKING_HISTORY


LOGGER = logging.getLogger(__name__)


class VLLMResponseError(ExperimentError):
    """A rejected vLLM response with JSON-safe raw-output evidence."""

    def __init__(
        self,
        message: str,
        *,
        evidence: dict[str, Any],
        failure_class: str = FAILURE_CLASS_UNUSABLE_GENERATION,
    ) -> None:
        super().__init__(message)
        self.evidence = evidence
        self.failure_class = failure_class


class VLLMStaySwitchClient:
    """Adapt vLLM's stateless chat endpoint to :class:`StaySwitchClient`."""

    max_retries = 0
    reasoning_summary = None

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        sampling_seed: int,
        agent_index: int,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = -1,
        min_p: float | None = None,
        presence_penalty: float | None = None,
        repetition_penalty: float | None = None,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
        thinking: bool = True,
        thinking_interface: str = "qwen",
        preserve_reasoning_history: bool = True,
        memory_condition: str | None = None,
        force_nonempty_content: bool = False,
        thinking_token_budget: int | None = None,
        reasoning_effort: str | None = None,
        instruction_transport: str = INSTRUCTION_TRANSPORT_SYSTEM_MESSAGE,
        timeout_seconds: float = 600.0,
        request_retry_profile: str = REQUEST_RETRY_PROFILE_NONE,
        activation_capture_dir: str | Path | None = None,
        activation_capture_namespace: str | None = None,
        activation_capture_profile: str | None = None,
    ) -> None:
        if type(agent_index) is not int or agent_index < 0:
            raise ValueError("agent_index must be a non-negative integer")
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        request_retry_policy(request_retry_profile)
        if thinking_interface not in {"legacy", "qwen", "gpt-oss"}:
            raise ValueError(f"unsupported thinking interface: {thinking_interface!r}")
        if instruction_transport not in {
            INSTRUCTION_TRANSPORT_SYSTEM_MESSAGE,
            INSTRUCTION_TRANSPORT_FIRST_USER_MESSAGE,
        }:
            raise ValueError(f"unsupported instruction transport: {instruction_transport!r}")
        if (activation_capture_dir is None) != (
            activation_capture_namespace is None
        ):
            raise ValueError(
                "activation_capture_dir and activation_capture_namespace "
                "must be supplied together"
            )
        if (activation_capture_dir is None) != (activation_capture_profile is None):
            raise ValueError(
                "activation_capture_dir and activation_capture_profile "
                "must be supplied together"
            )
        if (
            activation_capture_profile is not None
            and activation_capture_profile not in CAPTURE_PROFILES
        ):
            raise ValueError("unsupported activation capture profile")
        capture_dir: Path | None = None
        if activation_capture_dir is not None:
            capture_dir = Path(activation_capture_dir)
            if not capture_dir.is_absolute():
                raise ValueError("activation_capture_dir must be an absolute path")
            if (
                type(activation_capture_namespace) is not str
                or not activation_capture_namespace.strip()
            ):
                raise ValueError(
                    "activation_capture_namespace must be a non-empty string"
                )
            capture_dir = capture_dir.resolve()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.sampling_seed = sampling_seed
        self.agent_index = agent_index
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.presence_penalty = presence_penalty
        self.repetition_penalty = repetition_penalty
        self.max_output_tokens = max_output_tokens
        self.thinking = thinking
        self.thinking_interface = thinking_interface
        if memory_condition is not None and memory_condition not in MEMORY_TREATMENTS:
            raise ValueError(f"unsupported memory condition: {memory_condition!r}")
        self.memory_condition = memory_condition
        self.preserve_reasoning_history = (
            preserve_reasoning_history and memory_condition is None
        )
        if type(force_nonempty_content) is not bool:
            raise ValueError("force_nonempty_content must be a boolean")
        if force_nonempty_content and (
            not thinking or thinking_interface != "legacy"
        ):
            raise ValueError(
                "force_nonempty_content requires enabled legacy thinking"
            )
        self.force_nonempty_content = force_nonempty_content
        self.thinking_token_budget = thinking_token_budget
        self.reasoning_effort = reasoning_effort
        self.instruction_transport = instruction_transport
        self.timeout_seconds = timeout_seconds
        self.request_retry_profile = request_retry_profile
        self.activation_capture_dir = capture_dir
        self.activation_capture_namespace = activation_capture_namespace
        self.activation_capture_profile = activation_capture_profile
        self._histories: dict[str, tuple[dict[str, Any], ...]] = {}
        self._activation_references: dict[str, ActivationCaptureReference] = {}
        self._lock = threading.Lock()

    def restore_history(self, messages: list[dict[str, Any]]) -> str:
        """Import completed original turns without generation or reasoning edits."""
        import copy
        if (self.memory_condition is not None or self.instruction_transport != INSTRUCTION_TRANSPORT_SYSTEM_MESSAGE
            or not messages or messages[0].get("role") != "system"
            or type(messages[0].get("content")) is not str
            or len(messages) < 3 or len(messages) % 2 != 1):
            raise ExperimentError("invalid saved full-history conversation")
        for index, message in enumerate(messages[1:], 1):
            expected = "user" if index % 2 else "assistant"
            if message.get("role") != expected or type(message.get("content")) is not str:
                raise ExperimentError("saved history has invalid turn structure")
            if set(message) - {"role", "content", "reasoning"} or (expected == "user" and "reasoning" in message):
                raise ExperimentError("saved history has unsupported message fields")
            if expected == "assistant":
                try:
                    action = json.loads(message["content"])
                except ValueError as exc:
                    raise ExperimentError("saved assistant action is invalid") from exc
                if type(action) is not dict or set(action) != {"action"} or action["action"] not in ("stay", "switch"):
                    raise ExperimentError("saved assistant action is invalid")
                if "reasoning" in message and (not self.preserve_reasoning_history or type(message["reasoning"]) is not str):
                    raise ExperimentError("cannot preserve saved reasoning")
        frozen = copy.deepcopy(messages)
        digest = hashlib.sha256(json.dumps(frozen, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        response_id = f"restored-a{self.agent_index}-{digest}"
        with self._lock:
            self._histories[response_id] = tuple(frozen)
        return response_id

    def _add_optional_sampling_parameters(self, payload: dict[str, Any]) -> None:
        for name in ("min_p", "presence_penalty", "repetition_penalty"):
            value = getattr(self, name)
            if value is not None:
                payload[name] = value

    @staticmethod
    def _round_index(messages: list[dict[str, str]]) -> int:
        return sum(message["role"] == "user" for message in messages) - 1

    def _request_seed(self, messages: list[dict[str, str]]) -> int:
        return request_seed_for_round(
            sampling_seed=self.sampling_seed,
            agent_index=self.agent_index,
            round_number=self._round_index(messages) + 1,
        )

    def _messages_for_turn(
        self,
        *,
        instructions: str,
        prompt: str,
        previous_response_id: str | None,
        memory_condition: str | None = None,
    ) -> list[dict[str, Any]]:
        if memory_condition == LAST_STATE_ONLY:
            if self.instruction_transport == INSTRUCTION_TRANSPORT_FIRST_USER_MESSAGE:
                return [{"role": "user", "content": f"{instructions}\n\n{prompt}"}]
            return [
                {"role": "system", "content": instructions},
                {"role": "user", "content": prompt},
            ]
        if previous_response_id is None:
            if self.instruction_transport == INSTRUCTION_TRANSPORT_FIRST_USER_MESSAGE:
                return [{"role": "user", "content": f"{instructions}\n\n{prompt}"}]
            return [
                {"role": "system", "content": instructions},
                {"role": "user", "content": prompt},
            ]

        with self._lock:
            history = self._histories.get(previous_response_id)
        if history is None:
            raise ExperimentError(f"unknown previous response id: {previous_response_id}")
        messages = [dict(message) for message in history]
        if memory_condition == NO_THINKING_HISTORY:
            for message in messages:
                message.pop("reasoning", None)
                message.pop("reasoning_content", None)
        expected_first_role = (
            "user"
            if self.instruction_transport == INSTRUCTION_TRANSPORT_FIRST_USER_MESSAGE
            else "system"
        )
        if not messages or messages[0].get("role") != expected_first_role:
            raise ExperimentError("conversation history has an invalid instruction transport")
        if expected_first_role == "system":
            messages[0] = {"role": "system", "content": instructions}
        messages.append({"role": "user", "content": prompt})
        return messages

    def activation_reference(
        self,
        response_id: str,
    ) -> ActivationCaptureReference | None:
        """Return the expected capture files for a completed response."""
        with self._lock:
            return self._activation_references.get(response_id)

    def create_categorical(
        self,
        *,
        instructions: str,
        prompt: str,
        previous_response_id: str | None,
        schema_name: str,
        fields: Mapping[str, tuple[str, ...]],
    ) -> CategoricalResponse:
        """Issue a schema-constrained non-action turn on an existing chat."""

        messages = self._messages_for_turn(
            instructions=instructions,
            prompt=prompt,
            previous_response_id=previous_response_id,
        )
        response_schema = categorical_format(name=schema_name, fields=fields)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": self.max_output_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "seed": self._request_seed(messages),
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": response_schema["name"],
                    "strict": response_schema["strict"],
                    "schema": response_schema["schema"],
                },
            },
            "include_reasoning": self.thinking,
        }
        self._add_optional_sampling_parameters(payload)
        if self.thinking_interface in {"legacy", "qwen"}:
            payload["chat_template_kwargs"] = {
                "enable_thinking": self.thinking,
                "preserve_thinking": self.preserve_reasoning_history,
            }
            if self.force_nonempty_content:
                payload["chat_template_kwargs"]["force_nonempty_content"] = True
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.thinking and self.thinking_token_budget is not None:
            payload["thinking_token_budget"] = self.thinking_token_budget

        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": "Bearer local-vllm",
                "Content-Type": "application/json",
                "User-Agent": "amos-stay-switch-vllm/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout_seconds
            ) as http_response:
                raw = json.loads(http_response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ExperimentError(f"vLLM HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ExperimentError(f"vLLM connection failed: {exc}") from exc

        evidence = self._response_evidence(raw)
        try:
            choices = raw["choices"]
            if type(choices) is not list or len(choices) != 1:
                raise TypeError("response must contain exactly one choice")
            choice = choices[0]
            if type(choice) is not dict or choice.get("finish_reason") != "stop":
                raise TypeError("completion did not stop cleanly")
            message = choice["message"]
            if type(message) is not dict:
                raise TypeError("assistant message is not an object")
            content = message["content"]
            reasoning_trace = self._reasoning_trace(message)
            response_id = raw["id"]
            usage = raw["usage"]
            prompt_tokens = usage["prompt_tokens"]
            completion_tokens = usage["completion_tokens"]
            if type(content) is not str or not content:
                raise TypeError("assistant content is empty or non-text")
            if self.thinking_interface == "gpt-oss":
                content, embedded_reasoning = self._normalize_gpt_oss_content(
                    content, reasoning_trace
                )
                if reasoning_trace is None:
                    reasoning_trace = embedded_reasoning
            if type(response_id) is not str or not response_id:
                raise TypeError("response id is missing")
            if type(prompt_tokens) is not int or prompt_tokens < 0:
                raise TypeError("prompt token count is invalid")
            if type(completion_tokens) is not int or completion_tokens < 0:
                raise TypeError("completion token count is invalid")
            prompt_details = usage.get("prompt_tokens_details") or {}
            if type(prompt_details) is not dict:
                raise TypeError("prompt token details are invalid")
            cached_tokens = prompt_details.get("cached_tokens", 0) or 0
            if type(cached_tokens) is not int or not 0 <= cached_tokens <= prompt_tokens:
                raise TypeError("cached prompt token count is invalid")
        except (KeyError, TypeError) as exc:
            raise VLLMResponseError(
                f"invalid vLLM response: {exc}", evidence=evidence
            ) from exc

        output: list[dict[str, Any]] = []
        if reasoning_trace:
            output.append(
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": reasoning_trace}],
                }
            )
        output.append(
            {"type": "message", "content": [{"type": "output_text", "text": content}]}
        )
        try:
            parsed = parse_categorical_response(
                {
                    "id": response_id,
                    "status": "completed",
                    "output": output,
                    "usage": {
                        "input_tokens": prompt_tokens,
                        "output_tokens": completion_tokens,
                        "input_tokens_details": {"cached_tokens": cached_tokens},
                    },
                },
                fields=fields,
            )
        except ExperimentError as exc:
            raise VLLMResponseError(str(exc), evidence=evidence) from exc

        assistant_message: dict[str, Any] = {"role": "assistant", "content": content}
        if self.thinking and self.preserve_reasoning_history and reasoning_trace:
            assistant_message["reasoning"] = reasoning_trace
        with self._lock:
            self._histories[response_id] = tuple(messages + [assistant_message])
        return parsed

    def activation_references(self) -> tuple[ActivationCaptureReference, ...]:
        """Return completed capture references in request-completion order."""
        with self._lock:
            return tuple(self._activation_references.values())

    @staticmethod
    def _response_format() -> dict[str, Any]:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": ACTION_FORMAT["name"],
                "strict": ACTION_FORMAT["strict"],
                "schema": ACTION_FORMAT["schema"],
            },
        }

    @staticmethod
    def _response_evidence(raw: Any) -> dict[str, Any]:
        """Retain rejected output evidence without copying experiment prompts."""
        if type(raw) is not dict:
            return {"response_type": type(raw).__name__}
        evidence: dict[str, Any] = {}
        response_id = raw.get("id")
        if type(response_id) is str:
            evidence["response_id"] = response_id
        choices = raw.get("choices")
        if type(choices) is list and choices and type(choices[0]) is dict:
            choice = choices[0]
            evidence["finish_reason"] = choice.get("finish_reason")
            message = choice.get("message")
            if type(message) is dict:
                for field in ("content", "reasoning", "reasoning_content"):
                    value = message.get(field)
                    if value is None:
                        evidence[field] = None
                    elif type(value) is str:
                        evidence[field] = value[:4096]
                        if len(value) > 4096:
                            evidence[f"{field}_truncated"] = True
        usage = raw.get("usage")
        if type(usage) is dict:
            evidence["usage"] = {
                field: usage[field]
                for field in (
                    "prompt_tokens",
                    "completion_tokens",
                    "prompt_tokens_details",
                )
                if field in usage
            }
        return evidence

    @staticmethod
    def _reasoning_trace(message: dict[str, Any]) -> str | None:
        candidates = [
            message.get("reasoning"),
            message.get("reasoning_content"),
        ]
        nonempty = [value for value in candidates if type(value) is str and value]
        invalid = [
            value for value in candidates if value is not None and type(value) is not str
        ]
        if invalid:
            raise TypeError("assistant reasoning trace is non-text")
        if len(set(nonempty)) > 1:
            raise TypeError("assistant returned conflicting reasoning fields")
        return nonempty[0] if nonempty else None

    @staticmethod
    def _normalize_gpt_oss_content(
        content: str,
        reasoning_trace: str | None,
    ) -> tuple[str, str | None]:
        """Separate a trailing valid JSON payload from GPT-OSS visible prose."""

        if reasoning_trace is not None:
            return content, reasoning_trace
        try:
            json.loads(content)
            return content, None
        except json.JSONDecodeError:
            pass
        decoder = json.JSONDecoder()
        for index, character in enumerate(content):
            if character != "{":
                continue
            try:
                parsed, end = decoder.raw_decode(content[index:])
            except json.JSONDecodeError:
                continue
            if type(parsed) is dict and not content[index + end :].strip():
                return (
                    json.dumps(parsed, separators=(",", ":")),
                    content[:index].strip() or None,
                )
        return content, None

    def create_action(
        self,
        *,
        instructions: str,
        prompt: str,
        previous_response_id: str | None,
        round_number: int | None = None,
    ) -> ActionResponse:
        messages = self._messages_for_turn(
            instructions=instructions,
            prompt=prompt,
            previous_response_id=previous_response_id,
            memory_condition=self.memory_condition,
        )

        base_payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": self.max_output_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "response_format": self._response_format(),
            "include_reasoning": self.thinking,
        }
        self._add_optional_sampling_parameters(base_payload)
        if self.thinking_interface == "legacy":
            base_payload["chat_template_kwargs"] = {
                "enable_thinking": self.thinking,
                "preserve_thinking": self.preserve_reasoning_history,
            }
        elif self.thinking_interface == "qwen":
            base_payload["chat_template_kwargs"] = {
                "enable_thinking": self.thinking,
                "preserve_thinking": self.preserve_reasoning_history,
            }
        if self.force_nonempty_content:
            base_payload.setdefault("chat_template_kwargs", {})[
                "force_nonempty_content"
            ] = True
        if self.reasoning_effort is not None:
            base_payload["reasoning_effort"] = self.reasoning_effort
        if self.thinking and self.thinking_token_budget is not None:
            base_payload["thinking_token_budget"] = self.thinking_token_budget

        policy = request_retry_policy(self.request_retry_profile)
        round_number = (
            round_number
            if round_number is not None
            else self._round_index(messages) + 1
        )
        active_seed = request_seed_for_round(
            sampling_seed=self.sampling_seed,
            agent_index=self.agent_index,
            round_number=round_number,
        )
        used_seeds = {active_seed}
        resample_index = 0
        technical_failure_count = 0
        attempts: list[dict[str, Any]] = []
        for attempt in range(1, policy.max_attempts + 1):
            payload = dict(base_payload)
            payload["seed"] = active_seed
            request_id: str | None = None
            expected_response_id: str | None = None
            if self.activation_capture_dir is not None:
                assert self.activation_capture_namespace is not None
                assert self.activation_capture_profile is not None
                request_id = build_activation_request_id(
                    namespace=self.activation_capture_namespace,
                    sampling_seed=self.sampling_seed,
                    agent_index=self.agent_index,
                    round_number=round_number,
                    request_attempt=attempt,
                    capture_profile=self.activation_capture_profile,
                )
                payload["request_id"] = request_id
                payload["return_token_ids"] = True
                expected_response_id = f"chatcmpl-{request_id}"
            record: dict[str, Any] = {
                "attempt": attempt,
                "seed_mode": "registered" if resample_index == 0 else "derived",
                "resample_index": resample_index,
                "request_seed": active_seed,
                "request_id": request_id,
            }
            try:
                parsed, assistant_message, capture_reference = (
                    self._create_action_attempt(
                        payload=payload,
                        request_seed=active_seed,
                        expected_response_id=expected_response_id,
                    )
                )
            except VLLMResponseError as exc:
                record.update(
                    {
                        "status": "rejected",
                        "error_classification": exc.failure_class,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                        "evidence": exc.evidence,
                    }
                )
                evidence_usage = exc.evidence.get("usage")
                if type(evidence_usage) is dict:
                    record["usage"] = evidence_usage
                attempts.append(record)
                if attempt == policy.max_attempts:
                    if self.request_retry_profile == REQUEST_RETRY_PROFILE_NONE:
                        raise
                    raise VLLMResponseError(
                        f"vLLM action request exhausted {attempt} attempts",
                        evidence={"request_attempts": attempts},
                        failure_class=exc.failure_class,
                    ) from exc
                LOGGER.warning(
                    "agent %d round %d vLLM attempt %d rejected (%s): %s",
                    self.agent_index,
                    round_number,
                    attempt,
                    exc.failure_class,
                    exc,
                )
                if exc.failure_class == FAILURE_CLASS_TECHNICAL:
                    time.sleep(
                        policy.technical_backoff_seconds[technical_failure_count]
                    )
                    technical_failure_count += 1
                elif exc.failure_class == FAILURE_CLASS_UNUSABLE_GENERATION:
                    resample_index += 1
                    active_seed = derive_resample_seed(
                        sampling_seed=self.sampling_seed,
                        agent_index=self.agent_index,
                        round_number=round_number,
                        resample_index=resample_index,
                        used_seeds=used_seeds,
                    )
                    used_seeds.add(active_seed)
                else:  # Defensive: retry policy classifications are closed.
                    raise
                continue

            record.update(
                {
                    "status": "accepted",
                    "response_id": parsed.response_id,
                    "usage": asdict(parsed.usage),
                }
            )
            attempts.append(record)
            if self.request_retry_profile != REQUEST_RETRY_PROFILE_NONE:
                parsed = replace(parsed, request_attempts=tuple(attempts))
            next_history = tuple(messages + [assistant_message])
            with self._lock:
                self._histories[parsed.response_id] = next_history
                if capture_reference is not None:
                    self._activation_references[parsed.response_id] = capture_reference
            return parsed
        raise AssertionError("request-attempt loop did not return or raise")

    def _create_action_attempt(
        self,
        *,
        payload: dict[str, Any],
        request_seed: int,
        expected_response_id: str | None,
    ) -> tuple[ActionResponse, dict[str, Any], ActivationCaptureReference | None]:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": "Bearer local-vllm",
                "Content-Type": "application/json",
                "User-Agent": "amos-stay-switch-vllm/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=self.timeout_seconds,
            ) as http_response:
                raw_bytes = http_response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read()
            message = f"vLLM HTTP {exc.code}"
            evidence = {
                "http_status": exc.code,
                "body_bytes": len(detail),
                "body_sha256": hashlib.sha256(detail).hexdigest(),
            }
            if exc.code == 429 or 500 <= exc.code <= 599:
                raise VLLMResponseError(
                    message,
                    evidence=evidence,
                    failure_class=FAILURE_CLASS_TECHNICAL,
                ) from exc
            raise ExperimentError(message) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise VLLMResponseError(
                f"vLLM connection failed: {exc}",
                evidence={"transport_error": str(exc)[:1000]},
                failure_class=FAILURE_CLASS_TECHNICAL,
            ) from exc

        try:
            raw = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise VLLMResponseError(
                f"malformed vLLM transport response: {exc}",
                evidence={
                    "response_bytes": len(raw_bytes),
                    "body_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                },
                failure_class=FAILURE_CLASS_TECHNICAL,
            ) from exc

        evidence = self._response_evidence(raw)
        try:
            choices = raw["choices"]
            if type(choices) is not list or len(choices) != 1:
                raise TypeError("response must contain exactly one choice")
            choice = choices[0]
            if type(choice) is not dict:
                raise TypeError("response choice is not an object")
            if choice.get("finish_reason") != "stop":
                finish_reason = choice.get("finish_reason")
                raise VLLMResponseError(
                    f"completion did not stop cleanly: {finish_reason!r}",
                    evidence=evidence,
                    failure_class=FAILURE_CLASS_UNUSABLE_GENERATION,
                )
            try:
                message = choice["message"]
                response_id = raw["id"]
                usage = raw["usage"]
            except KeyError as exc:
                raise TypeError(f"response field is missing: {exc}") from exc
            if type(message) is not dict:
                raise TypeError("assistant message is invalid")
            content = message.get("content")
            if type(content) is not str or not content:
                raise VLLMResponseError(
                    "assistant content is empty or non-text",
                    evidence=evidence,
                    failure_class=FAILURE_CLASS_UNUSABLE_GENERATION,
                )
            reasoning_trace = self._reasoning_trace(message)
            if self.thinking_interface == "gpt-oss":
                content, embedded_reasoning = self._normalize_gpt_oss_content(
                    content, reasoning_trace
                )
                if reasoning_trace is None:
                    reasoning_trace = embedded_reasoning
            if type(response_id) is not str or not response_id:
                raise TypeError("response id is missing")
            if type(usage) is not dict:
                raise TypeError("usage is not an object")
            prompt_tokens = usage["prompt_tokens"]
            completion_tokens = usage["completion_tokens"]
            if expected_response_id is not None and response_id != expected_response_id:
                raise TypeError(
                    "response id does not match the activation capture request"
                )
            if expected_response_id is not None:
                token_ids = choice.get("token_ids")
                prompt_token_ids = raw.get("prompt_token_ids")
                if (
                    type(token_ids) is not list
                    or not token_ids
                    or any(type(token_id) is not int for token_id in token_ids)
                ):
                    raise TypeError("activation response token ids are missing or invalid")
                if (
                    type(prompt_token_ids) is not list
                    or not prompt_token_ids
                    or any(
                        type(token_id) is not int for token_id in prompt_token_ids
                    )
                ):
                    raise TypeError("activation prompt token ids are missing or invalid")
            if type(prompt_tokens) is not int or prompt_tokens < 0:
                raise TypeError("prompt token count is invalid")
            if type(completion_tokens) is not int or completion_tokens < 0:
                raise TypeError("completion token count is invalid")
            if expected_response_id is not None:
                if prompt_tokens != len(prompt_token_ids):
                    raise TypeError(
                        "prompt token count does not match returned token IDs"
                    )
                if completion_tokens != len(token_ids):
                    raise TypeError(
                        "completion token count does not match returned token IDs"
                    )
            prompt_details = usage.get("prompt_tokens_details") or {}
            if type(prompt_details) is not dict:
                raise TypeError("prompt token details are invalid")
            cached_tokens = prompt_details.get("cached_tokens", 0) or 0
            if type(cached_tokens) is not int or not 0 <= cached_tokens <= prompt_tokens:
                raise TypeError("cached token count is invalid")
        except VLLMResponseError:
            raise
        except (KeyError, TypeError) as exc:
            raise VLLMResponseError(
                f"invalid vLLM response: {exc}",
                evidence=evidence,
                failure_class=FAILURE_CLASS_TECHNICAL,
            ) from exc

        output: list[dict[str, Any]] = []
        if reasoning_trace:
            output.append(
                {
                    "type": "reasoning",
                    "summary": [
                        {"type": "summary_text", "text": reasoning_trace}
                    ],
                }
            )
        output.append(
            {
                "type": "message",
                "content": [{"type": "output_text", "text": content}],
            }
        )
        try:
            parsed = parse_action_response(
                {
                    "id": response_id,
                    "status": "completed",
                    "output": output,
                    "usage": {
                        "input_tokens": prompt_tokens,
                        "output_tokens": completion_tokens,
                        "input_tokens_details": {
                            "cached_tokens": cached_tokens,
                        },
                    },
                }
            )
        except ExperimentError as exc:
            raise VLLMResponseError(
                str(exc),
                evidence=evidence,
                failure_class=FAILURE_CLASS_UNUSABLE_GENERATION,
            ) from exc

        capture_reference: ActivationCaptureReference | None = None
        if self.activation_capture_dir is not None:
            capture_reference = activation_capture_reference(
                self.activation_capture_dir,
                response_id,
                capture_profile=self.activation_capture_profile,
            )
            try:
                capture_metadata = validate_activation_capture(
                    capture_reference,
                    expected_action=parsed.action,
                    expected_completion_token_ids=token_ids,
                    expected_structured_output_text=content,
                )
            except ValueError as exc:
                raise VLLMResponseError(
                    f"invalid vLLM activation capture: {exc}",
                    evidence=evidence,
                    failure_class=FAILURE_CLASS_TECHNICAL,
                ) from exc
            capture_payload: dict[str, Any] = {
                **capture_reference.as_dict(),
                "request_seed": request_seed,
                "target_token_id": capture_metadata["target_token_id"],
                "target_completion_token_index": capture_metadata[
                    "target_completion_token_index"
                ],
                "structured_output_start_completion_token_index": (
                    capture_metadata[
                        "structured_output_start_completion_token_index"
                    ]
                ),
                "structured_output_token_count": capture_metadata[
                    "structured_output_token_count"
                ],
                "target_structured_token_index": capture_metadata[
                    "target_structured_token_index"
                ],
                "prompt_token_ids_sha256": hashlib.sha256(
                    json.dumps(
                        prompt_token_ids,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest(),
                "completion_token_ids_sha256": hashlib.sha256(
                    json.dumps(
                        token_ids,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest(),
            }
            if capture_reference.prompt_end_tensor_path is not None:
                capture_payload.update(
                    {
                        "prompt_token_count": len(prompt_token_ids),
                        "prompt_end_prompt_token_index": len(prompt_token_ids) - 1,
                        "prompt_end_token_id": prompt_token_ids[-1],
                        "prompt_end_predicts_completion_token_index": (
                            capture_metadata[
                                "prompt_end_predicts_completion_token_index"
                            ]
                        ),
                    }
                )
            parsed = replace(
                parsed,
                activation_capture=capture_payload,
            )

        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": content,
        }
        if (
            self.thinking
            and self.preserve_reasoning_history
            and reasoning_trace is not None
        ):
            # The OpenAI-compatible vLLM endpoint uses ``reasoning`` as its
            # canonical assistant-history field. Qwen's upstream templates
            # read ``reasoning_content``, so its hash-guarded compatibility
            # template accepts the canonical field as well. The response
            # remains the visible JSON action; the trace is replayed only in
            # the model's reasoning channel, mirroring OpenAI Responses
            # reasoning-state continuity.
            assistant_message["reasoning"] = reasoning_trace
        return parsed, assistant_message, capture_reference


REASONING_HISTORY_TEMPLATE_PATCHES = {
    "qwen3.5-4b": {
        "sha256": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
        "replacements": (
            (
                "        {%- if message.reasoning_content is string %}\n"
                "            {%- set reasoning_content = message.reasoning_content %}\n"
                "        {%- else %}",
                "        {%- if message.reasoning is string %}\n"
                "            {%- set reasoning_content = message.reasoning %}\n"
                "        {%- elif message.reasoning_content is string %}\n"
                "            {%- set reasoning_content = message.reasoning_content %}\n"
                "        {%- else %}",
            ),
        ),
    },
    "qwen3.6-27b": {
        "sha256": "e84f32a23fdda27689f868aa4a1a5621f41133e51a48d7f3efcbea2839574259",
        "replacements": (
            (
                "        {%- if message.reasoning_content is string %}\n"
                "            {%- set reasoning_content = message.reasoning_content %}\n"
                "        {%- else %}",
                "        {%- if message.reasoning is string %}\n"
                "            {%- set reasoning_content = message.reasoning %}\n"
                "        {%- elif message.reasoning_content is string %}\n"
                "            {%- set reasoning_content = message.reasoning_content %}\n"
                "        {%- else %}",
            ),
        ),
    },
    "qwen3.6-35b-a3b": {
        "sha256": "e84f32a23fdda27689f868aa4a1a5621f41133e51a48d7f3efcbea2839574259",
        "replacements": (
            (
                "        {%- if message.reasoning_content is string %}\n"
                "            {%- set reasoning_content = message.reasoning_content %}\n"
                "        {%- else %}",
                "        {%- if message.reasoning is string %}\n"
                "            {%- set reasoning_content = message.reasoning %}\n"
                "        {%- elif message.reasoning_content is string %}\n"
                "            {%- set reasoning_content = message.reasoning_content %}\n"
                "        {%- else %}",
            ),
        ),
    },
    "qwen3.8-27b": {
        "sha256": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
        "replacements": (
            (
                "        {%- if message.reasoning_content is string %}\n"
                "            {%- set reasoning_content = message.reasoning_content %}\n"
                "        {%- endif %}",
                "        {%- if message.reasoning is string %}\n"
                "            {%- set reasoning_content = message.reasoning %}\n"
                "        {%- elif message.reasoning_content is string %}\n"
                "            {%- set reasoning_content = message.reasoning_content %}\n"
                "        {%- endif %}",
            ),
        ),
    },
    "gemma4-e4b": {
        "sha256": "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5",
        "replacements": (
            (
                "{%- set thinking_gate = (loop.index0 > ns_turn.last_user_idx) "
                "or (preserve_thinking and message.get('tool_calls')) -%}",
                "{%- set thinking_gate = (loop.index0 > ns_turn.last_user_idx) "
                "or preserve_thinking -%}",
            ),
        ),
    },
    "gemma4-31b": {
        "sha256": "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
        "replacements": (
            (
                "{%- set thinking_gate = (loop.index0 > ns_turn.last_user_idx) "
                "or (preserve_thinking and message.get('tool_calls')) -%}",
                "{%- set thinking_gate = (loop.index0 > ns_turn.last_user_idx) "
                "or preserve_thinking -%}",
            ),
        ),
    },
    "gpt-oss-120b": {
        "sha256": "a4c9919cbbd4acdd51ccffe22da049264b1b73e59055fa58811a99efbd7c8146",
        "replacements": (
            (
                "            {#- CoT is dropped during all previous turns, so "
                "we never render it for inference #}\n"
                "            {{- \"<|start|>assistant<|channel|>final<|message|>\" "
                "+ message.content + \"<|end|>\" }}",
                "            {#- Preserve prior analysis to approximate Responses "
                "API all-turn reasoning state. #}\n"
                "            {%- if message.reasoning %}\n"
                "                {{- \"<|start|>assistant<|channel|>analysis<|message|>\" "
                "+ message.reasoning + \"<|end|>\" }}\n"
                "            {%- endif %}\n"
                "            {{- \"<|start|>assistant<|channel|>final<|message|>\" "
                "+ message.content + \"<|end|>\" }}",
            ),
        ),
    },
    "nemotron-nano-9b-v2": {
        "sha256": "b7a3a520a4bc1beae6a25d615f9215580df8eea926f488256c2bef74039433c0",
        "replacements": (
            (
                "{%- elif message['role'] == 'assistant' -%}{%- if '</think>' in content -%}{%- set content = content.split('</think>')[1].strip() %}{%- endif -%}{{- '<SPECIAL_11>Assistant\n' + content.strip() }}",
                "{%- elif message['role'] == 'assistant' -%}{%- if message.reasoning is string and message.reasoning | trim and '</think>' not in content -%}{%- set content = '<think>\\n' + message.reasoning + '\\n</think>\\n' + content -%}{%- endif -%}{{- '<SPECIAL_11>Assistant\\n' + content.strip() }}",
            ),
        ),
    },
    "nemotron-super-49b-v1-5-fp8": {
        "sha256": "1b13a386b158bb4033ad9960032530554c47a92d1735c7dfce715efcabf30e5c",
        "replacements": (
            (
                "{%- elif message.role == assistant_token -%}{%- if '</think>' in message.content -%}{%- set content = message.content.split('</think>')[-1].lstrip() -%}{%- else -%}{%- set content = message.content -%}{%- endif -%}{{- start_header ~ assistant_token ~ end_header -}}{{ content -}}",
                "{%- elif message.role == assistant_token -%}{%- if message.reasoning is string and message.reasoning | trim -%}{%- set content = '<think>\\n' ~ message.reasoning ~ '\\n</think>\\n' ~ message.content -%}{%- else -%}{%- set content = message.content -%}{%- endif -%}{{- start_header ~ assistant_token ~ end_header -}}{{ content -}}",
            ),
        ),
    },
    "nemotron-cascade-2-30b-a3b": {
        "sha256": "174391c306dcfb075b593e0d17e7410c48b92360543f70664a116c505984f129",
        "replacements": (
            (
                "{%- set truncate_history_thinking = truncate_history_thinking if truncate_history_thinking is defined else True %}",
                "{%- set truncate_history_thinking = truncate_history_thinking if truncate_history_thinking is defined else not (preserve_thinking is defined and preserve_thinking) %}",
            ),
            (
                "  {%- if message.reasoning_content is defined and message.reasoning_content is string and message.reasoning_content | trim | length > 0 %}",
                "  {%- if message.reasoning is defined and message.reasoning is string and message.reasoning | trim | length > 0 %}\n"
                "  {%- set content = '<think>\\n' ~ message.reasoning ~ '\\n</think>\\n' ~ (message.content | default('', true)) %}\n"
                "  {%- elif message.reasoning_content is defined and message.reasoning_content is string and message.reasoning_content | trim | length > 0 %}",
            ),
        ),
    },
}

REASONING_HISTORY_TEMPLATE_PATCHES["qwen3.5-27b"] = (
    REASONING_HISTORY_TEMPLATE_PATCHES["qwen3.5-4b"]
)
REASONING_HISTORY_TEMPLATE_PATCHES["gpt-oss-20b"] = (
    REASONING_HISTORY_TEMPLATE_PATCHES["gpt-oss-120b"]
)
REASONING_HISTORY_TEMPLATE_PATCHES["qwen3-8b"] = {
    "sha256": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
    "replacements": REASONING_HISTORY_TEMPLATE_PATCHES["qwen3.5-4b"]["replacements"],
}

def prepare_reasoning_history_chat_template(
    source: Path,
    destination: Path,
    *,
    model_key: str,
    source_kind: str = "raw",
) -> str:
    """Write a hash-guarded chat template that retains prior reasoning."""
    try:
        patch = REASONING_HISTORY_TEMPLATE_PATCHES[model_key]
    except KeyError as exc:
        raise ValueError(f"no reasoning-history patch for {model_key!r}") from exc
    source_bytes = source.read_bytes()
    if source_kind == "tokenizer_config":
        try:
            template = json.loads(source_bytes)["chat_template"]
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{source}: tokenizer config has no chat template") from exc
        if not isinstance(template, str) or not template:
            raise ValueError(f"{source}: tokenizer config has no chat template")
        source_bytes = template.encode("utf-8")
    elif source_kind != "raw":
        raise ValueError(f"unsupported template source kind: {source_kind!r}")
    source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    if source_sha256 != patch["sha256"]:
        raise ValueError(
            f"{source}: sha256 is {source_sha256}, expected {patch['sha256']}"
        )
    rendered = source_bytes.decode("utf-8")
    for old, new in patch["replacements"]:
        if rendered.count(old) != 1:
            raise ValueError(
                f"{source}: expected exactly one template patch target for {model_key}"
            )
        rendered = rendered.replace(old, new)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rendered_bytes = rendered.encode("utf-8")
    destination.write_bytes(rendered_bytes)
    return hashlib.sha256(rendered_bytes).hexdigest()
