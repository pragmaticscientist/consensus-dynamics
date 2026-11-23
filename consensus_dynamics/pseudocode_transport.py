"""Single-request text transports using the project's urllib HTTP conventions.

No game/action parser, conversation cache, inference package, or activation
module is imported. Raw HTTP bodies are preserved even for rejected outputs.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import http.client
import json
import time
import urllib.parse
import urllib.error
import urllib.request
from typing import Any

from .pseudocode import (
    API_MODELS, MAX_OUTPUT_TOKENS, MODELS, request_payload,
)


@dataclasses.dataclass(frozen=True)
class ProtocolResponse:
    status: str
    text: str
    response_id: str | None
    provider_status: str | None
    returned_model: str | None
    usage: dict[str, int] | None
    reasoning_summaries: tuple[str, ...]
    validation_errors: tuple[str, ...]
    raw_response: Any
    response_body_base64: str
    response_body_sha256: str
    http_status: int | None
    transport_error: str | None
    credential_redacted: bool

    def as_dict(self) -> dict[str, Any]:
        # Round-trip normalizes tuples to JSON arrays for exact revalidation.
        return json.loads(json.dumps(dataclasses.asdict(self), allow_nan=False))


def check_vllm_server_health(
    base_url: str, *, attempts: int = 3, timeout_seconds: float = 2.0,
    retry_delay_seconds: float = 0.5,
) -> tuple[bool, str | None]:
    """Confirm whether a failed local request left its vLLM server available."""

    if attempts < 1 or timeout_seconds <= 0 or retry_delay_seconds < 0:
        raise ValueError("health-check settings must be positive")
    parsed = urllib.parse.urlsplit(validate_endpoint(base_url))
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    health_url = urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, f"{path}/health", "", "")
    )
    last_error = "health endpoint returned a non-success status"
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(health_url, timeout=timeout_seconds) as response:
                status = response.getcode()
                if 200 <= status < 300:
                    return True, None
                last_error = f"health endpoint returned HTTP {status}"
        except (OSError, urllib.error.URLError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt + 1 < attempts:
            time.sleep(retry_delay_seconds)
    return False, last_error


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _usage(raw: Any, backend: str) -> dict[str, int]:
    if type(raw) is not dict:
        raise ValueError("missing or invalid usage")
    input_key = "input_tokens" if backend == "responses" else "prompt_tokens"
    output_key = "output_tokens" if backend == "responses" else "completion_tokens"
    details = raw.get(f"{input_key}_details", {})
    output_details = raw.get(f"{output_key}_details", {})
    if backend == "vllm":
        # Match the existing vLLM client: these optional fields can be null.
        details = {} if details is None else details
        output_details = {} if output_details is None else output_details
    if type(details) is not dict or type(output_details) is not dict:
        raise ValueError("invalid usage details")
    cached = details.get("cached_tokens", 0)
    if backend == "vllm" and cached is None:
        cached = 0
    values = {
        "input_tokens": raw.get(input_key), "output_tokens": raw.get(output_key),
        "cached_input_tokens": cached,
        "cache_write_tokens": details.get("cache_write_tokens", 0),
        "reasoning_tokens": output_details.get("reasoning_tokens", 0),
    }
    if any(type(value) is not int or value < 0 for value in values.values()):
        raise ValueError("invalid token counts")
    if (values["cached_input_tokens"] > values["input_tokens"]
        or values["cache_write_tokens"] > values["input_tokens"]
        or values["reasoning_tokens"] > values["output_tokens"]):
        raise ValueError("inconsistent token counts")
    return values


def parse_response(
    body: bytes, *, backend: str, expected_model: str,
    http_status: int | None = 200, transport_error: str | None = None,
    credential_redacted: bool = False, max_output_tokens: int = MAX_OUTPUT_TOKENS,
) -> ProtocolResponse:
    if backend not in {"responses", "vllm"}:
        raise ValueError("unknown transport")
    if type(max_output_tokens) is not int or max_output_tokens < 1:
        raise ValueError("maximum output tokens must be a positive integer")
    errors: list[str] = []
    if credential_redacted:
        errors.append("provider echoed a credential; retained body was redacted")
    raw: Any = None
    try:
        raw = json.loads(body.decode("utf-8"), parse_constant=_reject_nonfinite)
    except (ValueError, UnicodeError):
        errors.append("response body is not valid UTF-8 JSON")
    response_id = None
    returned_model = None
    provider_status = None
    usage = None
    text_parts: list[str] = []
    reasoning: list[str] = []
    refused = False
    truncated = False
    status = "invalid_response"
    if type(raw) is dict:
        response_id = raw.get("id")
        if type(response_id) is not str or not response_id:
            response_id = None
            errors.append("missing response identifier")
        returned_model = raw.get("model")
        if type(returned_model) is not str or not returned_model:
            returned_model = None
            errors.append("missing returned model")
        elif returned_model != expected_model:
            # Do not silently accept a different checkpoint or served model.
            errors.append("returned model differs from requested model")
        try:
            usage = _usage(raw.get("usage"), backend)
            if usage["output_tokens"] > max_output_tokens:
                errors.append("reported output exceeds the completion cap")
        except ValueError as exc:
            errors.append(str(exc))
        if backend == "responses":
            provider_status = raw.get("status")
            if type(provider_status) is not str:
                provider_status = None
            details = raw.get("incomplete_details")
            truncated = provider_status == "incomplete" and type(details) is dict and details.get("reason") == "max_output_tokens"
            output = raw.get("output")
            if type(output) is not list:
                errors.append("missing output list")
                output = []
            for item in output:
                if type(item) is not dict:
                    errors.append("invalid output item")
                    continue
                if item.get("type") == "reasoning":
                    summaries = item.get("summary", [])
                    if type(summaries) is list:
                        reasoning.extend(part["text"] for part in summaries
                            if type(part) is dict and part.get("type") == "summary_text"
                            and type(part.get("text")) is str)
                elif item.get("type") == "message":
                    if item.get("status", "completed") != "completed":
                        errors.append("assistant message is incomplete")
                    if item.get("role") != "assistant" or type(item.get("content")) is not list:
                        errors.append("invalid assistant message")
                        continue
                    for part in item["content"]:
                        if type(part) is not dict:
                            errors.append("invalid assistant content")
                        elif part.get("type") == "refusal":
                            refused = True
                        elif part.get("type") == "output_text" and type(part.get("text")) is str:
                            text_parts.append(part["text"])
                        else:
                            errors.append("unexpected assistant content")
                else:
                    errors.append("unexpected non-text output item")
        else:
            choices = raw.get("choices")
            if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
                errors.append("expected exactly one completion choice")
            else:
                choice = choices[0]
                provider_status = choice.get("finish_reason")
                if type(provider_status) is not str:
                    provider_status = None
                truncated = provider_status == "length"
                refused = provider_status == "content_filter"
                message = choice.get("message")
                if type(message) is not dict or message.get("role") != "assistant":
                    errors.append("invalid assistant message")
                else:
                    if message.get("tool_calls"):
                        errors.append("unexpected tool call")
                    refused |= bool(message.get("refusal"))
                    content = message.get("content")
                    if type(content) is str:
                        text_parts.append(content)
                    elif content is not None:
                        errors.append("invalid assistant text")
                    for field in ("reasoning", "reasoning_content"):
                        value = message.get(field)
                        if type(value) is str and value and value not in reasoning:
                            reasoning.append(value)
    else:
        errors.append("response is not an object")
    text = "".join(text_parts)
    if transport_error is not None or http_status is None or not 200 <= http_status < 300:
        status = "transport_failure"
    elif refused:
        status = "refused"
    elif truncated:
        status = "truncated"
    elif provider_status not in ({"completed"} if backend == "responses" else {"stop"}):
        errors.append("provider did not report completed generation")
    elif not text.strip():
        status = "empty_output"
    elif not errors:
        status = "completed"
    return ProtocolResponse(
        status=status, text=text, response_id=response_id, provider_status=provider_status,
        returned_model=returned_model, usage=usage, reasoning_summaries=tuple(reasoning),
        validation_errors=tuple(errors), raw_response=raw,
        response_body_base64=base64.b64encode(body).decode("ascii"),
        response_body_sha256=hashlib.sha256(body).hexdigest(),
        http_status=http_status, transport_error=transport_error,
        credential_redacted=credential_redacted,
    )


def validate_endpoint(value: str) -> str:
    parsed = urllib.parse.urlsplit(value)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
        or parsed.username is not None or parsed.password is not None
        or parsed.query or parsed.fragment):
        raise ValueError("endpoint must be an HTTP(S) URL without credentials, query, or fragment")
    return value.rstrip("/")


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # A redirect is a failed attempt, not an implicit additional request.
        return None


class ProtocolHTTPClient:
    max_retries = 0

    def __init__(self, *, model_key: str, endpoint: str, api_key: str,
                 seed: int | None = None, timeout_seconds: float = 600.0,
                 serving_profile: str | None = None, prompt_version: str = "v2",
                 elicitation_condition: str | None = None,
                 elicitation_recovery: bool = False,
                 elicitation_api_recovery: bool = False):
        if timeout_seconds <= 0:
            raise ValueError("timeout must be positive")
        self.model_key = model_key
        self.endpoint = validate_endpoint(endpoint)
        self._api_key = api_key
        self.seed = seed
        self.serving_profile = serving_profile
        self.prompt_version = prompt_version
        self.elicitation_condition = elicitation_condition
        self.elicitation_recovery = elicitation_recovery
        self.elicitation_api_recovery = elicitation_api_recovery
        self.timeout_seconds = timeout_seconds
        self.elapsed_seconds = 0.0

    def generate_protocol(self, instructions: str, prompt: str) -> ProtocolResponse:
        payload = request_payload(
            self.model_key, instructions, prompt, seed=self.seed,
            serving_profile=self.serving_profile, prompt_version=self.prompt_version,
            elicitation_condition=self.elicitation_condition,
            elicitation_recovery=self.elicitation_recovery,
            elicitation_api_recovery=self.elicitation_api_recovery,
        )
        return self.generate_payload(payload)

    def generate_payload(self, payload: dict[str, Any]) -> ProtocolResponse:
        """Send an already frozen request payload through this model transport."""
        if type(payload) is not dict or payload.get("model") != MODELS[self.model_key]:
            raise ValueError("request payload does not match this client's model")
        backend = "responses" if self.model_key in API_MODELS else "vllm"
        cap_field = "max_output_tokens" if backend == "responses" else "max_completion_tokens"
        output_cap = payload.get(cap_field)
        if type(output_cap) is not int or output_cap < 1:
            raise ValueError(f"request payload must include positive {cap_field}")
        request = urllib.request.Request(
            self.endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {self._api_key}",
                     "Content-Type": "application/json", "User-Agent": "amos-pseudocode/1.0"},
            method="POST",
        )
        body = b""
        status = None
        error = None
        started = time.monotonic()
        try:
            with urllib.request.build_opener(_NoRedirects()).open(request, timeout=self.timeout_seconds) as response:
                status = response.status
                body = response.read()
        except urllib.error.HTTPError as exc:
            status = exc.code
            try:
                body = exc.read()
            except OSError:
                pass
            error = f"HTTP {status}"
        except http.client.IncompleteRead as exc:
            body = exc.partial
            error = type(exc).__name__
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            # Exception messages may contain URLs or proxy credentials. Store
            # the error class only; the raw server body is separately retained.
            error = type(exc).__name__
        finally:
            self.elapsed_seconds = time.monotonic() - started
        credential_redacted = False
        if backend == "responses" and self._api_key and self._api_key.encode() in body:
            # Credential exclusion takes precedence if a provider error echoes
            # the bearer token. Normal responses retain their exact raw bytes.
            body = body.replace(self._api_key.encode(), b"[REDACTED CREDENTIAL]")
            credential_redacted = True
        return parse_response(body, backend=backend, expected_model=MODELS[self.model_key],
                              http_status=status, transport_error=error,
                              credential_redacted=credential_redacted,
                              max_output_tokens=output_cap)


class ResponsesProtocolClient(ProtocolHTTPClient):
    def __init__(self, *, model_key: str, api_key: str, timeout_seconds: float = 600.0,
                 elicitation_condition: str | None = None,
                 elicitation_api_recovery: bool = False):
        if model_key not in API_MODELS:
            raise ValueError("Responses client requires a registered API model")
        super().__init__(model_key=model_key, endpoint="https://api.openai.com/v1/responses",
                         api_key=api_key, timeout_seconds=timeout_seconds,
                         elicitation_condition=elicitation_condition,
                         elicitation_api_recovery=elicitation_api_recovery)


class VLLMProtocolClient(ProtocolHTTPClient):
    def __init__(self, *, model_key: str, base_url: str, seed: int,
                 timeout_seconds: float = 600.0, serving_profile: str | None = None,
                 prompt_version: str = "v2",
                 elicitation_condition: str | None = None,
                 elicitation_recovery: bool = False):
        if model_key not in MODELS or model_key in API_MODELS:
            raise ValueError("vLLM client requires a registered open-weight model")
        super().__init__(model_key=model_key, endpoint=validate_endpoint(base_url) + "/chat/completions",
                         api_key="local-vllm", seed=seed,
                         timeout_seconds=timeout_seconds, serving_profile=serving_profile,
                         prompt_version=prompt_version,
                         elicitation_condition=elicitation_condition,
                         elicitation_recovery=elicitation_recovery)
