"""Probe-only integer transport; the shared frozen action client is unchanged."""
from __future__ import annotations

from dataclasses import dataclass
import json
import urllib.error
import urllib.request

from . import gemma_supported_minority_probe as design
from .core import ExperimentError, Usage
from .vllm import VLLMResponseError, VLLMStaySwitchClient


@dataclass(frozen=True)
class ConfidenceResponse:
    values: dict[str, int]
    response_id: str
    usage: Usage
    reasoning_summaries: tuple[str, ...]


def verify_confidence_grammar() -> None:
    """CPU-only check of the installed XGrammar schema before server startup."""
    from xgrammar import Grammar
    from xgrammar.testing import _is_grammar_accept_string

    grammar = Grammar.from_json_schema(json.dumps(design.schema('confidence')['schema']), any_whitespace=False)
    for value in range(11):
        if not _is_grammar_accept_string(grammar, json.dumps({design.CONFIDENCE_FIELD: value})):
            raise ValueError(f'confidence grammar rejects {value}')
    for value in (-1, 11, 5.5, True, '5', None):
        if _is_grammar_accept_string(grammar, json.dumps({design.CONFIDENCE_FIELD: value})):
            raise ValueError(f'confidence grammar accepts invalid value {value!r}')


class GemmaDepartureProbeClient(VLLMStaySwitchClient):
    def create_confidence(self, *, instructions, prompt, previous_response_id):
        messages = self._messages_for_turn(instructions=instructions, prompt=prompt,
                                           previous_response_id=previous_response_id)
        response_schema = design.schema('confidence')
        payload = {
            'model': self.model, 'messages': messages,
            'max_completion_tokens': self.max_output_tokens,
            'temperature': self.temperature, 'top_p': self.top_p, 'top_k': self.top_k,
            'seed': self._request_seed(messages), 'include_reasoning': self.thinking,
            'response_format': {'type': 'json_schema', 'json_schema': {
                k: response_schema[k] for k in ('name', 'strict', 'schema')}},
        }
        self._add_optional_sampling_parameters(payload)
        if self.thinking_interface in {'legacy', 'qwen'}:
            payload['chat_template_kwargs'] = {
                'enable_thinking': self.thinking, 'preserve_thinking': self.preserve_reasoning_history}
            if self.force_nonempty_content:
                payload['chat_template_kwargs']['force_nonempty_content'] = True
        if self.reasoning_effort is not None:
            payload['reasoning_effort'] = self.reasoning_effort
        if self.thinking and self.thinking_token_budget is not None:
            payload['thinking_token_budget'] = self.thinking_token_budget
        request = urllib.request.Request(
            f'{self.base_url}/chat/completions', data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
            headers={'Authorization': 'Bearer local-vllm', 'Content-Type': 'application/json',
                     'User-Agent': 'amos-stay-switch-vllm/1.0'}, method='POST')
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw = json.loads(response.read().decode('utf-8'))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode('utf-8', errors='replace')
            raise ExperimentError(f'vLLM HTTP {exc.code}: {detail}') from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ExperimentError(f'vLLM connection failed: {exc}') from exc

        evidence = self._response_evidence(raw)
        try:
            choices = raw['choices']
            if type(choices) is not list or len(choices) != 1:
                raise ValueError('response must contain exactly one choice')
            choice = choices[0]
            if type(choice) is not dict or choice.get('finish_reason') != 'stop':
                raise ValueError('completion did not stop cleanly')
            message = choice['message']
            if type(message) is not dict or type(message.get('content')) is not str:
                raise ValueError('assistant content must be text')
            values = json.loads(message['content'])
            design.validate_values('confidence', values)
            reasoning = self._reasoning_trace(message)
            response_id = raw['id']
            if type(response_id) is not str or not response_id:
                raise ValueError('missing response identifier')
            usage = raw['usage']
            prompt_tokens, output_tokens = usage['prompt_tokens'], usage['completion_tokens']
            details = usage.get('prompt_tokens_details') or {}
            if type(details) is not dict:
                raise ValueError('invalid prompt token details')
            cached_tokens = details.get('cached_tokens', 0)
            if (any(type(v) is not int or v < 0 for v in (prompt_tokens, output_tokens, cached_tokens))
                    or cached_tokens > prompt_tokens or output_tokens > self.max_output_tokens):
                raise ValueError('invalid response usage')
        except (KeyError, TypeError, ValueError) as exc:
            raise VLLMResponseError(f'invalid confidence response: {exc}', evidence=evidence) from exc
        assistant = {'role': 'assistant', 'content': message['content']}
        if self.thinking and self.preserve_reasoning_history and reasoning:
            assistant['reasoning'] = reasoning
        with self._lock:
            self._histories[response_id] = tuple(messages + [assistant])
        return ConfidenceResponse(values, response_id, Usage(prompt_tokens, cached_tokens, 0, output_tokens),
                                  (reasoning,) if reasoning else ())
