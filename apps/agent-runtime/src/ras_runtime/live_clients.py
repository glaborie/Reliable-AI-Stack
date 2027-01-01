from __future__ import annotations

import hashlib
import json
import logging
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
from ras_contracts import (
    Message,
    ModelRequest,
    ModelResponse,
    Proposal,
    ProposalBatch,
    ToolSchema,
    Usage,
)

logger = logging.getLogger(__name__)


class ModelClientError(RuntimeError):
    pass


class ReplayMissError(ModelClientError):
    pass


def _repo_root() -> Path:
    for parent in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:
        if (parent / "config" / "pricing.json").exists():
            return parent
    for parent in Path(__file__).resolve().parents:
        if (parent / "config" / "pricing.json").exists():
            return parent
    return Path.cwd().resolve()


def load_pricing(path: str | Path | None = None) -> dict[str, Any]:
    pricing_path = Path(path) if path is not None else _repo_root() / "config" / "pricing.json"
    try:
        data = json.loads(pricing_path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def compute_cost_usd(
    model: str,
    tokens_in: int,
    tokens_out: int,
    cache_read_tokens: int,
    pricing: dict[str, Any],
) -> Decimal:
    entry = pricing.get(model)
    if not isinstance(entry, dict):
        logger.warning("unknown model %s in pricing config; cost set to 0", model)
        return Decimal("0")
    input_price = Decimal(str(entry.get("input_per_million_usd", entry.get("input", 0))))
    output_price = Decimal(str(entry.get("output_per_million_usd", entry.get("output", 0))))
    cache_price = Decimal(
        str(
            entry.get(
                "cache_read_per_million_usd",
                entry.get("cache_read", input_price),
            )
        )
    )
    non_cached = max(tokens_in - cache_read_tokens, 0)
    raw = (
        Decimal(non_cached) * input_price
        + Decimal(cache_read_tokens) * cache_price
        + Decimal(tokens_out) * output_price
    ) / Decimal(1_000_000)
    return raw.quantize(Decimal("0.000001"))


def request_hash(req: ModelRequest) -> str:
    payload = {
        "model": req.model,
        "tools": [tool.model_dump(mode="json") for tool in req.tools],
        "messages": [
            message.model_dump(mode="json")
            for message in req.prefix_messages + req.dynamic_messages
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _canonicalize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _canonicalize(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_canonicalize(item) for item in value]
    return value


def _tool_call_args_are_valid(schema: ToolSchema, args: Any) -> bool:
    if not isinstance(args, dict):
        return False
    parameters = schema.parameters if isinstance(schema.parameters, dict) else {}
    required = parameters.get("required")
    if isinstance(required, list):
        for key in required:
            if key not in args:
                return False
    properties = parameters.get("properties")
    expected_types: dict[str, type] = {
        "string": str,
        "integer": int,
        "number": (int, float),  # type: ignore[dict-item]
        "boolean": bool,
        "array": list,
        "object": dict,
    }
    if isinstance(properties, dict):
        for key, value in args.items():
            prop = properties.get(key)
            if prop is None:
                if parameters.get("additionalProperties") is False:
                    return False
                continue
            if isinstance(prop, dict):
                expected = expected_types.get(str(prop.get("type")))
                if expected is not None and not isinstance(value, expected):
                    return False
                if expected is int and isinstance(value, bool):
                    return False
    return True


def _messages_for_provider(messages: list[Message]) -> list[dict[str, str]]:
    rendered: list[dict[str, str]] = []
    for message in messages:
        if message.role == "tool":
            rendered.append({"role": "user", "content": f"[tool result] {message.content}"})
        else:
            rendered.append({"role": message.role, "content": message.content})
    return rendered


class LiveModelClient:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        *,
        client: httpx.AsyncClient | None = None,
        pricing_path: str | Path | None = None,
        pricing: dict[str, Any] | None = None,
        record_path: str | Path | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._client = client
        self._pricing = pricing if pricing is not None else load_pricing(pricing_path)
        self._record_path = Path(record_path) if record_path is not None else None
        self.last_request_payload: dict[str, Any] | None = None

    async def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        url = f"{self._base_url}/chat/completions"
        try:
            if self._client is not None:
                response = await self._client.post(url, json=payload, headers=headers)
            else:
                async with httpx.AsyncClient(timeout=60.0) as client:
                    response = await client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            raise ModelClientError(f"live model request failed: {exc}") from exc
        if response.status_code >= 400:
            raise ModelClientError(
                f"live model endpoint returned HTTP {response.status_code}: {response.text[:300]}"
            )
        data = response.json()
        if not isinstance(data, dict):
            raise ModelClientError("live model response is not a JSON object")
        return data

    async def complete(self, req: ModelRequest) -> ModelResponse:
        payload: dict[str, Any] = {
            "model": req.model,
            "temperature": 0,
            "messages": _messages_for_provider(req.prefix_messages + req.dynamic_messages),
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in req.tools
            ],
        }
        self.last_request_payload = payload
        data = await self._post(payload)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ModelClientError("live model response has no choices")
        first_raw = choices[0]
        first: dict[str, Any] = first_raw if isinstance(first_raw, dict) else {}
        message_raw = first.get("message")
        message: dict[str, Any] = message_raw if isinstance(message_raw, dict) else {}
        text_value = message.get("content")
        text = text_value if isinstance(text_value, str) else None
        raw_tool_calls = message.get("tool_calls")
        tool_calls = raw_tool_calls if isinstance(raw_tool_calls, list) else []
        if len(tool_calls) > 4:
            logger.warning("live model returned %d tool calls; truncating to 4", len(tool_calls))
            tool_calls = tool_calls[:4]
        tools_by_name = {tool.name: tool for tool in req.tools}
        proposals: list[Proposal] = []
        for index, call in enumerate(tool_calls, start=1):
            if not isinstance(call, dict):
                continue
            call_id = call.get("id")
            proposal_id = str(call_id) if isinstance(call_id, str) and call_id else f"p{index}"
            function_raw = call.get("function")
            function: dict[str, Any] = function_raw if isinstance(function_raw, dict) else {}
            tool_name = str(function.get("name", ""))
            raw_arguments = function.get("arguments")
            parsed_args: Any
            if isinstance(raw_arguments, dict):
                parsed_args = raw_arguments
            elif isinstance(raw_arguments, str):
                try:
                    parsed_args = json.loads(raw_arguments)
                except json.JSONDecodeError:
                    parsed_args = {"__malformed_arguments__": raw_arguments}
            else:
                parsed_args = {}
            schema = tools_by_name.get(tool_name)
            if schema is not None and not _tool_call_args_are_valid(schema, parsed_args):
                parsed_args = {
                    "__invalid_arguments__": parsed_args
                    if isinstance(parsed_args, dict)
                    else str(parsed_args)
                }
            if not isinstance(parsed_args, dict):
                parsed_args = {"__invalid_arguments__": parsed_args}
            proposals.append(
                Proposal(
                    id=proposal_id,
                    tool=tool_name,
                    args=_canonicalize(parsed_args),
                )
            )
        usage_raw = data.get("usage")
        usage_data: dict[str, Any] = usage_raw if isinstance(usage_raw, dict) else {}
        tokens_in = int(usage_data.get("prompt_tokens", usage_data.get("input_tokens", 0)) or 0)
        tokens_out = int(
            usage_data.get("completion_tokens", usage_data.get("output_tokens", 0)) or 0
        )
        details = usage_data.get("prompt_tokens_details")
        cache_read = int(
            usage_data.get("cache_read_tokens", usage_data.get("cache_read_input_tokens", 0))
            or (details.get("cached_tokens", 0) if isinstance(details, dict) else 0)
            or 0
        )
        cost = compute_cost_usd(
            req.model,
            tokens_in,
            tokens_out,
            cache_read,
            self._pricing,
        )
        response = ModelResponse(
            batch=ProposalBatch(proposals=proposals, text=text),
            usage=Usage(
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cache_read_tokens=cache_read,
                cost_usd=cost,
            ),
            raw=data,
        )
        if self._record_path is not None:
            self._record_path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "key": request_hash(req),
                "response": response.model_dump(mode="json"),
            }
            with self._record_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()
        return response


class ReplayModelClient:
    def __init__(self, recording_path: str | Path) -> None:
        self._recording_path = Path(recording_path)
        self._records: dict[str, dict[str, Any]] = {}
        if self._recording_path.exists():
            for line in self._recording_path.read_text().splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if isinstance(record, dict) and isinstance(record.get("key"), str):
                    self._records[record["key"]] = record.get("response", {})
        self.misses = 0

    async def complete(self, req: ModelRequest) -> ModelResponse:
        key = request_hash(req)
        response = self._records.get(key)
        if not isinstance(response, dict):
            self.misses += 1
            raise ReplayMissError(f"no recorded live response for request key {key}")
        return ModelResponse.model_validate(response)


def build_live_model_client(settings: Any) -> LiveModelClient:
    if not settings.base_url:
        raise ModelClientError("RAS_BASE_URL is required in live mode")
    if not settings.model_router or not settings.model_agent:
        raise ModelClientError("RAS_MODEL_ROUTER and RAS_MODEL_AGENT are required in live mode")
    record_path = (
        Path(settings.trace_dir) / "recordings.jsonl" if settings.record_fixtures else None
    )
    return LiveModelClient(
        settings.base_url,
        settings.api_key,
        record_path=record_path,
    )


def build_model_client(
    settings: Any, scripted_scenario: Path | None = None, start_turn: int = 0
) -> Any:
    # Lazy import avoids a circular import with model_client.
    from .model_client import ScriptedModelClient

    if settings.mode == "scripted":
        if scripted_scenario is None:
            raise ValueError("scripted mode requires a scenario path")
        return ScriptedModelClient(scripted_scenario, start_turn=start_turn)
    if settings.mode == "live":
        return build_live_model_client(settings)
    if settings.mode == "replay":
        return ReplayModelClient(Path(settings.trace_dir) / "recordings.jsonl")
    raise ValueError(f"unsupported RAS_MODE: {settings.mode}")
