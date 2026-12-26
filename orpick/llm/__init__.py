"""OpenAI-compatible LLM client for ORPick agents.

Configuration priority: constructor arguments > environment variables > optional dotenv file
(`ORPICK_LLM_ENV_FILE`). Supports any OpenAI-compatible chat completions endpoint, including
local vLLM servers (`provider="vllm"`), OpenAI (`provider="openai"`), or compatible gateways.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import dotenv_values

from .cache import LLMCache
from .errors import model_error_metadata

try:
    from openai import DefaultHttpxClient, OpenAI
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "orpick.llm requires the `openai` client library (pip install openai)."
    ) from exc

OPENAI_API_BASE_URL = "https://api.openai.com/v1"
DEFAULT_VLLM_BASE_URL = "http://127.0.0.1:8000/v1"

_DEFAULTS = {
    "openai": {
        "base_url": OPENAI_API_BASE_URL,
        "model": "gpt-4o-mini",
        "key_env": "OPENAI_API_KEY",
    },
    "vllm": {
        "base_url": DEFAULT_VLLM_BASE_URL,
        "model": "Qwen/Qwen3.5-9B",
        "key_env": "ORPICK_LLM_API_KEY",
        "default_key": "EMPTY",
    },
    "anthropic": {
        "base_url": "https://api.anthropic.com/v1/",
        "model": "claude-3-5-haiku-20241022",
        "key_env": "ANTHROPIC_API_KEY",
    },
}


class LLMConfigError(RuntimeError):
    pass


def _load_config(env_file: Optional[str] = None) -> Dict[str, str]:
    selected = env_file or os.environ.get("ORPICK_LLM_ENV_FILE")
    if selected:
        path = Path(selected).expanduser()
        if not path.is_file():
            raise LLMConfigError(f"LLM configuration file does not exist: {path}")
        private = dotenv_values(path, interpolate=False)
        return {**{k: v for k, v in private.items() if v is not None}, **os.environ}
    return dict(os.environ)


def _resolve_provider(config: Dict[str, str]) -> str:
    p = (config.get("ORPICK_LLM_PROVIDER") or "openai").lower().strip()
    if p not in _DEFAULTS:
        raise LLMConfigError(f"ORPICK_LLM_PROVIDER='{p}' not in {list(_DEFAULTS)}")
    return p


@dataclass
class LLMResponse:
    text: str
    model: str
    cached: bool
    usage: Dict[str, Any]
    raw_response: Dict[str, Any] = field(default_factory=dict)
    transport: Dict[str, Any] = field(default_factory=dict)


class LLMClient:
    """Thin, cached wrapper over an OpenAI-compatible chat completions endpoint."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        cache: Optional[LLMCache] = None,
        temperature: float = 0.0,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        env_file: Optional[str] = None,
        trust_env: Optional[bool] = None,
    ):
        config = _load_config(env_file)
        self.provider = provider.lower().strip() if provider else _resolve_provider(config)
        if self.provider not in _DEFAULTS:
            raise LLMConfigError(f"Unknown LLM provider: {self.provider}")
        d = _DEFAULTS[self.provider]
        key = (
            api_key
            or config.get("ORPICK_LLM_API_KEY")
            or config.get(d["key_env"])
            or d.get("default_key")
        )
        if not key:
            raise LLMConfigError(
                f"provider '{self.provider}' needs env {d['key_env']} or ORPICK_LLM_API_KEY."
            )
        self.model = model or config.get("ORPICK_LLM_MODEL") or d["model"]
        self.base_url = base_url or config.get("ORPICK_LLM_BASE_URL") or d["base_url"]
        self.temperature = temperature
        self.cache = cache or LLMCache()
        self.admission_dir = config.get("ORPICK_MODEL_ADMISSION_GATE")
        self.rate_group = config.get("ORPICK_MODEL_RATE_GROUP") if self.admission_dir else None
        self.coordinator_instance = (
            config.get("ORPICK_MODEL_COORDINATOR_INSTANCE") if self.admission_dir else None
        )
        self.coordinator_url = config.get("ORPICK_ADMISSION_COORDINATOR_URL")
        self.coordinator_token_file = config.get("ORPICK_ADMISSION_COORDINATOR_TOKEN_FILE")
        self.owner_id = config.get("ORPICK_ADMISSION_OWNER_ID")
        self.max_inflight = int(config.get("ORPICK_MODEL_MAX_INFLIGHT", "4"))
        self.min_interval_s = float(config.get("ORPICK_MODEL_MIN_INTERVAL_S", "0.0"))
        self.retry_limit = int(config.get("ORPICK_MODEL_RETRY_LIMIT", "0"))
        self.timeout_s = timeout if timeout is not None else 120.0

        kwargs: Dict[str, Any] = {"api_key": key}
        if trust_env is not None:
            kwargs["http_client"] = DefaultHttpxClient(trust_env=trust_env)
        if self.base_url:
            kwargs["base_url"] = self.base_url
        if self.timeout_s is not None:
            kwargs["timeout"] = self.timeout_s
        if max_retries is not None:
            kwargs["max_retries"] = max_retries
        self._client = OpenAI(**kwargs)

    def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = 1024,
        temperature: Optional[float] = None,
        **extra: Any,
    ) -> LLMResponse:
        temp = self.temperature if temperature is None else temperature
        key_payload = {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temp,
            "extra": extra,
        }
        ckey = LLMCache.key(key_payload)
        hit = self.cache.get(ckey)
        if hit is not None:
            return LLMResponse(
                hit["text"],
                hit["model"],
                True,
                hit.get("usage", {}),
                hit.get("raw_response", {}),
                {"http_attempts": 0, "local_cache_hit": True},
            )

        from .admission import AdmissionTimeout, admit, retry_delay

        timeout_s = extra.get("timeout", self.timeout_s)
        deadline = time.monotonic() + float(timeout_s) if (self.admission_dir and timeout_s) else None
        attempts = []
        for number in range(self.retry_limit + 1):
            manager = (
                admit(
                    self.admission_dir,
                    deadline=deadline,
                    max_inflight=self.max_inflight,
                    min_interval_s=self.min_interval_s,
                    coordinator_url=self.coordinator_url,
                    token_file=self.coordinator_token_file,
                    owner_id=self.owner_id,
                    **(
                        {"rate_group": self.rate_group, "instance_id": self.coordinator_instance}
                        if self.rate_group
                        else {}
                    ),
                )
                if self.admission_dir
                else nullcontext({})
            )
            start = time.monotonic()
            admission: Dict[str, Any] = {}
            try:
                with manager as admission:
                    call_extra = dict(extra)
                    if deadline is not None:
                        left = deadline - time.monotonic()
                        if left <= 0:
                            raise AdmissionTimeout("Global budget exhausted before LLM request")
                        call_extra["timeout"] = left
                    attempts.append({"attempt": number + 1, **admission, "started_ns": time.time_ns()})
                    if max_tokens is not None:
                        call_extra["max_tokens"] = max_tokens
                    if temp is not None:
                        call_extra["temperature"] = temp
                    http_start = time.monotonic()
                    admission["http_started"] = True
                    try:
                        resp = self._client.chat.completions.create(
                            model=self.model, messages=messages, **call_extra
                        )
                    finally:
                        if self.rate_group:
                            attempts[-1]["http_elapsed_s"] = time.monotonic() - http_start
                    attempts[-1].update(ok=True, elapsed_s=time.monotonic() - start)
                break
            except Exception as exc:
                metadata = model_error_metadata(exc, secrets=(getattr(self._client, "api_key", None),))
                if attempts and attempts[-1].get("attempt") == number + 1:
                    attempts[-1].update(ok=False, elapsed_s=time.monotonic() - start, error=dict(metadata))
                else:
                    metadata["admission_wait_s"] = time.monotonic() - start
                metadata["transport"] = {"http_attempts": len(attempts), "attempts": attempts}
                exc.orpick_error_metadata = metadata
                delay = retry_delay(metadata) if number < self.retry_limit else None
                if delay is None or (deadline is not None and deadline - time.monotonic() <= delay):
                    raise
                time.sleep(delay)

        text = resp.choices[0].message.content or ""
        usage = resp.usage.model_dump() if getattr(resp, "usage", None) is not None else {}
        raw = resp.model_dump()
        returned_model = resp.model or self.model
        self.cache.put(
            ckey, {"text": text, "model": returned_model, "usage": usage, "raw_response": raw}
        )
        return LLMResponse(
            text,
            returned_model,
            False,
            usage,
            raw,
            {"http_attempts": len(attempts), "attempts": attempts, "local_cache_hit": False},
        )

    def complete(self, prompt: str, system: Optional[str] = None, **kw: Any) -> str:
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, **kw).text

    def complete_json(self, prompt: str, system: Optional[str] = None, **kw: Any) -> Any:
        raw = self.complete(prompt, system=system, **kw)
        return _extract_json(raw)


def _extract_json(raw: str) -> Any:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```", 2)[1]
        if raw.lstrip().lower().startswith("json"):
            raw = raw.lstrip()[4:]
    try:
        return json.loads(raw)
    except Exception:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = raw.find(opener)
        if start < 0:
            continue
        depth = 0
        for i in range(start, len(raw)):
            if raw[i] == opener:
                depth += 1
            elif raw[i] == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(raw[start : i + 1])
                    except Exception:
                        break
    raise ValueError(f"could not parse JSON from LLM output:\n{raw[:500]}")
