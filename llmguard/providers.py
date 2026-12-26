"""Text adapters. Credentials are resolved by provider, never accepted from a model."""

from __future__ import annotations

import ipaddress
import os
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

import requests


class ProviderError(RuntimeError):
    """Safe to surface. Never contains provider response bodies or headers."""


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str, **kwargs: Any) -> str: ...

    @abstractmethod
    def get_name(self) -> str: ...

    def embed(self, text: str) -> tuple[list[float], int]:
        raise ProviderError("embedding service required")


class DeferredProvider(LLMProvider):
    """One CLI request. The enclosing command owns the server lifetime."""

    def __init__(self, start: Callable[[], LLMProvider]):
        self._start = start
        self.provider: LLMProvider | None = None
        self.startup_ms: float | None = None

    def _load(self) -> LLMProvider:
        if self.provider is None:
            t0 = time.perf_counter()
            try:
                self.provider = self._start()
            except OSError as exc:
                raise ProviderError("could not start inference") from exc
            finally:
                self.startup_ms = round(1000 * (time.perf_counter() - t0), 2)
        return self.provider

    def get_name(self) -> str:
        return "local"

    def generate(self, prompt: str, **kwargs: Any) -> str:
        return self._load().generate(prompt, **kwargs)

    def embed(self, text: str) -> tuple[list[float], int]:
        return self._load().embed(text)


class SingleCall(LLMProvider):
    """Per-request budget and measurements. Never share between concurrent messages."""

    def __init__(self, provider: LLMProvider | None):
        self.provider = provider
        self.ms: float | None = None
        self.usage: list[int] | None = None

    def capture(self, prompt: int, completion: int) -> None:
        self.usage = [prompt, completion]

    def get_name(self) -> str:
        return self.provider.get_name() if self.provider is not None else "offline"

    def generate(self, prompt: str, **kwargs: Any) -> str:
        if self.ms is not None or self.provider is None:
            raise ValueError("no inference budget")
        start = time.perf_counter()
        self.ms = 0.0
        try:
            return self.provider.generate(prompt, on_usage=self.capture, **kwargs)
        finally:
            self.ms = round(1000 * (time.perf_counter() - start), 2)

    def embed(self, text: str) -> tuple[list[float], int]:
        if self.ms is not None or self.provider is None:
            raise ValueError("no inference budget")
        start = time.perf_counter()
        self.ms = 0.0
        try:
            vector, n = self.provider.embed(text)
            self.capture(n, 0)
            return vector, n
        finally:
            self.ms = round(1000 * (time.perf_counter() - start), 2)


def _chat(prompt: str, kw: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": kw.get("system", "You are a helpful assistant.")},
        {"role": "user", "content": prompt},
    ]


def _local(base: str) -> str:
    parts = urlsplit(base)
    if (
        parts.scheme != "http"
        or parts.username is not None
        or parts.password is not None
        or (parts.path not in ("", "/") or parts.query or parts.fragment or not parts.port)
    ):
        raise ValueError("use an HTTP loopback origin with a port")
    if not ipaddress.ip_address(parts.hostname or "").is_loopback:
        raise ValueError("expected loopback address")
    return base.rstrip("/")


def _post(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    kw: dict[str, Any],
    *,
    local: bool = False,
) -> dict[str, Any]:
    retries, timeout = kw.get("max_retries", 0), kw.get("timeout", 30)
    if (
        type(retries) is not int
        or not 0 <= retries <= 3
        or type(timeout) is not int
        or not 1 <= timeout <= 300
    ):
        raise ValueError("request limits")
    for attempt in range(retries + 1):
        try:
            with requests.Session() as session:
                # Avoid proxying local prompts or pulling implicit credentials from netrc.
                session.trust_env = False
                post = session.post if local else requests.post
                response = post(
                    url, headers=headers, json=body, timeout=timeout, allow_redirects=False
                )
                if response.status_code in (429, 502, 503, 504) and attempt < retries:
                    time.sleep(0.25 * 2**attempt)
                    continue
                if isinstance(response.status_code, int) and not 200 <= response.status_code < 300:
                    raise ProviderError("provider rejected request")
                response.raise_for_status()
                result = response.json()
                if not isinstance(result, dict):
                    raise ProviderError("invalid provider response")
                return result
        except (requests.Timeout, requests.ConnectionError):
            if attempt < retries:
                time.sleep(0.25 * 2**attempt)
                continue
            raise ProviderError("provider unavailable") from None
        except (requests.RequestException, ValueError, RecursionError):
            raise ProviderError("invalid provider response") from None
    raise ProviderError("provider unavailable")


def _answer(result: dict[str, Any], kind: str) -> str:
    try:
        if kind == "anthropic":
            if result.get("stop_reason") in ("max_tokens", "refusal", "tool_use"):
                raise ProviderError("incomplete generation")
            text = "".join(
                item["text"] for item in result["content"] if item.get("type", "text") == "text"
            )
        elif kind == "ollama":
            if result.get("done") is not True or result.get("done_reason") == "length":
                raise ProviderError("incomplete generation")
            text = result["message"]["content"]
        else:
            first = result["choices"][0]
            if first.get("finish_reason", "stop") != "stop":
                raise ProviderError("incomplete generation")
            text = first["message"]["content"]
        if type(text) is not str or not text.strip() or len(text) > 65536:
            raise ProviderError("invalid model text")
        text.encode("utf-8")
        return text
    except (KeyError, AttributeError, IndexError, TypeError, UnicodeError):
        raise ProviderError("invalid provider response") from None


def _usage(result: dict[str, Any], kw: dict[str, Any]) -> None:
    # The collector belongs to this call, not the shared provider instance.
    callback = kw.get("on_usage")
    if callback is None:
        return
    usage = result.get("usage")
    if isinstance(usage, dict):
        counts = (usage.get("prompt_tokens"), usage.get("completion_tokens"))
    else:
        counts = (result.get("prompt_eval_count"), result.get("eval_count"))
    if all(type(n) is int and 0 <= n <= 1_000_000 for n in counts):
        callback(*counts)


class OpenAIProvider(LLMProvider):
    api_url = "https://api.openai.com/v1/chat/completions"
    local = False

    def __init__(self, api_key: str | None = None, model: str = "gpt-4o-mini"):
        self.api_key = os.getenv("OPENAI_API_KEY", "") if api_key is None else api_key
        self.model = model

    def get_name(self) -> str:
        return "openai"

    def generate(self, prompt: str, **kwargs: Any) -> str:
        if not self.api_key and not self.local:
            raise ValueError("OpenAI API key not set")
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body: dict[str, Any] = {
            "model": self.model,
            "messages": _chat(prompt, kwargs),
            "temperature": kwargs.get("temperature", 0),
            "max_tokens": kwargs.get("max_tokens", 256),
        }
        if self.local and kwargs.get("schema"):
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "action", "strict": True, "schema": kwargs["schema"]},
            }
        result = _post(self.api_url, headers, body, kwargs, local=self.local)
        _usage(result, kwargs)
        return _answer(result, self.get_name())


class LocalProvider(OpenAIProvider):
    """llama.cpp / OpenAI-compatible local servers. No cloud fallback."""

    local = True

    def __init__(
        self, api_key: str | None = None, model: str = "local", api_base: str | None = None
    ):
        super().__init__(api_key=api_key or "", model=model)
        self.api_url = _local(api_base or "http://127.0.0.1:8080") + "/v1/chat/completions"

    def get_name(self) -> str:
        return "local"

    def embed(self, text: str | list[int]) -> tuple[list[float], int]:
        """One text or token sequence, one vector. No chat template or hidden retries."""
        result = _post(
            self.api_url.removesuffix("/chat/completions") + "/embeddings",
            {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {},
            {"model": self.model, "input": text},
            {"timeout": 30},
            local=True,
        )
        try:
            rows = result["data"]
            tokens = result["usage"]["prompt_tokens"]
            if (
                type(rows) is not list
                or len(rows) != 1
                or type(tokens) is not int
                or not 1 <= tokens <= 2048
            ):
                raise ValueError
            return rows[0]["embedding"], tokens
        except (KeyError, TypeError, ValueError):
            raise ProviderError("invalid embedding response") from None


class OllamaProvider(LLMProvider):
    def __init__(self, model: str = "qwen2.5:1.5b", api_base: str | None = None):
        self.api_url = _local(api_base or "http://127.0.0.1:11434") + "/api/chat"
        self.model = model

    def get_name(self) -> str:
        return "ollama"

    def generate(self, prompt: str, **kwargs: Any) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _chat(prompt, kwargs),
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", 0),
                "num_predict": kwargs.get("max_tokens", 256),
            },
        }
        if kwargs.get("schema"):
            payload["format"] = kwargs["schema"]
        result = _post(self.api_url, {}, payload, kwargs, local=True)
        _usage(result, kwargs)
        return _answer(result, self.get_name())


class AnthropicProvider(LLMProvider):
    api_url = "https://api.anthropic.com/v1/messages"

    def __init__(self, api_key: str | None = None, model: str = "claude-sonnet-4-5"):
        self.api_key = os.getenv("ANTHROPIC_API_KEY", "") if api_key is None else api_key
        self.model = model

    def get_name(self) -> str:
        return "anthropic"

    def generate(self, prompt: str, **kwargs: Any) -> str:
        if not self.api_key:
            raise ValueError("Anthropic API key not set")
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        payload = {
            "model": self.model,
            "system": _chat(prompt, kwargs)[0]["content"],
            "messages": _chat(prompt, kwargs)[1:],
            "temperature": kwargs.get("temperature", 0),
            "max_tokens": kwargs.get("max_tokens", 256),
        }
        return _answer(_post(self.api_url, headers, payload, kwargs), self.get_name())


class AzureOpenAIProvider(LLMProvider):
    def __init__(
        self, api_key: str | None = None, api_base: str | None = None, deployment: str = "gpt-4"
    ):
        self.api_key = os.getenv("AZURE_OPENAI_API_KEY", "") if api_key is None else api_key
        self.api_base = api_base or os.getenv("AZURE_OPENAI_API_BASE", "")
        self.deployment = deployment

    def get_name(self) -> str:
        return "azure-openai"

    def generate(self, prompt: str, **kwargs: Any) -> str:
        if not self.api_key or not re.fullmatch(
            r"https://[A-Za-z0-9-]+\.openai\.azure\.com/?", self.api_base
        ):
            raise ValueError("Azure resource origin or API key missing")
        if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,96}", self.deployment) or self.deployment in (
            ".",
            "..",
        ):
            raise ValueError("invalid deployment")
        url = (
            f"{self.api_base.rstrip('/')}/openai/deployments/{self.deployment}"
            "/chat/completions?api-version=2024-10-21"
        )
        payload = {
            "messages": _chat(prompt, kwargs),
            "temperature": kwargs.get("temperature", 0),
            "max_tokens": kwargs.get("max_tokens", 256),
        }
        return _answer(_post(url, {"api-key": self.api_key}, payload, kwargs), self.get_name())


PROVIDERS: dict[str, type[LLMProvider]] = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "azure-openai": AzureOpenAIProvider,
    "ollama": OllamaProvider,
    "local": LocalProvider,
}


def get_provider(name: str, **kwargs: Any) -> LLMProvider | None:
    factory = PROVIDERS.get(name.lower())
    return factory(**kwargs) if factory else None
