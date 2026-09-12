from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import requests


class AllKeysExhaustedError(RuntimeError):
    """Raised when every configured API key has hit a rate/quota error."""


class _RateLimiter:
    """Thread-safe slot reservation so concurrent callers still cap request starts at rpm_limit/min."""

    def __init__(self, rpm_limit: int):
        self._min_interval = 60.0 / rpm_limit
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def wait_for_slot(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_slot)
            self._next_slot = start + self._min_interval
        wait = start - time.monotonic()
        if wait > 0:
            time.sleep(wait)


class _SlidingWindowBudget:
    """Sliding-window rate throttle over an arbitrary unit (requests or tokens)."""

    def __init__(self, limit: int):
        self._limit = limit
        self._lock = threading.Lock()
        self._spent: list[tuple[float, int]] = []  # (timestamp, amount)

    @property
    def limit(self) -> int:
        return self._limit

    def reserve(self, tokens: int) -> None:
        while True:
            accepted, wait = self.try_reserve(tokens)
            if accepted:
                return
            time.sleep(wait + 0.05)

    def try_reserve(self, tokens: int) -> tuple[bool, float]:
        with self._lock:
            now = time.monotonic()
            self._spent = [entry for entry in self._spent if now - entry[0] < 60.0]
            in_window = sum(count for _, count in self._spent)
            if in_window + tokens <= self._limit or not self._spent:
                self._spent.append((now, tokens))
                return True, 0.0
            oldest = self._spent[0][0]
            return False, max(0.0, 60.0 - (now - oldest))

    def release(self, tokens: int) -> None:
        with self._lock:
            for position in range(len(self._spent) - 1, -1, -1):
                if self._spent[position][1] == tokens:
                    del self._spent[position]
                    return

    def force_reserve(self, tokens: int) -> None:
        if tokens <= 0:
            return
        with self._lock:
            self._spent.append((time.monotonic(), tokens))


_CHARS_PER_TOKEN = 4.68


class _KeyPool:
    """One genai.Client per API key, handed out round-robin."""

    def __init__(self, clients: list, rpm_limit: int, tpm_limit: int | None):
        self._clients = clients
        self._requests = [_SlidingWindowBudget(rpm_limit) for _ in clients]
        self._tokens = (
            [_SlidingWindowBudget(tpm_limit) for _ in clients] if tpm_limit else None
        )
        self._cooldown = [0.0] * len(clients)
        self._lock = threading.Lock()
        self._rr = 0

    def __len__(self) -> int:
        return len(self._clients)

    def acquire(self, tokens: int) -> tuple[int, Any]:
        unfittable = self._tokens is not None and tokens > self._tokens[0].limit

        while True:
            now = time.monotonic()
            soonest = 60.0
            with self._lock:
                order = [
                    (self._rr + offset) % len(self._clients)
                    for offset in range(len(self._clients))
                ]
            for index in order:
                if self._cooldown[index] > now:
                    soonest = min(soonest, self._cooldown[index] - now)
                    continue
                accepted, wait = self._requests[index].try_reserve(1)
                if not accepted:
                    soonest = min(soonest, wait)
                    continue
                if self._tokens is not None and not unfittable:
                    token_ok, token_wait = self._tokens[index].try_reserve(tokens)
                    if not token_ok:
                        self._requests[index].release(1)
                        soonest = min(soonest, token_wait)
                        continue
                elif unfittable:
                    self._tokens[index].force_reserve(tokens)
                with self._lock:
                    self._rr = (index + 1) % len(self._clients)
                return index, self._clients[index]
            time.sleep(min(max(soonest, 0.05), 5.0))

    def settle(self, index: int, estimated: int, actual: int) -> None:
        if self._tokens is None:
            return
        self._tokens[index].release(estimated)
        self._tokens[index].force_reserve(actual if actual > 0 else estimated)

    def release(self, index: int, tokens: int) -> None:
        self._requests[index].release(1)
        if self._tokens is not None:
            self._tokens[index].release(tokens)

    def cool_down(self, index: int, seconds: float) -> None:
        self._cooldown[index] = time.monotonic() + seconds

    def all_cooling(self) -> bool:
        now = time.monotonic()
        return all(deadline > now for deadline in self._cooldown)


DEFAULT_KEY_ENVS_OPENROUTER = (
    "OPENROUTER_API_KEY",
)

DEFAULT_KEY_ENVS_GEMINI = (
    "GEMINI_API_KEY_1",
    "GEMINI_API_KEY_2",
    "GEMINI_API_KEY_3",
    "GEMINI_API_KEY_4",
    "GEMINI_API_KEY_5",
    "GEMINI_API_KEY_6",
    "GEMINI_API_KEY_7",
    "GEMINI_API_KEY_8",
    "GEMINI_API_KEY_9",
    "GEMINI_API_KEY_10",
)

DEFAULT_KEY_ENVS = DEFAULT_KEY_ENVS_GEMINI


class LLMClient:
    """Small Gemini client wrapper with RPM throttling, token budgeting and retries."""

    def __init__(
        self,
        model: str,
        rpm_limit: int = 60,
        max_retries: int = 3,
        api_key: str | None = None,
        api_keys: list[str] | None = None,
        thinking_budget: int | None = None,
        thinking_level: str | None = None,
        tpm_limit: int | None = None,
    ):
        if rpm_limit <= 0:
            raise ValueError("rpm_limit must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")

        try:
            from google import genai
            from dotenv import load_dotenv
        except ImportError as exc:
            raise ImportError(
                "The 'google-genai' and 'python-dotenv' packages are required to instantiate LLMClient."
            ) from exc

        load_dotenv(Path.cwd() / ".env")
        if api_keys:
            self._api_keys = [k for k in api_keys if k and str(k).strip()]
        else:
            if api_key:
                self._api_keys = [api_key.strip()]
            else:
                self._api_keys = [
                    key.strip()
                    for key in (os.getenv(name) for name in DEFAULT_KEY_ENVS_GEMINI)
                    if key and key.strip()
                ]
        if not self._api_keys:
            raise ValueError(
                f"Nessuna chiave valida trovata tra {', '.join(DEFAULT_KEY_ENVS_GEMINI)}. Verifica il file .env."
            )

        self.model = model
        self.rpm_limit = rpm_limit
        self.tpm_limit = tpm_limit
        self.max_retries = max_retries
        self.thinking_budget = thinking_budget
        self.thinking_level = thinking_level
        self._genai = genai
        self._pool = _KeyPool(
            [genai.Client(api_key=key) for key in self._api_keys],
            rpm_limit=rpm_limit,
            tpm_limit=tpm_limit,
        )

    def complete(
        self,
        messages: list[dict],
        system: str | None = None,
        max_tokens: int = 64,
        temperature: float | None = None,
    ) -> dict:
        last_error: Exception | None = None
        estimated_input = self._estimate_input_tokens(messages, system)
        max_attempts = self.max_retries + len(self._pool)

        for attempt in range(max_attempts):
            key_index, client = self._pool.acquire(estimated_input)
            try:
                config: dict[str, Any] = {"max_output_tokens": max_tokens}
                if temperature is not None:
                    config["temperature"] = temperature
                thinking_config: dict[str, Any] = {}
                if self.thinking_budget is not None:
                    thinking_config["thinking_budget"] = self.thinking_budget
                if self.thinking_level is not None:
                    thinking_config["thinking_level"] = self.thinking_level
                if thinking_config:
                    config["thinking_config"] = thinking_config
                if system is not None:
                    config["system_instruction"] = system

                response = client.models.generate_content(
                    model=self.model,
                    contents=self._messages_to_contents(messages),
                    config=config,
                )
                usage = getattr(response, "usage_metadata", None)
                prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
                self._pool.settle(key_index, estimated_input, prompt_tokens)
                return {
                    "content": self._extract_text(response),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": getattr(usage, "candidates_token_count", 0) or 0,
                    "thoughts_tokens": getattr(usage, "thoughts_token_count", 0) or 0,
                    "model": self.model,
                }
            except Exception as exc:
                self._pool.release(key_index, estimated_input)
                last_error = exc
                if self._is_quota_error(exc):
                    self._pool.cool_down(key_index, self._retry_delay_seconds(exc, attempt))
                if not self._should_retry(exc) or attempt == max_attempts - 1:
                    if self._is_quota_error(exc):
                        raise AllKeysExhaustedError(
                            f"All {len(self._api_keys)} configured API key(s) hit rate/quota limits."
                        ) from exc
                    raise
                if not self._is_quota_error(exc):
                    time.sleep(self._retry_delay_seconds(exc, attempt))

        raise AllKeysExhaustedError(
            f"All {len(self._api_keys)} configured API key(s) hit rate/quota limits."
        ) from last_error

    @staticmethod
    def _estimate_input_tokens(messages: list[dict], system: str | None) -> int:
        chars = sum(len(str(message.get("content", ""))) for message in messages)
        if system:
            chars += len(system)
        return max(1, int(chars / _CHARS_PER_TOKEN))

    @staticmethod
    def _is_quota_error(exc: Exception) -> bool:
        return getattr(exc, "code", None) == 429 or getattr(exc, "status_code", None) == 429

    def _should_retry(self, exc: Exception) -> bool:
        status_code = getattr(exc, "status_code", None)
        code = getattr(exc, "code", None)
        retryable_codes = {429, 500, 502, 503, 504}
        text = str(exc)
        return (
            status_code in retryable_codes
            or code in retryable_codes
            or any(str(retry_code) in text for retry_code in retryable_codes)
        )

    @staticmethod
    def _retry_delay_seconds(exc: Exception, attempt: int) -> float:
        text = str(exc)
        match = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", text)
        if not match:
            match = re.search(r"retry in (\d+(?:\.\d+)?)s", text, flags=re.IGNORECASE)
        if match:
            return min(float(match.group(1)) + 2.0, 90.0)
        return min(2**attempt, 30)

    @staticmethod
    def _messages_to_contents(messages: list[dict]) -> list[dict]:
        contents: list[dict] = []
        for message in messages:
            role = message.get("role", "user")
            gemini_role = "model" if role == "assistant" else "user"
            contents.append(
                {
                    "role": gemini_role,
                    "parts": [{"text": str(message.get("content", ""))}],
                }
            )
        return contents

    @staticmethod
    def _extract_text(response: Any) -> str:
        text = getattr(response, "text", None)
        if text is not None:
            return str(text).strip()
        parts: list[str] = []
        for candidate in getattr(response, "candidates", []) or []:
            content = getattr(candidate, "content", None)
            for part in getattr(content, "parts", []) or []:
                if getattr(part, "thought", False):
                    continue
                part_text = getattr(part, "text", None)
                if part_text:
                    parts.append(str(part_text))
        return "".join(parts).strip()


class GroqClient:
    """Small Groq OpenAI-compatible chat client with RPM throttling and retries."""

    def __init__(self, model: str, rpm_limit: int = 60, max_retries: int = 3):
        if rpm_limit <= 0:
            raise ValueError("rpm_limit must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")

        try:
            from dotenv import load_dotenv
        except ImportError as exc:
            raise ImportError(
                "The 'python-dotenv' package is required to instantiate GroqClient."
            ) from exc

        load_dotenv(Path.cwd() / ".env")
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set. Add it to your environment or .env file.")

        self.model = model
        self.rpm_limit = rpm_limit
        self.max_retries = max_retries
        self._api_key = api_key
        self._limiter = _RateLimiter(rpm_limit)

    def complete(
        self,
        messages: list[dict],
        system: str | None = None,
        max_tokens: int = 64,
        temperature: float | None = None,
    ) -> dict:
        last_error: Exception | None = None
        request_messages = []
        if system is not None:
            request_messages.append({"role": "system", "content": system})
        request_messages.extend(
            {"role": message.get("role", "user"), "content": str(message.get("content", ""))}
            for message in messages
        )

        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                request_payload: dict[str, Any] = {
                    "model": self.model,
                    "messages": request_messages,
                    "max_tokens": max_tokens,
                }
                if temperature is not None:
                    request_payload["temperature"] = temperature
                response = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json=request_payload,
                    timeout=60,
                )
                if response.status_code >= 400:
                    raise RuntimeError(f"{response.status_code} {response.text}")
                payload = response.json()
                usage = payload.get("usage", {})
                content = payload["choices"][0]["message"].get("content", "")
                return {
                    "content": str(content).strip(),
                    "prompt_tokens": usage.get("prompt_tokens", 0) or 0,
                    "completion_tokens": usage.get("completion_tokens", 0) or 0,
                    "thoughts_tokens": 0,
                    "model": self.model,
                }
            except Exception as exc:
                last_error = exc
                if not self._should_retry(exc) or attempt == self.max_retries:
                    raise
                time.sleep(min(2**attempt, 30))

        raise RuntimeError("Groq request failed") from last_error

    def _throttle(self) -> None:
        self._limiter.wait_for_slot()

    @staticmethod
    def _should_retry(exc: Exception) -> bool:
        text = str(exc)
        return any(code in text for code in ["429", "500", "502", "503", "504"])


class _OpenRouterRetryableError(Exception):
    def __init__(self, status_code: int, message: str, retry_after: float):
        super().__init__(f"Status {status_code}: {message}")
        self.status_code = status_code
        self.message = message
        self.retry_after = retry_after


class OpenRouterClient:
    """OpenRouter client with automatic Retry-After handling, rate limiting, and zero-tracking privacy."""

    def __init__(
        self,
        model: str,
        rpm_limit: int = 20,
        max_retries: int = 3,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
    ):
        if rpm_limit <= 0:
            raise ValueError("rpm_limit must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")

        try:
            from dotenv import load_dotenv
        except ImportError as exc:
            raise ImportError(
                "The 'python-dotenv' package is required to instantiate OpenRouterClient."
            ) from exc

        load_dotenv(Path.cwd() / ".env")
        resolved_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not resolved_key:
            raise ValueError(
                "OPENROUTER_API_KEY is not set. Pass it explicitly or add it to your .env file."
            )

        self.model = model
        self.rpm_limit = rpm_limit
        self.max_retries = max_retries
        self.reasoning_effort = reasoning_effort
        self._api_key = resolved_key
        self._limiter = _RateLimiter(rpm_limit)

    def complete(
        self,
        messages: list[dict],
        system: str | None = None,
        max_tokens: int = 8192,
        temperature: float | None = None,
    ) -> dict:
        last_error: Exception | None = None
        request_messages = []
        if system is not None:
            request_messages.append({"role": "system", "content": system})
        request_messages.extend(
            {
                "role": message.get("role", "user"),
                "content": str(message.get("content", "")),
            }
            for message in messages
        )

        for attempt in range(self.max_retries + 1):
            self._limiter.wait_for_slot()
            try:
                request_payload: dict[str, Any] = {
                    "model": self.model,
                    "messages": request_messages,
                    "max_tokens": max_tokens,

                }

                if self.reasoning_effort is not None:
                    request_payload["reasoning"] = {"effort": self.reasoning_effort}

                if temperature is not None:
                    request_payload["temperature"] = temperature

                response = requests.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json=request_payload,
                    timeout=360,
                )

                if response.status_code == 402:
                    raise AllKeysExhaustedError(
                        f"OpenRouter quota/crediti esauriti (402): {response.text}"
                    )

                if 400 <= response.status_code < 500 and response.status_code not in (408, 429):
                    raise RuntimeError(
                        f"OpenRouter Client Error ({response.status_code}): {response.text}"
                    )

                if response.status_code >= 400:
                    delay = self._extract_retry_delay(response, attempt)
                    raise _OpenRouterRetryableError(
                        status_code=response.status_code,
                        message=response.text,
                        retry_after=delay,
                    )

                payload = response.json()

                if "error" in payload:
                    err_msg = payload["error"].get("message", str(payload["error"]))
                    raise RuntimeError(f"OpenRouter API Error: {err_msg}")

                choices = payload.get("choices", [])
                if not choices:
                    raise RuntimeError(f"OpenRouter returned empty choices: {payload}")

                usage = payload.get("usage", {})
                message_obj = choices[0].get("message", {})
                content = message_obj.get("content", "")

                # Estrazione token di reasoning / thoughts se presenti nei metadati del provider
                thoughts_tokens = 0
                if "completion_tokens_details" in usage:
                    thoughts_tokens = usage["completion_tokens_details"].get("reasoning_tokens", 0) or 0

                return {
                    "content": str(content).strip(),
                    "prompt_tokens": usage.get("prompt_tokens", 0) or 0,
                    "completion_tokens": usage.get("completion_tokens", 0) or 0,
                    "thoughts_tokens": thoughts_tokens,
                    "model": payload.get("model", self.model),
                }

            except _OpenRouterRetryableError as exc:
                last_error = exc
                if attempt == self.max_retries:
                    if exc.status_code == 429:
                        raise AllKeysExhaustedError(
                            f"OpenRouter: tentativi esauriti su limite di quota (429): {exc.message}"
                        ) from exc
                    raise RuntimeError(
                        f"OpenRouter fallito dopo {self.max_retries} tentativi: {exc.message}"
                    ) from exc
                time.sleep(exc.retry_after)

            except requests.exceptions.RequestException as exc:
                last_error = exc
                if attempt == self.max_retries:
                    raise
                time.sleep(min(2**attempt, 15))

            except Exception:
                raise

        raise RuntimeError("OpenRouter request failed") from last_error

    @staticmethod
    def _extract_retry_delay(response: requests.Response, attempt: int) -> float:
        header_delay = response.headers.get("Retry-After")
        if header_delay:
            try:
                return max(float(header_delay), 1.0)
            except ValueError:
                pass

        try:
            body = response.json()
            if "error" in body and isinstance(body["error"], dict):
                msg = body["error"].get("message", "")
                match = re.search(r"(\d+(?:\.\d+)?)s", msg)
                if match:
                    return float(match.group(1)) + 0.5
        except Exception:
            pass

        return min(2 ** (attempt + 1), 30.0)


def create_client(
    provider: str,
    model: str,
    rpm_limit: int,
    max_retries: int = 3,
    api_key_env: str | None = None,
    api_key_envs: list[str] | None = None,
    tpm_limit: int | None = None,
    thinking_budget: int | None = None,
    thinking_level: str | None = None,
    reasoning_effort: str | None = None,
):
    """Factory unificata: crea il client del provider corretto risolvendo le API key."""
    if provider == "openrouter":
        key = os.getenv(api_key_env) if api_key_env else os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise ValueError("OPENROUTER_API_KEY non trovata nel .env o nella variabile indicata.")
        return OpenRouterClient(
            model=model,
            rpm_limit=rpm_limit,
            max_retries=max_retries,
            api_key=key.strip(),
            reasoning_effort=reasoning_effort,
        )

    elif provider == "groq":
        return GroqClient(
            model=model,
            rpm_limit=rpm_limit,
            max_retries=max_retries,
        )

    elif provider == "gemini":
        # Precedenza assoluta alla chiave singola se specificata esplicitamente
        if api_key_env:
            val = os.getenv(api_key_env)
            keys = [val.strip()] if val else []
        elif api_key_envs:
            keys = [os.getenv(k).strip() for k in api_key_envs if os.getenv(k)]
        else:
            keys = [os.getenv(k).strip() for k in DEFAULT_KEY_ENVS_GEMINI if os.getenv(k)]

        keys = [k for k in keys if k]
        if not keys:
            raise ValueError(
                "Nessuna chiave valida trovata per Gemini nel file .env. "
                "Verifica di aver impostato almeno una GEMINI_API_KEY_N o GOOGLE_API_KEY."
            )

        return LLMClient(
            model=model,
            rpm_limit=rpm_limit,
            max_retries=max_retries,
            api_keys=keys,
            tpm_limit=tpm_limit or None,
            thinking_budget=thinking_budget,
            thinking_level=thinking_level,
        )

    else:
        raise ValueError(f"Provider non riconosciuto: {provider!r}")