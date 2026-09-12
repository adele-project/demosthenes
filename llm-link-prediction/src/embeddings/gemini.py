"""Gemini embedding backend for component encoding.

Mirrors the shape of `src/llm/client.py`'s LLMClient -- multi-key rotation on
quota errors, RPM throttling, retry with the server's own retryDelay -- but for
`models.embed_content` rather than `generate_content`. Only used by
`src/embeddings/encoder.py` when the requested embedding model is a Gemini one;
the sentence-transformers path never imports this module.
"""
from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path

import numpy as np

from src.llm.client import (
    DEFAULT_KEY_ENVS as CLIENT_KEY_ENVS,
    AllKeysExhaustedError,
    _CHARS_PER_TOKEN,
    _RateLimiter,
    _SlidingWindowBudget,
)

# gemini-embedding-001 is Matryoshka-trained: any output_dimensionality is a
# valid prefix of the full 3072-wide vector, but the API only returns a
# unit-norm vector at the full width. Below it the caller must renormalise --
# see encode() -- or cosine similarity silently becomes a dot product over
# vectors of differing length.
NATIVE_DIM = 3072

# Both the query source and the pool sources are the same kind of object (an
# argument component's text), so demo retrieval is a symmetric similarity
# problem, not asymmetric query->document retrieval. RETRIEVAL_QUERY /
# RETRIEVAL_DOCUMENT would embed the two sides into deliberately different
# regions of the space, which is wrong here.
DEFAULT_TASK_TYPE = "SEMANTIC_SIMILARITY"

# Derived from src/llm/client.py rather than restated, so the embedding and
# generation paths cannot drift into disagreeing about which env vars hold keys.
# Keeping a second hand-written copy is what let the F2/F3 `--api-key-envs`
# defaults quietly narrow to the numbered pool while these lists still trailed
# the unnumbered names: a checkout following the older .env.example then failed
# with "none of the env vars are set" while perfectly good keys sat in the file.
# The list is deliberately wider than any one .env -- unset names are filtered.
DEFAULT_KEY_ENVS = ",".join(CLIENT_KEY_ENVS)

# Quota accounting for this endpoint, measured against AI Studio's live counters
# on 2026-08-15 (free tier: 100 RPM / 30,000 TPM / 1,000 RPD):
#
#   *Every content item in a batch counts as its own request.* Sending one batch
#   of 64 texts moved the RPM counter to 64/100 and the RPD counter by 64, while
#   TPM sat at 4.77K/30K. Third-party docs claiming a batch counts as a single
#   request are wrong for embed_content, and believing them is what made the
#   first build attempts spend nearly all their wall time in 429 backoff.
#
# So the binding constraint is items per minute, not tokens per minute, and
# batching buys request efficiency but no quota relief whatsoever.
# Items/minute per key. Deliberately 60 rather than a near-the-limit 90: this
# budget is a *sliding* 60s window while the server enforces *fixed* minute
# buckets, so a burst straddling a bucket boundary can place well over the
# nominal rate inside one of the server's minutes. At 90/100 there is no room to
# absorb that, and a sustained build reliably stalls near the end with repeated
# 429s whose retryDelay (~59s) is the bucket reset, not a daily cap -- measured
# 2026-08-15, when a 2,542-item build wedged at 2,010 with all three keys
# healthy the moment it gave up.
DEFAULT_IPM_LIMIT = 60
DEFAULT_TPM_LIMIT = 25_000    # under 30k TPM; not usually the binding limit
FREE_TIER_DAILY_ITEMS = 1_000

# How long a key that reports a *daily* quota failure is taken out of rotation.
# Long enough that it is effectively parked for the session; the checkpoint plus
# a rerun after the quota resets is the intended recovery, not waiting in-process.
DAILY_QUOTA_COOLDOWN_SECONDS = 6 * 60 * 60

# _CHARS_PER_TOKEN and _SlidingWindowBudget now live in src/llm/client.py and are
# imported above: the generation path needs the same sliding-window reservation
# to spread a concurrent run across its keys, and a second hand-written copy is
# exactly the drift this module's header warns about for the key-env lists.


def is_gemini_model(model_name: str) -> bool:
    """True for the model names this backend serves. Kept deliberately narrow:
    an unrecognised name falls through to sentence-transformers, which fails
    loudly with a model-not-found rather than burning quota on a typo."""
    name = model_name.lower()
    return name.startswith("gemini-embedding") or name.startswith("text-embedding-00")


class GeminiEmbedder:
    """Batched text embedding over the Gemini API.

    Batches are sent whole; a batch that fails for a reason retrying will not
    fix is bisected and the halves are retried individually (see _embed_batch),
    so one oversized or malformed component cannot fail the whole build without
    naming itself.
    """

    def __init__(
        self,
        model: str = "gemini-embedding-001",
        api_keys: list[str] | None = None,
        api_key_envs: str = DEFAULT_KEY_ENVS,
        rpm_limit: int = 100,
        max_retries: int = 5,
        task_type: str = DEFAULT_TASK_TYPE,
        output_dimensionality: int | None = None,
        tpm_limit: int = DEFAULT_TPM_LIMIT,
        ipm_limit: int = DEFAULT_IPM_LIMIT,
    ) -> None:
        if rpm_limit <= 0:
            raise ValueError("rpm_limit must be positive")
        if tpm_limit <= 0:
            raise ValueError("tpm_limit must be positive")
        if ipm_limit <= 0:
            raise ValueError("ipm_limit must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if output_dimensionality is not None and output_dimensionality <= 0:
            raise ValueError("output_dimensionality must be positive")

        try:
            from google import genai
            from dotenv import load_dotenv
        except ImportError as exc:
            raise ImportError(
                "The 'google-genai' and 'python-dotenv' packages are required to "
                "instantiate GeminiEmbedder. Install dependencies with "
                "'pip install -r requirements.txt'."
            ) from exc

        load_dotenv(Path.cwd() / ".env")
        if api_keys:
            self._api_keys = list(api_keys)
        else:
            names = [name.strip() for name in api_key_envs.split(",") if name.strip()]
            self._api_keys = [key for key in (os.getenv(name) for name in names) if key]
            if not self._api_keys:
                raise ValueError(
                    f"None of the env vars {names} are set with an API key. "
                    "Add one to your environment or .env file."
                )

        self.model = model
        self.rpm_limit = rpm_limit
        self.tpm_limit = tpm_limit
        self.ipm_limit = ipm_limit
        self.max_retries = max_retries
        self.task_type = task_type
        self.output_dimensionality = output_dimensionality
        self._genai = genai
        # One client per key, held for the lifetime of the embedder. Building a
        # client per call and letting it fall out of scope closes the underlying
        # transport, which surfaces as "Cannot send a request, as the client has
        # been closed" rather than anything resembling the real problem.
        self._clients = [genai.Client(api_key=key) for key in self._api_keys]
        # The quota is per *project*, per user, per model
        # (quotaId EmbedContentRequestsPerMinutePerUserPerProjectPerModel-FreeTier),
        # and these keys were measured on 2026-08-15 to sit in separate projects:
        # key 1 at its 100/min ceiling did not stop keys 2 and 3 serving. So each
        # key gets its own budget and work is spread round-robin across them,
        # multiplying sustained throughput by the number of keys, instead of the
        # old behaviour of draining one key and only then moving to the next.
        self._key_items = [_SlidingWindowBudget(ipm_limit) for _ in self._api_keys]
        self._key_cooldown = [0.0] * len(self._api_keys)  # monotonic time each key is usable again
        # Whether a key's cooldown came from a *daily* quotaId. Tracked explicitly
        # rather than inferred from how long the cooldown is: a per-minute bucket
        # reset reports retryDelay ~59s (see DEFAULT_IPM_LIMIT), which lands just
        # over any threshold meant to spot the daily park, so magnitude cannot
        # tell the two apart. Only quotaId can.
        self._key_daily_exhausted = [False] * len(self._api_keys)
        self._rr = 0
        self._limiter = _RateLimiter(rpm_limit * len(self._api_keys))
        self._tokens = _SlidingWindowBudget(tpm_limit * len(self._api_keys))

    # -- public ------------------------------------------------------------

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress: bool = True,
        on_batch=None,
        done_offset: int = 0,
    ) -> np.ndarray:
        """Embed every text, in input order, as a float32 (len(texts), dim) array.

        `on_batch(vectors_so_far)` is called after each successful batch, so the
        caller can checkpoint. This matters here rather than being a nicety: the
        free tier allows 1,000 items per day against a 2,542-component corpus,
        so a full build *necessarily* runs out of quota partway and must be able
        to resume tomorrow instead of discarding a day's work. `done_offset` is
        how many texts a previous session already finished, for progress display.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        total = len(texts) + done_offset
        vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                vectors.extend(self._embed_batch(batch))
                if show_progress:
                    print(
                        f"  embedded {done_offset + min(start + batch_size, len(texts))}/{total}",
                        flush=True,
                    )
                if on_batch is not None:
                    on_batch(self._finalize(vectors))
        except AllKeysExhaustedError:
            # Progress is already checkpointed by on_batch; re-raise so the
            # caller can report how far it got rather than pretending success.
            raise

        if len(vectors) != len(texts):
            raise RuntimeError(
                f"Embedding count mismatch: sent {len(texts)} texts, got {len(vectors)} vectors."
            )
        return self._finalize(vectors)

    def _finalize(self, vectors: list[list[float]]) -> np.ndarray:
        array = np.asarray(vectors, dtype=np.float32)
        if array.size and self._needs_renormalisation(array.shape[1]):
            norms = np.linalg.norm(array, axis=1, keepdims=True)
            array = np.divide(array, norms, out=np.zeros_like(array), where=norms > 0)
        return array

    def _needs_renormalisation(self, dim: int) -> bool:
        """The API returns unit-norm vectors only at the model's native width."""
        return dim < NATIVE_DIM

    # -- request plumbing --------------------------------------------------

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        try:
            return self._embed_batch_once(batch)
        except AllKeysExhaustedError:
            raise
        except Exception:
            if len(batch) == 1:
                raise
            middle = len(batch) // 2
            return self._embed_batch(batch[:middle]) + self._embed_batch(batch[middle:])

    def _acquire_key(self, n_items: int) -> int:
        """Index of a key with room for `n_items` right now, waiting only if no
        key has room. Round-robin, so load spreads evenly rather than pinning
        every request to the first key until it 429s."""
        while True:
            soonest = None
            for offset in range(len(self._clients)):
                index = (self._rr + offset) % len(self._clients)
                remaining_cooldown = self._key_cooldown[index] - time.monotonic()
                if remaining_cooldown > 0:
                    soonest = remaining_cooldown if soonest is None else min(soonest, remaining_cooldown)
                    continue
                accepted, wait = self._key_items[index].try_reserve(n_items)
                if accepted:
                    self._rr = (index + 1) % len(self._clients)
                    return index
                soonest = wait if soonest is None else min(soonest, wait)
            time.sleep(min(soonest or 1.0, 60.0) + 0.05)

    def _embed_batch_once(self, batch: list[str]) -> list[list[float]]:
        config: dict = {"task_type": self.task_type}
        if self.output_dimensionality is not None:
            config["output_dimensionality"] = self.output_dimensionality

        last_error: Exception | None = None
        attempt = 0
        # Moving to a different key is not a retry: a key that is merely at its
        # per-minute ceiling says nothing about whether its siblings are, so
        # rotating must not consume the budget reserved for genuine failures.
        # Bounded separately only so a pathological all-keys-throttled state
        # terminates instead of spinning.
        rotations = 0
        max_rotations = len(self._clients) * (self.max_retries + 1)

        while True:
            # Items first: this is the limit that actually binds, since each
            # content in the batch is charged as its own request against the
            # per-project 100/min ceiling.
            key_index = self._acquire_key(len(batch))
            self._tokens.reserve(_estimate_tokens(batch))
            self._limiter.wait_for_slot()
            try:
                response = self._clients[key_index].models.embed_content(
                    model=self.model,
                    contents=batch,
                    config=config,
                )
                embeddings = getattr(response, "embeddings", None) or []
                if len(embeddings) != len(batch):
                    raise RuntimeError(
                        f"API returned {len(embeddings)} embeddings for {len(batch)} inputs."
                    )
                return [list(embedding.values) for embedding in embeddings]
            except Exception as exc:
                last_error = exc
                # The request never landed, so its local reservations should not
                # count against the next one.
                self._key_items[key_index].release(len(batch))
                self._tokens.release(_estimate_tokens(batch))
                if not _should_retry(exc):
                    raise
                delay = _retry_delay_seconds(exc, attempt)

                if _is_quota_error(exc):
                    # Sideline this key and let the others carry the load. Only
                    # when every key is cooling down do we actually sleep.
                    #
                    # A *daily* exhaustion reports a retryDelay of ~1 minute even
                    # though the quota will not reset for hours (observed
                    # 2026-08-15), so honouring it would send round-robin back to
                    # a dead key every minute for the rest of the run. Park it
                    # for the session instead and let the remaining keys finish.
                    cooldown = delay
                    if "PerDay" in _quota_id(exc):
                        cooldown = DAILY_QUOTA_COOLDOWN_SECONDS
                        self._key_daily_exhausted[key_index] = True
                        print(
                            f"  key {key_index + 1}/{len(self._api_keys)} has hit its DAILY "
                            "quota; parking it and continuing on the remaining keys.",
                            flush=True,
                        )
                    self._key_cooldown[key_index] = time.monotonic() + cooldown
                    # Every key parked on its daily quota: no amount of waiting
                    # inside this process will help, so stop immediately rather
                    # than grinding through retries that each sleep a minute.
                    # The checkpoint plus a rerun after reset is the recovery.
                    #
                    # Keyed on the daily flag, not on cooldown length. Testing
                    # `parked > now + 60` instead treated an ordinary per-minute
                    # 429 (retryDelay ~59s, so cooldown ~61s) as daily exhaustion
                    # and aborted the build -- fatal on the first throttle for a
                    # single-key checkout, which is what .env.example provisions.
                    if all(self._key_daily_exhausted):
                        raise AllKeysExhaustedError(
                            f"All {len(self._api_keys)} configured API key(s) have hit their "
                            "DAILY embedding quota. Rerun once it resets; the build resumes "
                            "from its checkpoint."
                        ) from exc
                    rotations += 1
                    if rotations >= max_rotations:
                        raise AllKeysExhaustedError(
                            f"All {len(self._api_keys)} configured API key(s) hit "
                            "rate/quota limits while embedding."
                        ) from exc
                    if any(cooldown <= time.monotonic() for cooldown in self._key_cooldown):
                        continue

                if attempt >= self.max_retries:
                    if _is_quota_error(exc):
                        raise AllKeysExhaustedError(
                            f"All {len(self._api_keys)} configured API key(s) hit "
                            "rate/quota limits while embedding."
                        ) from exc
                    raise last_error
                # Announced rather than silent: a build quietly spending its wall
                # time in backoff looks identical to a stalled one, and the
                # difference decides whether the fix is a config change or a bug hunt.
                # quotaId is pulled out explicitly rather than left to the
                # truncated message body: it is the one field that separates a
                # per-minute ceiling from a daily cap, which have different
                # fixes, and it sits far past any sensible truncation point.
                print(
                    f"  backing off {delay:.0f}s (attempt {attempt + 1}/{self.max_retries}, "
                    f"key {key_index + 1}/{len(self._api_keys)}, quota={_quota_id(exc)}): "
                    f"{str(exc)[:100]}",
                    flush=True,
                )
                time.sleep(delay)
                attempt += 1


def _quota_id(exc: Exception) -> str:
    """The server's name for the quota that was hit, e.g.
    EmbedContentRequestsPerMinutePerUserPerProjectPerModel-FreeTier."""
    match = re.search(r"'quotaId':\s*'([^']*)'", str(exc))
    return match.group(1) if match else "unknown"


def _estimate_tokens(batch: list[str]) -> int:
    return max(1, int(sum(len(text) for text in batch) / _CHARS_PER_TOKEN))


def _is_quota_error(exc: Exception) -> bool:
    return getattr(exc, "code", None) == 429 or getattr(exc, "status_code", None) == 429


def _should_retry(exc: Exception) -> bool:
    """Retryable only on a genuine status code.

    Deliberately not a substring search over the message: "input token count
    1500 exceeds..." on a permanent 400 contains "500", and treating that as
    retryable makes _embed_batch bisect and re-backoff its way through tens of
    minutes before surfacing an error it could have raised immediately.
    """
    retryable = {429, 500, 502, 503, 504}
    if getattr(exc, "status_code", None) in retryable:
        return True
    if getattr(exc, "code", None) in retryable:
        return True
    # google-genai stringifies as "429 RESOURCE_EXHAUSTED. {...}" -- anchored to
    # the front so only the status position matches, never the message body.
    return bool(re.match(r"\s*(429|500|502|503|504)\b", str(exc)))


def _retry_delay_seconds(exc: Exception, attempt: int) -> float:
    text = str(exc)
    match = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", text)
    if match:
        return min(float(match.group(1)) + 2.0, 90.0)
    return min(2**attempt, 30)
