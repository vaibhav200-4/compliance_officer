from __future__ import annotations

import threading
import random
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMEndpoint:
    """
    One callable LLM endpoint: a specific (provider, key, model).

    Different providers need different base_url/model, so a plain
    key string isn't enough once you mix providers -- this bundles
    everything one outbound request needs.
    """

    provider: str      # e.g. "groq", "gemini", "nvidia"
    base_url: str       # full chat-completions URL
    api_key: str
    model: str


class LLMEndpointPool:
    """
    Thread-safe round-robin pool of LLM endpoints, possibly
    spanning multiple providers.

    Why this exists:
        Concurrent workers reserve capacity by provider and rotate keys
        within each provider. Provider quotas and cooldowns govern eligibility.

    Usage:
        pool = LLMEndpointPool([endpoint_a, endpoint_b, ...])
        endpoint = pool.next_endpoint()
    """

    def __init__(self, endpoints: list[LLMEndpoint], limits=None, wait_seconds=10) -> None:

        if not endpoints:
            raise ValueError(
                "LLMEndpointPool requires at least one endpoint."
            )

        # A duplicate endpoint does not add useful capacity and would skew
        # round-robin selection.  Keys are only meaningful within a provider,
        # so preserve the first occurrence of each provider/key combination.
        self._endpoints = []
        seen: set[tuple[str, str]] = set()
        for endpoint in endpoints:
            key = endpoint.api_key.strip()
            identity = (endpoint.provider, key)
            if not key or identity in seen:
                continue
            seen.add(identity)
            self._endpoints.append(
                LLMEndpoint(
                    provider=endpoint.provider,
                    base_url=endpoint.base_url,
                    api_key=key,
                    model=endpoint.model,
                )
            )

        if not self._endpoints:
            raise ValueError(
                "LLMEndpointPool requires at least one non-empty endpoint."
            )

        self._index = 0
        self._lock = threading.Lock()
        self._cooldown_until: dict[tuple[str, str], float] = {}
        self._consecutive_failures: dict[tuple[str, str], int] = {}

        self._provider_order = list(self.endpoints_by_provider())
        self._provider_cursor = 0
        self._key_cursor = dict.fromkeys(self._provider_order, 0)
        self._limits = limits or {}
        self._wait_seconds = wait_seconds
        self._condition = threading.Condition(self._lock)
        self._active = dict.fromkeys(self._provider_order, 0)
        self._window = {provider: deque() for provider in self._provider_order}
        self._metrics = {
            provider: dict(requests=0, successes=0, failures=0, input_tokens=0,
                           output_tokens=0, usage_responses=0, latency_seconds=0.0)
            for provider in self._provider_order
        }

    def limits(self, provider):
        defaults = {"concurrency": 2, "rpm": 12, "tpm": 60000, "input": 12000, "output": 3072}
        return {**defaults, **self._limits.get(provider, {})}

    def token_budget(self):
        limits = [self.limits(provider) for provider in self._provider_order]
        return min(limit["input"] for limit in limits), min(limit["output"] for limit in limits)

    def metrics(self):
        with self._lock:
            return {provider: counters.copy() for provider, counters in self._metrics.items()}

    @contextmanager
    def reserve(self, excluded, input_tokens, output_tokens, *, on_unavailable=None, claim=None):
        """Reserve a request by provider, then rotate keys within that provider."""
        deadline = time.monotonic() + self._wait_seconds
        endpoint = None
        reason = 'no_eligible_provider'
        with self._condition:
            while endpoint is None:
                now = time.monotonic()
                wall = time.time()
                eligible = False
                ready_key = False
                within_limits = False
                unexcluded = False
                for offset in range(len(self._provider_order)):
                    index = (self._provider_cursor + offset) % len(self._provider_order)
                    provider = self._provider_order[index]
                    if provider in excluded:
                        continue
                    unexcluded = True
                    limit = self.limits(provider)
                    tokens = input_tokens + output_tokens
                    if input_tokens > limit["input"] or output_tokens > limit["output"] or tokens > limit["tpm"]:
                        continue
                    eligible = True
                    keys = [item for item in self._endpoints if item.provider == provider]
                    available = [
                        item for item in keys
                        if wall >= self._cooldown_until.get((provider, item.api_key), 0)
                    ]
                    if not available:
                        continue
                    ready_key = True
                    window = self._window[provider]
                    while window and window[0][0] <= now - 60:
                        window.popleft()
                    if (self._active[provider] >= limit["concurrency"] or len(window) >= limit["rpm"]
                            or sum(amount for _, amount in window) + tokens > limit["tpm"]):
                        continue
                    within_limits = True
                    for key_offset in range(len(keys)):
                        key_index = (self._key_cursor[provider] + key_offset) % len(keys)
                        candidate = keys[key_index]
                        if wall >= self._cooldown_until.get((provider, candidate.api_key), 0):
                            endpoint = candidate
                            self._key_cursor[provider] = (key_index + 1) % len(keys)
                            break
                    if endpoint is not None:
                        if claim is not None and not claim():
                            endpoint = None
                            reason = "request_budget_exhausted"
                            break
                        self._provider_cursor = (index + 1) % len(self._provider_order)
                        self._active[provider] += 1
                        window.append((now, tokens))
                        self._metrics[provider]["requests"] += 1
                        break
                if endpoint is not None or reason == "request_budget_exhausted":
                    break
                if unexcluded and not eligible:
                    reason = "request_exceeds_provider_token_limits"
                elif eligible and not ready_key:
                    reason = "all_eligible_endpoints_in_cooldown"
                elif ready_key and not within_limits:
                    reason = "provider_capacity_wait_expired"
                if not eligible or not ready_key or now >= deadline:
                    break
                if endpoint is None:
                    self._condition.wait(min(deadline - now, 0.25))
        if endpoint is None:
            if on_unavailable is not None:
                on_unavailable(reason)
            yield None
            return
        started = time.monotonic()
        successful = False
        try:
            yield endpoint
            successful = True
        finally:
            with self._condition:
                provider = endpoint.provider
                self._active[provider] -= 1
                metrics = self._metrics[provider]
                metrics["successes" if successful else "failures"] += 1
                metrics["latency_seconds"] += time.monotonic() - started
                self._condition.notify_all()

    def record_usage(self, provider, usage):
        with self._lock:
            self._metrics[provider]["input_tokens"] += usage.get("prompt_tokens") or 0
            self._metrics[provider]["output_tokens"] += usage.get("completion_tokens") or 0
            self._metrics[provider]["usage_responses"] += 1

    def mark_cooldown(
        self,
        endpoint: LLMEndpoint,
        duration_seconds: float = 15.0,
    ) -> None:
        """
        Temporarily put an endpoint into cooldown (e.g. after a 429 rate limit or repeated 5xx).
        Thread-safe.
        """
        import time

        identity = (endpoint.provider, endpoint.api_key.strip())
        with self._lock:
            self._cooldown_until[identity] = max(
                self._cooldown_until.get(identity, 0) if duration_seconds else 0,
                time.time() + duration_seconds,
            )

    def record_failure(
        self,
        endpoint: LLMEndpoint,
        is_5xx: bool = False,
    ) -> None:
        """
        Apply jittered cooldown after repeated connection failures or a server failure.
        """
        identity = (endpoint.provider, endpoint.api_key.strip())
        with self._lock:
            count = self._consecutive_failures.get(identity, 0) + 1
            self._consecutive_failures[identity] = count
            if is_5xx or count >= 2:
                delay = min(60.0, 8.0 * 2 ** min(count - 1, 3)) * random.uniform(0.8, 1.0)
                self._cooldown_until[identity] = max(
                    self._cooldown_until.get(identity, 0), time.time() + delay,
                )

    def record_success(self, endpoint: LLMEndpoint) -> None:
        """Clear consecutive failure counter on success."""
        identity = (endpoint.provider, endpoint.api_key.strip())
        with self._lock:
            self._consecutive_failures[identity] = 0

    def next_endpoint(self) -> LLMEndpoint:
        """
        Return the next available endpoint in round-robin order, skipping endpoints in cooldown.
        If all endpoints are in cooldown, returns the one that expires earliest.
        Thread-safe.
        """
        import time

        now = time.time()

        with self._lock:
            n = len(self._endpoints)
            # 1. Try to find the next endpoint not in cooldown
            for offset in range(n):
                idx = (self._index + offset) % n
                ep = self._endpoints[idx]
                identity = (ep.provider, ep.api_key.strip())
                cooldown_time = self._cooldown_until.get(identity, 0.0)
                if now >= cooldown_time:
                    self._index = (idx + 1) % n
                    return ep

            # 2. If all endpoints are in cooldown, pick the one with earliest expiration
            best_ep = min(
                self._endpoints,
                key=lambda ep: self._cooldown_until.get((ep.provider, ep.api_key.strip()), 0.0),
            )
            # Advance index past best_ep
            best_idx = self._endpoints.index(best_ep)
            self._index = (best_idx + 1) % n
            return best_ep

    def endpoints_by_provider(self) -> dict[str, list[LLMEndpoint]]:
        """Group configured endpoints by provider name."""
        result: dict[str, list[LLMEndpoint]] = {}
        for ep in self._endpoints:
            result.setdefault(ep.provider, []).append(ep)
        return result

    def next_endpoint_for_provider(self, provider_name: str) -> LLMEndpoint | None:
        """
        Return next available endpoint for a specific provider, skipping endpoints in cooldown.
        """
        import time
        now = time.time()
        with self._lock:
            prov_eps = [ep for ep in self._endpoints if ep.provider == provider_name]
            if not prov_eps:
                return None
            for ep in prov_eps:
                identity = (ep.provider, ep.api_key.strip())
                cooldown_time = self._cooldown_until.get(identity, 0.0)
                if now >= cooldown_time:
                    return ep
            return min(
                prov_eps,
                key=lambda ep: self._cooldown_until.get((ep.provider, ep.api_key.strip()), 0.0),
            )

    @property
    def size(self) -> int:
        return len(self._endpoints)

    def providers(self) -> set[str]:
        return {endpoint.provider for endpoint in self._endpoints}

    @staticmethod
    def mask(key: str) -> str:
        """Last 4 characters only, for safe logging."""

        if len(key) <= 4:
            return "****"

        return f"...{key[-4:]}"

    # ============================================================
    # ENV-BASED CONSTRUCTION
    # ============================================================

    @classmethod
    def from_env(cls) -> "LLMEndpointPool":
        """Build the configured Groq, Gemini, and NVIDIA provider pool."""
        from app.core.config import get_settings

        settings = get_settings()
        selected = settings.LLM_PROVIDER
        providers = (
            ("groq", settings.GROQ_API_KEYS or settings.GROQ_API_KEY, settings.GROQ_MODEL,
             "https://api.groq.com/openai/v1/chat/completions"),
            ("gemini", settings.GEMINI_API_KEY, settings.GEMINI_MODEL,
             "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"),
            ("nvidia", settings.NVIDIA_NIM_API_KEYS, settings.NVIDIA_NIM_MODEL,
             settings.NVIDIA_NIM_BASE_URL),
        )
        endpoints = [
            LLMEndpoint(provider, url, key, model)
            for provider, keys, model, url in providers
            if selected in ("", "auto", provider) and model
            for key in keys.split(",")
            if key.strip()
        ]
        if not endpoints:
            raise ValueError("No LLM provider has both a configured key and model.")
        return cls(endpoints, settings.LLM_PROVIDER_LIMITS, settings.LLM_SLOT_WAIT_SECONDS)
