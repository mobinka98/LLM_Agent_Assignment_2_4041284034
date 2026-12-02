"""Rate-aware model client for AvalAI's Chat Completions endpoint."""

import asyncio
import os
from time import monotonic

from autogen_ext.models.openai import OpenAIChatCompletionClient
from openai import APIConnectionError, APIStatusError, RateLimitError

from contracts import ContractError


class AvalAIClient(OpenAIChatCompletionClient):
    def __init__(self, **kwargs):
        try:
            rpm = int(os.environ.get("AVALAI_REQUESTS_PER_MINUTE", "3"))
        except ValueError as exc:
            raise ContractError("AVALAI_REQUESTS_PER_MINUTE must be a positive integer.") from exc
        if rpm < 1:
            raise ContractError("AVALAI_REQUESTS_PER_MINUTE must be a positive integer.")
        super().__init__(**kwargs)
        self._interval = 61 / rpm
        self._next_request = 0.0
        self._request_lock = asyncio.Lock()

    async def create(self, messages, **kwargs):
        async with self._request_lock:
            rate_limit_retried = False
            for attempt in range(3):
                delay = self._next_request - monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                self._next_request = monotonic() + self._interval
                try:
                    return await super().create(messages, **kwargs)
                except RateLimitError as exc:
                    if attempt == 2 or rate_limit_retried or exc.code in {
                        "insufficient_quota", "billing_hard_limit_reached"
                    }:
                        raise
                    rate_limit_retried = True
                    header = exc.response.headers.get("retry-after")
                    try:
                        retry_after = float(header) if header else 61.0
                    except ValueError:
                        retry_after = 61.0
                    if retry_after > 120:
                        raise
                    self._next_request = max(self._next_request, monotonic() + max(1.0, retry_after))
                except (APIConnectionError, APIStatusError) as exc:
                    if attempt == 2 or (isinstance(exc, APIStatusError) and exc.status_code < 500):
                        raise
                    # A transient transport/server error still counts toward pacing.
                    self._next_request = max(self._next_request, monotonic() + (5 * (attempt + 1)))
