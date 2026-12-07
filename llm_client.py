
"""Reliable LLM client for the Tata Play Support Copilot."""

import os
import time
import warnings

import mock_llm
import requests

BASE_DELAY = 0.05
MAX_RETRIES = 3

RECOVERED_RATE_LIMITS = 0


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send a chat request, retry rate limits, and return assistant text."""

    global RECOVERED_RATE_LIMITS

    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer mock-api-key"
    }

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    live_mode = os.getenv("LLM_MODE", "mock").lower() == "live"

    if live_mode:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is not set in the environment."
            )

        headers["Authorization"] = f"Bearer {api_key}"
        post_request = requests.post
    else:
        post_request = mock_llm.post

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = post_request(
                mock_llm.URL,
                headers=headers,
                json=payload,
                timeout=30
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc

        if response.status_code == 429:
            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    "LLM request failed: rate limit exceeded after retries."
                )

            RECOVERED_RATE_LIMITS += 1
            delay = BASE_DELAY * (2 ** attempt)
            time.sleep(delay)
            continue

        if response.status_code != 200:
            try:
                error_details = response.json().get("error", {}).get(
                    "message", response.text
                )
            except (ValueError, AttributeError):
                error_details = response.text

            raise RuntimeError(
                f"LLM API error {response.status_code}: {error_details}"
            )

        try:
            result = response.json()
            choice = result["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice.get("finish_reason")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                "LLM returned an invalid response format."
            ) from exc

        if finish_reason == "length":
            warnings.warn(
                "The response was cut short because max_tokens was reached.",
                UserWarning
            )

        return content

    raise RuntimeError("LLM request failed unexpectedly.")
