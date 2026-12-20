"""Multi-model AI chat backend: core logic (stdlib only in mock mode)."""
from __future__ import annotations

import asyncio
import csv
import math
import os
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone

MAX_TURNS = 5                 # a turn = one user message + one assistant reply
MAX_PROMPT_CHARS = 2000
# HYPOTHETICAL EXAMPLE PRICES (USD per 1M tokens). Not real provider prices.
EXAMPLE_PRICE_PER_1M = {"input": 1.00, "output": 2.00}


# ---------- errors ----------
class ChatError(Exception):
    """Base class for all expected errors."""

class ValidationError(ChatError):
    """Bad user input, unknown provider or unknown tool."""

class ConfigError(ChatError):
    """Missing local configuration (e.g. API key). Raised before any network call."""

class ProviderError(ChatError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status

class StreamInterrupted(ChatError):
    pass


# ---------- validation ----------
def validate_prompt(text):
    if not isinstance(text, str) or not text.strip():
        raise ValidationError("Prompt is empty.")
    if len(text) > MAX_PROMPT_CHARS:
        raise ValidationError(f"Prompt too long ({len(text)} > {MAX_PROMPT_CHARS} characters).")
    return text.strip()


# ---------- conversation (each object owns its own list) ----------
class Conversation:
    def __init__(self):
        self.messages: list[dict] = []

    def add_turn(self, user_text, assistant_text):
        self.messages.append({"role": "user", "content": user_text})
        self.messages.append({"role": "assistant", "content": assistant_text})
        del self.messages[:-2 * MAX_TURNS]       # keep only the last 5 turns

    def with_pending(self, user_text):
        return self.messages + [{"role": "user", "content": user_text}]

    @property
    def turns(self):
        return len(self.messages) // 2


# ---------- providers ----------
class Provider:
    name = "base"
    mode = "mock"
    def generate(self, messages) -> str:
        raise NotImplementedError


class MockProvider(Provider):
    name, mode = "mock", "mock"
    def generate(self, messages):
        last = messages[-1]["content"]
        if "simulate-failure" in last:
            raise ProviderError("Simulated provider outage", status=503)
        return f"[mock] You said: {last[:80]}"


def _require(env, var):
    value = env.get(var, "").strip()
    if not value:
        raise ConfigError(f"{var} is not set. Export it in your shell or .env (never in source).")
    return value


def _wrap_sdk_error(exc):
    return ProviderError(f"{type(exc).__name__}: {exc}", status=getattr(exc, "status_code", None))


class OpenAIProvider(Provider):
    name, mode = "openai", "live"
    def __init__(self, env):
        self.key = _require(env, "OPENAI_API_KEY")
        self.model = _require(env, "OPENAI_MODEL")   # pick from your account docs
    def generate(self, messages):
        from openai import OpenAI                     # lazy import
        try:
            r = OpenAI(api_key=self.key).chat.completions.create(
                model=self.model, messages=messages, max_tokens=100)
            return r.choices[0].message.content or ""
        except Exception as exc:
            raise _wrap_sdk_error(exc) from exc


class GeminiProvider(Provider):
    name, mode = "gemini", "live"
    def __init__(self, env):
        self.key = _require(env, "GEMINI_API_KEY")
        self.model = _require(env, "GEMINI_MODEL")   # pick from your account docs
    def generate(self, messages):
        from google import genai                      # lazy import
        contents = [{"role": "model" if m["role"] == "assistant" else "user",
                     "parts": [{"text": m["content"]}]} for m in messages]
        try:
            client = genai.Client(api_key=self.key)
            return client.models.generate_content(model=self.model, contents=contents).text or ""
        except Exception as exc:
            raise _wrap_sdk_error(exc) from exc


PROVIDERS = {"mock": lambda env: MockProvider(),
             "openai": OpenAIProvider,
             "gemini": GeminiProvider}

def get_provider(name, env=None):
    """Explicit selector: unknown names are rejected, never silently replaced."""
    env = os.environ if env is None else env
    key = (name or "").strip().lower()
    if key not in PROVIDERS:
        raise ValidationError(f"Unknown provider '{name}'. Choose one of: {', '.join(sorted(PROVIDERS))}.")
    return PROVIDERS[key](env)


# ---------- normalized result ----------
@dataclass
class Result:
    provider: str
    mode: str
    status: str            # ok | rejected | error
    text: str = ""
    error: str = ""
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    est_cost_usd: float = 0.0


def estimate_usage(prompt_text, reply_text):
    """Rough estimate: ~4 characters per token. Prices are EXAMPLES only."""
    i = math.ceil(len(prompt_text) / 4)
    o = math.ceil(len(reply_text) / 4)
    cost = (i * EXAMPLE_PRICE_PER_1M["input"] + o * EXAMPLE_PRICE_PER_1M["output"]) / 1_000_000
    return i, o, cost


def send_message(provider, conversation, prompt):
    """Never raises for expected errors; always returns a normalized Result."""
    try:
        clean = validate_prompt(prompt)
    except ValidationError as exc:
        return Result(provider.name, provider.mode, "rejected", error=str(exc))
    start = time.perf_counter()
    try:
        reply = provider.generate(conversation.with_pending(clean))
    except ProviderError as exc:
        ms = (time.perf_counter() - start) * 1000
        action = classify_http_error(exc.status)["action"] if exc.status else "show_error"
        return Result(provider.name, provider.mode, "error",
                      error=f"{exc} (status={exc.status}, action={action})", latency_ms=ms)
    ms = (time.perf_counter() - start) * 1000
    conversation.add_turn(clean, reply)
    i, o, cost = estimate_usage(clean, reply)
    return Result(provider.name, provider.mode, "ok", text=reply,
                  latency_ms=ms, input_tokens=i, output_tokens=o, est_cost_usd=cost)


# ---------- report (mode, latency, status only: no key, no prompt) ----------
def append_report(path, result):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp_utc", "provider", "mode", "latency_ms", "status"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    result.provider, result.mode, f"{result.latency_ms:.1f}", result.status])


# ---------- streaming ----------
async def mock_stream(chunks, fail_after=None):
    for i, chunk in enumerate(chunks):
        if fail_after is not None and i >= fail_after:
            raise StreamInterrupted("Stream interrupted")
        await asyncio.sleep(0)
        yield chunk

async def collect_stream(stream):
    parts = []
    try:
        async for chunk in stream:
            parts.append(chunk)
    except StreamInterrupted:
        return "".join(parts), "interrupted"
    return "".join(parts), "complete"


# ---------- tool calls ----------
TOOLS = {"add": lambda a, b: a + b, "echo": lambda text: text}

def dispatch_tool_call(call):
    if not isinstance(call, dict) or call.get("name") not in TOOLS:
        name = call.get("name") if isinstance(call, dict) else call
        raise ValidationError(f"Unknown tool: {name!r}")
    args = call.get("arguments", {})
    if not isinstance(args, dict):
        raise ValidationError("Tool arguments must be an object.")
    try:
        return TOOLS[call["name"]](**args)
    except TypeError as exc:
        raise ValidationError(f"Bad tool arguments: {exc}") from exc


# ---------- error classification ----------
def classify_http_error(status):
    table = {
        401: {"action": "fix_configuration", "retry": False,
              "message": "Authentication failed: check the API key. Do not retry."},
        429: {"action": "retry_with_backoff", "retry": True,
              "message": "Rate limited: wait and retry with backoff."},
        503: {"action": "show_temporary_failure", "retry": True,
              "message": "Provider temporarily unavailable: retry a few times, then show a temporary failure."},
    }
    return table.get(status, {"action": "show_error", "retry": False,
                              "message": f"Unexpected error (status {status})."})
