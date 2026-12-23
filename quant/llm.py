"""The free model route for the reasoning agents.

Default endpoint is Pollinations' OpenAI-compatible API: no key, no card, and it
answers from anywhere. Point SWARM_BASE_URL at Groq, OpenCode or a local server
and nothing else changes. Calls are paced, retried, and every call is logged so
the run report can say exactly which agent used the model and what it cost.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional

DEFAULT_BASE_URL = "https://text.pollinations.ai/openai"
DEFAULT_MODEL = "openai"


@dataclass
class ModelStats:
    calls: int = 0
    cached: int = 0
    failures: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, prompt_tokens: int, completion_tokens: int, latency_ms: int) -> None:
        with self._lock:
            self.calls += 1
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.latency_ms += latency_ms

    def record_cache(self) -> None:
        with self._lock:
            self.cached += 1

    def fail(self) -> None:
        with self._lock:
            self.failures += 1

    def snapshot(self) -> dict:
        with self._lock:
            return {"calls": self.calls, "cached": self.cached, "failures": self.failures,
                    "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                    "total_latency_ms": self.latency_ms,
                    "avg_latency_ms": round(self.latency_ms / self.calls) if self.calls else 0}


class LLM:
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None,
                 api_key: Optional[str] = None, min_interval_s: Optional[float] = None,
                 max_retries: int = 3, timeout: int = 60):
        self._dotenv()
        self.base_url = base_url or os.environ.get("SWARM_BASE_URL", DEFAULT_BASE_URL)
        self.model = model or os.environ.get("SWARM_MODEL", DEFAULT_MODEL)
        self.api_key = api_key or os.environ.get("SWARM_API_KEY") or None
        self.min_interval_s = float(os.environ.get("SWARM_MIN_INTERVAL_S", "2.5") if min_interval_s is None else min_interval_s)
        self.max_retries = max_retries
        self.timeout = timeout
        self.stats = ModelStats()
        self.last_error = ""
        self._lock = threading.Lock()
        self._next_slot = 0.0
        # Responses are cached on disk: the free tier allows roughly one reply
        # every 15 seconds from one network, so a re-run should not pay that again.
        self.cache_path = os.environ.get("SWARM_LLM_CACHE", "runs/model-cache.json")
        self._cache = self._load_cache()

    def _load_cache(self) -> dict:
        try:
            with open(self.cache_path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except Exception:
            return {}

    def _save_cache(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
            with open(self.cache_path, "w", encoding="utf-8") as handle:
                json.dump(self._cache, handle)
        except Exception:
            pass

    @staticmethod
    def _key(messages: List[Dict[str, str]]) -> str:
        return hashlib.sha1(json.dumps(messages, sort_keys=True).encode("utf-8")).hexdigest()

    @property
    def configured(self) -> bool:
        return bool(self.base_url)

    def _pace(self) -> None:
        if self.min_interval_s <= 0:
            return
        with self._lock:
            now = time.time()
            wait = max(0.0, self._next_slot - now)
            self._next_slot = max(now, self._next_slot) + self.min_interval_s
        if wait > 0:
            time.sleep(wait)

    def _dotenv(self) -> None:
        path = os.path.join(os.getcwd(), ".env.local")
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip())
        except Exception:
            pass

    def chat(self, messages, tools=None, max_tokens: int = 400,
             temperature: float = 0.2):
        """One chat turn, returning the raw message dict so tool_calls survive."""
        payload = {"model": self.model, "messages": messages,
                   "max_tokens": max_tokens, "temperature": temperature}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {"Content-Type": "application/json", "User-Agent": "quant-swarm/1.0"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        for attempt in range(1, self.max_retries + 1):
            self._pace()
            started = time.time()
            try:
                request = urllib.request.Request(self.base_url, data=json.dumps(payload).encode(),
                                                 headers=headers, method="POST")
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                usage = body.get("usage") or {}
                self.stats.record(int(usage.get("prompt_tokens") or 0),
                                  int(usage.get("completion_tokens") or 0),
                                  int((time.time() - started) * 1000))
                return (body.get("choices") or [{}])[0].get("message") or {}
            except urllib.error.HTTPError as exc:
                self.last_error = f"HTTP {exc.code}"
                if exc.code not in (402, 408, 409, 425, 429, 500, 502, 503, 504):
                    break
            except Exception as exc:
                self.last_error = str(exc)[:160]
            time.sleep(min(2.0 * attempt, 8.0))
        self.stats.fail()
        return None

    def complete(self, messages, max_tokens: int = 300,
                 temperature: float = 0.2):
        self._dotenv()
        key = self._key(messages)
        if key in self._cache:
            self.stats.record_cache()
            return self._cache[key]
        message = self.chat(messages, max_tokens=max_tokens, temperature=temperature)
        if not message:
            return None
        text = (message.get("content") or "").strip()
        if text:
            self._cache[key] = text
            self._save_cache()
        return text or None

    def complete_json(self, messages: List[Dict[str, str]], max_tokens: int = 300) -> Optional[dict]:
        text = self.complete(messages, max_tokens=max_tokens)
        if not text:
            return None
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("```", 2)[1]
            if cleaned.lstrip().startswith("json"):
                cleaned = cleaned.lstrip()[4:]
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end == -1:
            return None
        try:
            return json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            return None
