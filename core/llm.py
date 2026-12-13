"""Client gọi LLM qua OpenRouter (API tương thích OpenAI), có đếm lượt gọi và token."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1017"


@dataclass
class LLMStats:
    calls: int = 0
    failures: int = 0
    retries: int = 0              # số lần tự sửa (self-correction) khi JSON sai schema
    prompt_tokens: int = 0
    completion_tokens: int = 0
    rate_limited: int = 0         # số lần bị giới hạn tốc độ (429) và đã chờ gọi lại
    seconds: float = 0.0
    log: list = field(default_factory=list)


class LLMClient:
    def __init__(self, api_key: str | None = None, model: str | None = None, timeout: int = 90, max_retries: int = 2):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        self.model = model or os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)
        self.timeout = timeout
        self.max_retries = max_retries
        self.stats = LLMStats()

    @property
    def enabled(self) -> bool:
        # "cầu dao": đã bị giới hạn tốc độ tới mức hết lượt thử lại → các bước sau dùng luật, không chờ thêm
        return bool(self.api_key) and not self.tripped

    tripped: bool = False

    def chat(self, system: str, user: str, temperature: float = 0.1, json_mode: bool = False) -> str:
        return self.chat_messages([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                  temperature=temperature, json_mode=json_mode)

    def chat_messages(self, messages: list[dict], temperature: float = 0.1, json_mode: bool = False) -> str:
        """Gọi với cả lịch sử hội thoại — dùng cho vòng lặp agent (mỗi bước thêm kết quả công cụ vào lịch sử)."""
        if not self.enabled:
            raise RuntimeError("Chưa có OPENROUTER_API_KEY")
        body = {"model": self.model, "temperature": temperature, "messages": messages}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        t0 = time.time()
        self.stats.calls += 1
        data = None
        try:
            for attempt in range(self.max_retries + 1):
                r = requests.post(OPENROUTER_URL, timeout=self.timeout,
                                  headers={"Authorization": f"Bearer {self.api_key}",
                                           "HTTP-Referer": "https://github.com/mfi-o2o-demo",
                                           "X-Title": "MFI-O2O Thesis Demo"},
                                  json=body)
                # 429 (giới hạn tốc độ) hoặc 5xx: chờ rồi gọi lại, tăng dần thời gian chờ
                if (r.status_code == 429 or r.status_code >= 500) and attempt < self.max_retries:
                    self.stats.rate_limited += 1
                    wait = r.headers.get("Retry-After")
                    time.sleep(min(float(wait), 8) if wait and wait.replace(".", "").isdigit() else 2.0 * (2 ** attempt))
                    continue
                r.raise_for_status()
                data = r.json()
                break
        except Exception as e:  # noqa: BLE001
            self.stats.failures += 1
            self.stats.log.append({"ok": False, "error": str(e)[:300]})
            if "429" in str(e):
                self.tripped = True
            raise
        finally:
            self.stats.seconds += time.time() - t0
        usage = data.get("usage") or {}
        self.stats.prompt_tokens += usage.get("prompt_tokens", 0)
        self.stats.completion_tokens += usage.get("completion_tokens", 0)
        text = data["choices"][0]["message"]["content"] or ""
        self.stats.log.append({"ok": True, "chars": len(text)})
        return text

    def chat_json(self, system: str, user: str) -> dict | list:
        text = self.chat(system, user, json_mode=True)
        return parse_json(text)


def parse_json(text: str):
    """Lấy JSON từ câu trả lời (chịu được ```json ... ``` và chữ thừa)."""
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
        if start < 0:
            raise
        end = max(text.rfind("}"), text.rfind("]"))
        return json.loads(text[start:end + 1])
