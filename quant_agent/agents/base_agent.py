"""
Agent 基类 — 封装 DeepSeek API 调用、重试逻辑、上下文管理
"""

import time
import json
import logging
from typing import Optional, Callable
from openai import OpenAI

from config.settings import config as cfg

log = logging.getLogger(__name__)


class BaseAgent:
    """所有 Agent 的基类，提供 DeepSeek API 统一调用接口"""

    name: str = "BaseAgent"

    def __init__(self, name: str = None):
        if name:
            self.name = name
        self.client = OpenAI(
            api_key=cfg.deepseek.api_key,
            base_url=cfg.deepseek.base_url,
            timeout=cfg.deepseek.timeout,
        )
        self.model = cfg.deepseek.model
        self.retries = cfg.agent.max_retries
        self.retry_delay = cfg.agent.retry_delay
        self.conversation: list = []  # [{role, content}, ...]

    # ── 核心调用 ────────────────────────────────────────────────

    def chat(
        self,
        system_prompt: str,
        user_message: str,
        temperature: float = None,
        max_tokens: int = None,
    ) -> str:
        """
        发送消息到 DeepSeek，带重试。
        返回 AI 文本响应。
        """
        if temperature is None:
            temperature = cfg.deepseek.temperature
        if max_tokens is None:
            max_tokens = cfg.deepseek.max_tokens

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        log.debug(f"[{self.name}] → API call ({len(user_message)} chars)")

        for attempt in range(1, self.retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                content = resp.choices[0].message.content.strip()
                log.debug(f"[{self.name}] ← Response ({len(content)} chars)")
                return content

            except Exception as e:
                log.warning(f"[{self.name}] Attempt {attempt}/{self.retries} failed: {e}")
                if attempt < self.retries:
                    time.sleep(self.retry_delay * attempt)
                else:
                    raise RuntimeError(f"[{self.name}] API call failed after {self.retries} retries: {e}")

    # ── 结构化输出 ──────────────────────────────────────────────

    def chat_json(
        self,
        system_prompt: str,
        user_message: str,
        temperature: float = None,
    ) -> dict:
        """
        请求 AI 返回 JSON，自动解析。
        """
        # 加强 system prompt 要求 JSON
        json_prompt = (
            system_prompt
            + "\n\nIMPORTANT: Respond ONLY with valid JSON. No markdown, no explanations outside the JSON."
        )

        raw = self.chat(json_prompt, user_message, temperature=temperature)

        # 清理可能的 markdown 包装
        raw = raw.strip()
        if raw.startswith("```json"):
            raw = raw[7:]
        if raw.startswith("```"):
            raw = raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3]
        raw = raw.strip()

        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            log.error(f"[{self.name}] JSON parse failed: {e}\nRaw: {raw[:500]}...")
            # 尝试修复：找到第一个 { 到最后一个 }
            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    return json.loads(raw[start:end])
                except json.JSONDecodeError:
                    pass
            raise ValueError(f"[{self.name}] Could not parse JSON response")

    # ── 上下文管理 ──────────────────────────────────────────────

    def add_context(self, role: str, content: str):
        """向对话历史添加消息"""
        self.conversation.append({"role": role, "content": content})

    def clear_context(self):
        """清空对话历史"""
        self.conversation = []

    def get_context(self) -> list:
        return self.conversation

    # ── 日志辅助 ────────────────────────────────────────────────

    def log_step(self, step: str, detail: str = ""):
        log.info(f"[{self.name}] {step}" + (f": {detail}" if detail else ""))
