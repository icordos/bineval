"""LLM backend abstraction over OpenAI, Amazon Bedrock, and Ollama.

Bedrock is accessed through its OpenAI-compatible chat completions endpoint
with a Bedrock API key (bearer token), so no AWS SDK is required.

Ollama uses the native /api/chat endpoint rather than the OpenAI-compatible
one because only the native API exposes the "think" option; without it,
thinking models (e.g. the qwen3 family) can spend unbounded time reasoning on
structured judging calls and hit server-side timeouts.
"""

from __future__ import annotations

import json
import re

import httpx
from openai import OpenAI

JSON_REPAIR_PROMPT = """\
The following text was supposed to be a single valid JSON object, but it is \
malformed (for example, missing commas, quotes, or brackets). Reply with ONLY \
the corrected, valid JSON object, preserving the content exactly.

{text}
"""


class LLMClient:
    def __init__(
        self,
        backend: str,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        ollama_url: str = "http://localhost:11434",
        bedrock_region: str = "us-east-1",
        temperature: float = 0.0,
        timeout: float | None = 600.0,
        think: bool = False,
    ):
        self.backend = backend
        self.model = model
        self.temperature = temperature
        self.think = think
        if backend == "openai":
            if not api_key:
                raise ValueError(
                    "OpenAI backend requires an API key "
                    "(--openai-api-key or the OPENAI_API_KEY environment variable)"
                )
            self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        elif backend == "bedrock":
            if not api_key:
                raise ValueError(
                    "Bedrock backend requires an API key "
                    "(--bedrock-api-key or the BEDROCK_API_KEY environment variable)"
                )
            self._client = OpenAI(
                api_key=api_key,
                base_url=base_url
                or f"https://bedrock-runtime.{bedrock_region}.amazonaws.com/openai/v1",
                timeout=timeout,
            )
        elif backend == "ollama":
            self._ollama_chat_url = ollama_url.rstrip("/") + "/api/chat"
            self._http = httpx.Client(timeout=timeout)
        else:
            raise ValueError(f"Unknown backend: {backend!r}")

    def chat(self, prompt: str, system: str | None = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        if self.backend in ("openai", "bedrock"):
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
            )
            return response.choices[0].message.content or ""
        response = self._http.post(
            self._ollama_chat_url,
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                "think": self.think,
                "options": {"temperature": self.temperature},
            },
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Ollama request failed ({response.status_code}): {response.text}"
            )
        return response.json()["message"].get("content", "")

    def chat_json(self, prompt: str, system: str | None = None) -> dict:
        text = self.chat(prompt, system=system)
        try:
            return extract_json(text)
        except ValueError:
            repaired = self.chat(JSON_REPAIR_PROMPT.format(text=text))
            return extract_json(repaired)


def extract_json(text: str) -> dict:
    """Extract the first JSON object from a model response.

    Tolerates markdown code fences and <think>...</think> reasoning blocks.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in model response:\n{text}")
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[match.start() :])
            return obj
        except json.JSONDecodeError:
            continue
    raise ValueError(f"Could not parse JSON from model response:\n{text}")
