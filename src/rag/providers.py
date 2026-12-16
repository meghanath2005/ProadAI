"""Configurable local Ollama and Gemini structured-generation providers."""

import os

import httpx


class Generator:
    def __init__(self, provider: str):
        self.provider = provider
        self.model = (os.environ.get("OLLAMA_MODEL", "qwen3.5:4b") if provider == "ollama" else
                      os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"))

    def generate(self, system: str, prompt: str, schema: dict) -> str:
        if self.provider == "ollama":
            base = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
            response = httpx.post(f"{base}/api/chat", timeout=90, json={
                "model": self.model, "stream": False, "format": schema, "think": False,
                "keep_alive": os.environ.get("OLLAMA_KEEP_ALIVE", "0"),
                "options": {"temperature": 0.1, "num_ctx": 8192, "num_predict": 1400},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            })
            response.raise_for_status()
            return response.json()["message"]["content"]
        if self.provider == "gemini":
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                raise ValueError("GEMINI_API_KEY is missing.")
            response = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
                timeout=60, headers={"x-goog-api-key": key}, json={
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json",
                                         "responseJsonSchema": schema, "maxOutputTokens": 2300},
                },
            )
            response.raise_for_status()
            return "".join(part.get("text", "") for part in response.json()["candidates"][0]["content"]["parts"])
        raise ValueError(f"Unsupported generation provider: {self.provider}")
