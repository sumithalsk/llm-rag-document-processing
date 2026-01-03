from __future__ import annotations

from abc import ABC, abstractmethod


class LLMClient(ABC):
    @abstractmethod
    def answer(self, *, question: str, context: str) -> str:
        raise NotImplementedError


class OpenAIChatClient(LLMClient):
    def __init__(self, *, api_key: str, model: str):
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self._model = model

    def answer(self, *, question: str, context: str) -> str:
        system = (
            "You are a helpful assistant. Answer the user's question using ONLY the provided context. "
            "If the answer is not in the context, say you don't know. Keep the answer concise."
        )
        user = (
            "CONTEXT:\n"
            f"{context}\n\n"
            "QUESTION:\n"
            f"{question}\n\n"
            "INSTRUCTIONS:\n"
            "- Use the context explicitly.\n"
            "- If uncertain, say you don't know.\n"
        )

        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
        )
        return (resp.choices[0].message.content or "").strip()


class FakeLLM(LLMClient):
    def answer(self, *, question: str, context: str) -> str:
        # Deterministic behavior for tests
        return f"ANSWER: {question}\nCONTEXT_SNIPPET: {context[:200]}"
