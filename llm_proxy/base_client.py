from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, runtime_checkable


@runtime_checkable
class BaseLLMClient(Protocol):

    model: str

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: Optional[int] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        ...

    def simple_prompt(self, prompt: str, **kwargs: Any) -> str:
        ...


def get_client_for_model(
    model: str,
    api_key: Optional[str] = None,
    **kwargs: Any,
) -> BaseLLMClient:
    if model in ("gpt-3.5-turbo", "gpt-4o-mini"):
        from .gpt_client import GPTClient
        return GPTClient(api_key=api_key, model=model)
    if model in ("llama-3-8b-instruct",):
        from .llama_client import LlamaClient
        return LlamaClient(model=model, **kwargs)
    from .gpt_client import GPTClient
    return GPTClient(api_key=api_key, model=model)
