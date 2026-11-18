from openai import OpenAI
import os
import json
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List
import traceback

from config.settings import Settings


class GPTClient:

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = Settings.DEFAULT_MODEL,
        manifest_path: Optional[str] = None,
    ):
        self.api_key = api_key or Settings.OPENAI_API_KEY
        self.model = model
        self.snapshot_model = Settings.resolve_model_snapshot(model)
        self.client = None
        self.manifest_path = manifest_path or os.getenv(
            "LLM_RUN_MANIFEST", "pipeline_output/run_manifest.jsonl"
        )

        print(
            f"[DEBUG] GPT client init - API key set: {bool(self.api_key)}, "
            f"model: {self.model} (snapshot={self.snapshot_model})"
        )

        if not self.api_key:
            raise ValueError("OpenAI API key is required")

        self._initialize_client()

    def _initialize_client(self):
        try:
            OpenAI.api_key = self.api_key
            self.client = OpenAI(api_key=self.api_key)
        except Exception as e:
            print(f"[ERROR] Failed to initialize OpenAI client: {e}")
            raise RuntimeError(f"Failed to initialize OpenAI client: {e}")

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = Settings.LLM_TEMPERATURE,
        top_p: float = Settings.LLM_TOP_P,
        seed: Optional[int] = Settings.LLM_SEED,
        max_tokens: Optional[int] = None,
        record_manifest: bool = True,
        **kwargs,
    ) -> str:
        logical = model or self.model
        snapshot = Settings.resolve_model_snapshot(logical)

        print(
            f"[DEBUG] GPT call - model: {logical} (snapshot={snapshot}), "
            f"temperature: {temperature}, top_p: {top_p}"
        )

        api_kwargs = dict(
            model=snapshot,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        if seed is not None:
            api_kwargs["seed"] = seed
        api_kwargs.update(kwargs)

        try:
            response = self.client.chat.completions.create(**api_kwargs)
            result = response.choices[0].message.content.strip()

            if record_manifest:
                self._append_manifest(
                    messages=messages,
                    model_logical=logical,
                    model_snapshot=snapshot,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    response_id=getattr(response, "id", None),
                    system_fingerprint=getattr(response, "system_fingerprint", None),
                    usage=getattr(response, "usage", None),
                )
            return result

        except Exception as e:
            print(f"[ERROR] GPT call failed: {e}")
            traceback.print_exc()
            raise

    def _append_manifest(
        self,
        *,
        messages: List[Dict[str, str]],
        model_logical: str,
        model_snapshot: str,
        temperature: float,
        top_p: float,
        seed: Optional[int],
        response_id: Optional[str],
        system_fingerprint: Optional[str],
        usage: Any,
    ) -> None:
        try:
            Path(self.manifest_path).parent.mkdir(parents=True, exist_ok=True)
            sys_msg = next(
                (m.get("content", "") for m in messages if m.get("role") == "system"),
                "",
            )
            user_msg = "\n".join(
                m.get("content", "") for m in messages if m.get("role") == "user"
            )
            usage_dict = None
            if usage is not None:
                usage_dict = {
                    "prompt_tokens": getattr(usage, "prompt_tokens", None),
                    "completion_tokens": getattr(usage, "completion_tokens", None),
                    "total_tokens": getattr(usage, "total_tokens", None),
                }
            record = {
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "model_logical": model_logical,
                "model_snapshot": model_snapshot,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
                "system_msg_hash": hashlib.sha256(sys_msg.encode("utf-8")).hexdigest(),
                "user_msg_hash": hashlib.sha256(user_msg.encode("utf-8")).hexdigest(),
                "response_id": response_id,
                "system_fingerprint": system_fingerprint,
                "usage": usage_dict,
            }
            with open(self.manifest_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[WARN] manifest write failed: {e}")

    def simple_prompt(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0,
        **kwargs
    ) -> str:
        messages = [{"role": "user", "content": prompt}]
        return self.chat_completion(messages, model, temperature, **kwargs)
