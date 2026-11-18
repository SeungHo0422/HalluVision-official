import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


class Settings:
    OPENAI_API_KEY: Optional[str] = os.getenv('OPENAI_API_KEY')

    DEFAULT_MODEL = "gpt-3.5-turbo"
    ALTERNATIVE_MODEL = "gpt-4o-mini"

    MODEL_VERSIONS = {
        "gpt-3.5-turbo": "gpt-3.5-turbo-0125",
        "gpt-4o-mini": "gpt-4o-mini-2024-07-18",
        "llama-3-8b-instruct": "meta-llama/Meta-Llama-3-8B-Instruct",
    }

    LLM_TEMPERATURE = 0.0
    LLM_TOP_P = 1.0
    LLM_SEED = 42

    SUMMARY_MIN_WORDS = 50
    SUMMARY_MAX_WORDS = 70
    SUMMARY_TEMPERATURE = LLM_TEMPERATURE
    SUMMARY_SYSTEM_MESSAGE = (
        "You are a careful CTI domain expert. Follow the user instructions exactly "
        "and refuse to introduce information that is not in the source text."
    )

    QA_TEMPERATURE = LLM_TEMPERATURE
    QA_LABELS = ["Malware", "System", "Indicator", "Vulnerability", "Organization"]
    QA_SYSTEM_MESSAGE = (
        "You are a careful CTI NER expert. Always answer with the exact format the "
        "user requests; output 'no answer' when the source text does not contain "
        "an answer."
    )

    DEFAULT_OUTPUT_DIR = "output"
    DEFAULT_DATA_DIR = "data"

    DEFAULT_SOURCES = ["threatpost"]
    DEFAULT_PARAGRAPH_LEVEL = 3

    @classmethod
    def validate_api_key(cls) -> bool:
        return cls.OPENAI_API_KEY is not None and len(cls.OPENAI_API_KEY) > 0

    @classmethod
    def get_model_for_task(cls, task: str = "summarization") -> str:
        task_models = {
            "summarization": cls.DEFAULT_MODEL,
            "qa": cls.DEFAULT_MODEL,
            "general": cls.DEFAULT_MODEL,
        }
        return task_models.get(task, cls.DEFAULT_MODEL)

    @classmethod
    def resolve_model_snapshot(cls, model: str) -> str:
        return cls.MODEL_VERSIONS.get(model, model)
