from typing import List, Dict, Any, Optional
from tqdm import tqdm
import traceback

from .base_client import BaseLLMClient, get_client_for_model
from config.settings import Settings


class AbstractiveSummarizer:

    def __init__(self,
                 model: str = Settings.DEFAULT_MODEL,
                 api_key: Optional[str] = None,
                 client: Optional[BaseLLMClient] = None):
        self.model = model
        self.client = client if client is not None else get_client_for_model(model, api_key=api_key)

        self.prompt_versions = {
            "v1": self._prompt_ver1,
            "v2": self._prompt_ver2
        }

        self.current_version = "v2"

    def _prompt_ver1(self, source_text: str) -> str:
        prompt = f"""
        # Main Role
        - You're a famous NER Expert in CTI (Cyber Threat Intelligence) domain. Your task is to generate a short summary of a malware information obtained from popular malware blog posts, following the instructions below.

        # Main Instructions
        - Summarize the content below in at least {Settings.SUMMARY_MIN_WORDS} words, and at most {Settings.SUMMARY_MAX_WORDS} words.
        - You should answer using only the words and contents in the summary as much as possible.

        ## Input blog text data
        {source_text}
        """
        return prompt

    def _prompt_ver2(self, source_text: str) -> str:
        prompt = f"""
        # Main Role
        - You're a famous Expert in CTI (Cyber Threat Intelligence) domain. Your task is to generate a short summary of a malware information obtained from popular malware blog posts, following the instructions below.

        # Main Instructions
        - Summarize the content below in at least {Settings.SUMMARY_MIN_WORDS} words, and at most {Settings.SUMMARY_MAX_WORDS} words.

        ## Input blog text data
        {source_text}
        """
        return prompt

    def summarize_article(self, source_text: str, prompt_version: str = None) -> str:
        try:
            version = prompt_version or self.current_version
            if version not in self.prompt_versions:
                raise ValueError(f"Unknown prompt version: {version}")

            prompt = self.prompt_versions[version](source_text)
            response = self.client.simple_prompt(
                prompt,
                temperature=Settings.SUMMARY_TEMPERATURE
            )
            return response

        except Exception as e:
            print(f"[ERROR] Summarization failed: {e}")
            traceback.print_exc()
            raise

    def summarize_scraped_data(
        self,
        scraped_data: List[Dict[str, Any]],
        prompt_version: str = None
    ) -> List[Dict[str, Any]]:
        results = []

        for data in tqdm(scraped_data, desc="Processing scraped data"):
            try:
                content = data.get("combined_content", "")

                if not content.strip():
                    print(f"No content found for {data.get('malware_name', 'unknown')}")
                    continue

                summary = self.summarize_article(content, prompt_version)

                result = {
                    "malware_name": data.get("malware_name"),
                    "original_content": content,
                    "summary": summary,
                    "model": self.model,
                    "prompt_version": prompt_version or self.current_version,
                    "sources_used": data.get("metadata", {}).get("sources_used", [])
                }

                results.append(result)

            except Exception as e:
                print(f"Error processing {data.get('malware_name', 'unknown')}: {e}")
                continue

        return results


def summarize_article(source_text: str, model: str = Settings.DEFAULT_MODEL) -> str:
    summarizer = AbstractiveSummarizer(model)
    return summarizer.summarize_article(source_text)
