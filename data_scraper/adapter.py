import json
from typing import List, Dict, Any, Tuple


class DataAdapter:

    def create_legacy_format(
        self,
        combined_results: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        summary_results = []
        qa_results = []

        for result in combined_results:
            if "summary_text" in result:
                summary_result = {
                    "id": result["id"],
                    "original_text": result["original_text"],
                    "summary_text": result["summary_text"]
                }
                summary_results.append(summary_result)

            if "qa_text" in result:
                qa_result = {
                    "id": result["id"],
                    "original_text": result["original_text"],
                    "qa_text": result["qa_text"]
                }
                qa_results.append(qa_result)

        return summary_results, qa_results

    def save_in_legacy_format(
        self,
        combined_results: List[Dict[str, Any]],
        base_filename: str = "gpt_results"
    ):
        summary_results, qa_results = self.create_legacy_format(combined_results)

        summary_path = f"{base_filename}_summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary_results, f, ensure_ascii=False, indent=2)

        qa_path = f"{base_filename}_qa.json"
        with open(qa_path, 'w', encoding='utf-8') as f:
            json.dump(qa_results, f, ensure_ascii=False, indent=2)

        combined_path = f"{base_filename}_combined.json"
        with open(combined_path, 'w', encoding='utf-8') as f:
            json.dump(combined_results, f, ensure_ascii=False, indent=2)

        print(f"Results saved:")
        print(f"  Summary: {summary_path}")
        print(f"  QA: {qa_path}")
        print(f"  Combined: {combined_path}")
