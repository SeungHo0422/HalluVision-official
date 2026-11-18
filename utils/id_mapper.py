import json
import re
from typing import Dict, List, Any, Optional
from difflib import SequenceMatcher


class IDMapper:

    def __init__(self):
        self.url_to_gt_mapping = {}
        self.gt_to_url_mapping = {}
        self.pipeline_to_gt_mapping = {}

    def extract_url_from_content(self, content: str) -> Optional[str]:
        threatpost_patterns = [
            r'https?://threatpost\.com/[^/]+/\d+/?',
            r'threatpost\.com/[^/]+/\d+/?'
        ]

        for pattern in threatpost_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            if matches:
                url = matches[0]
                if not url.startswith('http'):
                    url = 'https://' + url
                url = url.rstrip('/')
                return url

        return None

    def build_gt_url_mapping(self, ground_truth_path: str, llm_results_path: str):
        print("[INFO] Building ground-truth URL mapping...")

        with open(llm_results_path, 'r', encoding='utf-8') as f:
            llm_data = json.load(f)

        url_count = 0
        for item in llm_data:
            item_id = item.get('id')
            original_text = item.get('original_text', '')

            url = self.extract_url_from_content(original_text)
            if url:
                self.url_to_gt_mapping[url] = item_id
                self.gt_to_url_mapping[item_id] = url
                url_count += 1

        print(f"[INFO] Built {url_count} URL-to-id mappings.")

    def create_content_similarity_mapping(self, ground_truth_path: str, llm_results_path: str):
        print("[INFO] Building content-similarity mapping...")

        with open(llm_results_path, 'r', encoding='utf-8') as f:
            llm_data = json.load(f)

        self.content_to_id_mapping = {}
        self.id_to_content_mapping = {}

        for item in llm_data:
            item_id = item.get('id')
            original_text = item.get('original_text', '')

            normalized_text = self._normalize_text(original_text)
            text_signature = self._create_text_signature(normalized_text)

            self.content_to_id_mapping[text_signature] = item_id
            self.id_to_content_mapping[item_id] = normalized_text

        print(f"[INFO] Built {len(self.content_to_id_mapping)} content-similarity mappings.")

    def _normalize_text(self, text: str) -> str:
        text = re.sub(r'\s+', ' ', text.strip().lower())
        text = re.sub(r'[^\w\s]', '', text)
        return text

    def _create_text_signature(self, text: str, length: int = 100) -> str:
        return text[:length] if len(text) > length else text

    def _calculate_similarity(self, text1: str, text2: str) -> float:
        return SequenceMatcher(None, text1, text2).ratio()

    def find_best_content_match(self, new_text: str, threshold: float = 0.7) -> Optional[int]:
        if new_text.startswith("Title:"):
            lines = new_text.split('\n', 1)
            if len(lines) > 1:
                new_text = lines[1].strip()

        normalized_new = self._normalize_text(new_text)
        new_signature = self._create_text_signature(normalized_new)

        best_match_id = None
        best_similarity = 0.0

        for signature, item_id in self.content_to_id_mapping.items():
            similarity = self._calculate_similarity(new_signature, signature)
            if similarity > best_similarity and similarity >= threshold:
                best_similarity = similarity
                best_match_id = item_id

        if best_match_id is not None:
            full_text = self.id_to_content_mapping[best_match_id]
            full_similarity = self._calculate_similarity(normalized_new, full_text)

            if full_similarity >= threshold * 0.8:
                return best_match_id

        return None

    def map_pipeline_results(self, pipeline_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        mapped_results = []
        successful_mappings = 0
        failed_mappings = []

        for i, item in enumerate(pipeline_results):
            original_id = item.get('id', i)
            article_url = item.get('article_url', '')
            original_text = item.get('original_text', '')
            article_title = item.get('article_title', '')

            mapped_id = None
            mapping_method = None

            if article_url and article_url in self.url_to_gt_mapping:
                mapped_id = self.url_to_gt_mapping[article_url]
                mapping_method = "direct_url"

            elif not mapped_id:
                extracted_url = self.extract_url_from_content(original_text)
                if extracted_url and extracted_url in self.url_to_gt_mapping:
                    mapped_id = self.url_to_gt_mapping[extracted_url]
                    mapping_method = "extracted_url"

            if not mapped_id:
                content_match_id = self.find_best_content_match(original_text, threshold=0.5)
                if content_match_id is not None:
                    mapped_id = content_match_id
                    mapping_method = "content_similarity"

            if mapped_id is not None:
                mapped_item = item.copy()
                mapped_item['id'] = mapped_id
                mapped_item['original_pipeline_id'] = original_id
                mapped_item['mapping_method'] = mapping_method
                mapped_results.append(mapped_item)
                successful_mappings += 1
            else:
                failed_mappings.append({
                    'original_id': original_id,
                    'article_title': article_title,
                    'article_url': article_url,
                    'reason': 'no_matching_ground_truth'
                })

        print(f"[INFO] Mapping results:")
        print(f"  - Mapped: {successful_mappings}")
        print(f"  - Failed: {len(failed_mappings)}")

        if failed_mappings:
            print("[WARNING] Unmapped items:")
            for failure in failed_mappings[:5]:
                print(f"  - ID {failure['original_id']}: {failure['article_title'][:50]}...")

        return mapped_results

    def save_mapping_report(self, output_path: str, pipeline_results: List[Dict[str, Any]], mapped_results: List[Dict[str, Any]]):
        report = {
            "mapping_summary": {
                "total_pipeline_items": len(pipeline_results),
                "successfully_mapped": len(mapped_results),
                "failed_mappings": len(pipeline_results) - len(mapped_results),
                "mapping_rate": len(mapped_results) / len(pipeline_results) if pipeline_results else 0
            },
            "mapping_methods": {},
            "url_mappings_count": len(self.url_to_gt_mapping),
            "content_similarity_mappings_count": len(self.content_to_id_mapping)
        }

        for item in mapped_results:
            method = item.get('mapping_method', 'unknown')
            report["mapping_methods"][method] = report["mapping_methods"].get(method, 0) + 1

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print(f"[INFO] Mapping report saved: {output_path}")


def create_compatible_results(
    pipeline_results_path: str,
    ground_truth_path: str,
    existing_llm_results_path: str,
    output_path: str
) -> str:
    mapper = IDMapper()

    mapper.build_gt_url_mapping(ground_truth_path, existing_llm_results_path)
    mapper.create_content_similarity_mapping(ground_truth_path, existing_llm_results_path)

    with open(pipeline_results_path, 'r', encoding='utf-8') as f:
        pipeline_results = json.load(f)

    mapped_results = mapper.map_pipeline_results(pipeline_results)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(mapped_results, f, ensure_ascii=False, indent=2)

    report_path = output_path.replace('.json', '_mapping_report.json')
    mapper.save_mapping_report(report_path, pipeline_results, mapped_results)

    print(f"[INFO] Compatible results saved: {output_path}")
    return report_path
