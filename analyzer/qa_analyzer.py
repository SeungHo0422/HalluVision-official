import csv
from typing import Dict, List, Any
from sklearn.metrics import precision_score, recall_score, f1_score
from collections import defaultdict


class QAAnalyzer:

    def __init__(self):
        self.labels = ["Malware", "System", "Indicator", "Vulnerability", "Organization"]

    def preprocess_qa_data(self, qa_data: List[Dict[str, Any]]) -> Dict[int, List[str]]:
        processed_qa = {}

        for item in qa_data:
            if "id" in item and "qa_text" in item:
                doc_id = item["id"]
                qa_text = item["qa_text"]

                items = qa_text.strip("{} ").split(',')
                items = [item.strip() for item in items if item.strip()]

                while len(items) < len(self.labels):
                    items.append("no answer")

                processed_qa[doc_id] = items[:len(self.labels)]

        return processed_qa

    def evaluate_qa_vs_ner(
        self,
        processed_qa: Dict[int, List[str]],
        original_ner_dict: Dict[str, Dict[str, List[str]]],
        swap_indicator_vulnerability: bool = True
    ) -> Dict[str, Any]:
        y_true = defaultdict(list)
        y_pred = defaultdict(list)
        failed_predictions = []

        for id_, pred_entities in processed_qa.items():
            ner_entry = original_ner_dict.get(str(id_))
            if not ner_entry:
                continue

            try:
                for idx, label in enumerate(self.labels):
                    if swap_indicator_vulnerability:
                        if idx == 2:
                            pred = pred_entities[3] if len(pred_entities) > 3 else "no answer"
                        elif idx == 3:
                            pred = pred_entities[2] if len(pred_entities) > 2 else "no answer"
                        else:
                            pred = pred_entities[idx] if len(pred_entities) > idx else "no answer"
                    else:
                        pred = pred_entities[idx] if len(pred_entities) > idx else "no answer"

                    gold_entities = set(map(str.lower, ner_entry.get(label, [])))

                    pred_set = set() if pred.lower() == "no answer" else {pred.lower()}

                    match = bool(pred_set & gold_entities)

                    y_true[label].append(1 if match else 0)
                    y_pred[label].append(1 if pred_set else 0)

                    if not match and gold_entities:
                        failed_predictions.append({
                            "id": id_,
                            "label": label,
                            "prediction": pred,
                            "gold_entities": list(gold_entities),
                            "match": match
                        })

            except Exception as e:
                print(f"Error processing document {id_}: {e}")
                continue

        return {
            'y_true': y_true,
            'y_pred': y_pred,
            'failed_predictions': failed_predictions
        }

    def calculate_metrics(self, evaluation_results: Dict[str, Any]) -> Dict[str, Any]:
        y_true = evaluation_results['y_true']
        y_pred = evaluation_results['y_pred']

        metrics = {
            'label_metrics': {},
            'overall_metrics': {}
        }

        all_precisions = []
        all_recalls = []
        all_f1s = []

        for label in self.labels:
            if label in y_true and y_true[label]:
                precision = precision_score(y_true[label], y_pred[label], zero_division=0)
                recall = recall_score(y_true[label], y_pred[label], zero_division=0)
                f1 = f1_score(y_true[label], y_pred[label], zero_division=0)

                metrics['label_metrics'][label] = {
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'total_samples': len(y_true[label])
                }

                all_precisions.append(precision)
                all_recalls.append(recall)
                all_f1s.append(f1)

        if all_precisions:
            metrics['overall_metrics'] = {
                'avg_precision': sum(all_precisions) / len(all_precisions),
                'avg_recall': sum(all_recalls) / len(all_recalls),
                'avg_f1': sum(all_f1s) / len(all_f1s)
            }

        return metrics

    def print_evaluation_results(
        self,
        metrics: Dict[str, Any],
        total_original: int,
        total_qa: int
    ):
        print("=== QA Evaluation Results ===")
        print(f"Original Articles: {total_original}")
        print(f"LLM QA Articles: {total_qa}")

        for label in self.labels:
            if label in metrics['label_metrics']:
                m = metrics['label_metrics'][label]
                print(f"{label:15s} | Precision: {m['precision']:.4f} | "
                      f"Recall: {m['recall']:.4f} | F1: {m['f1']:.4f} | "
                      f"N: {m['total_samples']}")

        if metrics['overall_metrics']:
            om = metrics['overall_metrics']
            print(f"\n{'Average':15s} | Precision: {om['avg_precision']:.4f} | "
                  f"Recall: {om['avg_recall']:.4f} | F1: {om['avg_f1']:.4f}")

    def save_failed_predictions(
        self,
        failed_predictions: List[Dict[str, Any]],
        output_path: str
    ):
        try:
            with open(output_path, "w", newline='', encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["id", "label", "prediction", "gold_entities", "match"])

                for failure in failed_predictions:
                    writer.writerow([
                        failure["id"],
                        failure["label"],
                        failure["prediction"],
                        '; '.join(failure["gold_entities"]),
                        failure["match"]
                    ])

            print(f"Failed predictions saved to: {output_path}")

        except Exception as e:
            print(f"Error saving failed predictions: {e}")

    def analyze_failure_patterns(
        self,
        failed_predictions: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        failure_analysis = {
            'label_failure_counts': defaultdict(int),
            'common_failures': defaultdict(list),
            'total_failures': len(failed_predictions)
        }

        for failure in failed_predictions:
            label = failure['label']
            prediction = failure['prediction']

            failure_analysis['label_failure_counts'][label] += 1
            failure_analysis['common_failures'][label].append(prediction)

        for label in failure_analysis['common_failures']:
            predictions = failure_analysis['common_failures'][label]
            pred_counts = defaultdict(int)

            for pred in predictions:
                pred_counts[pred] += 1

            sorted_failures = sorted(pred_counts.items(), key=lambda x: x[1], reverse=True)
            failure_analysis['common_failures'][label] = sorted_failures[:5]

        return failure_analysis

    def run_full_evaluation(
        self,
        original_data: Dict[str, Any],
        qa_data: List[Dict[str, Any]],
        model_name: str = "model",
        save_failures: bool = True,
        output_dir: str = "output"
    ) -> Dict[str, Any]:
        processed_qa = self.preprocess_qa_data(qa_data)

        evaluation_results = self.evaluate_qa_vs_ner(processed_qa, original_data)

        metrics = self.calculate_metrics(evaluation_results)

        self.print_evaluation_results(metrics, len(original_data), len(qa_data))

        if save_failures and evaluation_results['failed_predictions']:
            failure_path = f"{output_dir}/failed_cases_{model_name.lower().replace('-', '_')}.csv"
            self.save_failed_predictions(evaluation_results['failed_predictions'], failure_path)

        failure_analysis = self.analyze_failure_patterns(evaluation_results['failed_predictions'])

        return {
            'metrics': metrics,
            'evaluation_results': evaluation_results,
            'failure_analysis': failure_analysis,
            'model_name': model_name
        }
