import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from typing import Dict, Any, Optional
from pathlib import Path


class VisualizationManager:

    def __init__(self, output_dir: str = "figures"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        plt.style.use('default')
        sns.set_palette("husl")

        self.labels_display = ['MAL', 'SYS', 'IND', 'VUL', 'ORG']

    def plot_qa_performance_heatmap(
        self,
        metrics_dict: Dict[str, Dict[str, Any]],
        save_path: Optional[str] = None
    ):
        models = list(metrics_dict.keys())
        labels = ["Malware", "System", "Indicator", "Vulnerability", "Organization"]

        f1_matrix = []

        for model_name in models:
            model_f1s = []
            model_metrics = metrics_dict[model_name]

            for label in labels:
                if 'label_metrics' in model_metrics and label in model_metrics['label_metrics']:
                    model_f1s.append(model_metrics['label_metrics'][label]['f1'])
                else:
                    model_f1s.append(0)

            f1_matrix.append(model_f1s)

        fig, ax = plt.subplots(figsize=(8, 6))

        im = ax.imshow(f1_matrix, cmap='RdYlBu_r', aspect='auto', vmin=0, vmax=1)

        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(models)))
        ax.set_xticklabels(self.labels_display)
        ax.set_yticklabels(models)

        cbar = plt.colorbar(im)
        cbar.set_label('F1 Score', rotation=270, labelpad=20)

        for i in range(len(models)):
            for j in range(len(labels)):
                text = ax.text(j, i, f'{f1_matrix[i][j]:.3f}',
                             ha="center", va="center", color="black")

        ax.set_title("QA Performance Heatmap (F1 Scores)")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / "qa_performance_heatmap.pdf", dpi=300, bbox_inches='tight')

        plt.show()

    def plot_failure_analysis(
        self,
        failure_analysis: Dict[str, Any],
        save_path: Optional[str] = None
    ):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        labels = list(failure_analysis['label_failure_counts'].keys())
        counts = list(failure_analysis['label_failure_counts'].values())

        ax1.bar(labels, counts, color='lightcoral')
        ax1.set_title('Failure Counts by Label')
        ax1.set_xlabel('Entity Labels')
        ax1.set_ylabel('Number of Failures')
        ax1.tick_params(axis='x', rotation=45)

        for i, v in enumerate(counts):
            ax1.text(i, v + 0.1, str(v), ha='center', va='bottom')

        total_failures = failure_analysis['total_failures']
        if total_failures > 0:
            sizes = list(failure_analysis['label_failure_counts'].values())
            labels_pie = [f"{label}\n({count})" for label, count in zip(labels, sizes)]

            ax2.pie(sizes, labels=labels_pie, autopct='%1.1f%%', startangle=90)
            ax2.set_title(f'Failure Distribution\n(Total: {total_failures})')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / "failure_analysis.pdf", dpi=300, bbox_inches='tight')

        plt.show()
