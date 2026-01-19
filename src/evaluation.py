"""
Evaluation Module for Sentiment Analysis Pipeline.
Handles calculation of metrics and generation of reports.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

from src.models import Article, EvaluationMetrics, PredictionResult
from src.config import PipelineConfig, config as default_config


logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Calculates evaluation metrics for sentiment predictions."""
    
    def __init__(self, config: PipelineConfig = default_config):
        self.config = config
        self.labels = config.sentiment.labels
    
    def calculate(self, articles: List[Article]) -> EvaluationMetrics:
        """Calculate comprehensive metrics from articles with predictions."""
        # Filter articles that have both ground truth and predictions
        valid_articles = [
            a for a in articles 
            if a.has_ground_truth and a.has_prediction
        ]
        
        if not valid_articles:
            raise ValueError("No articles with both ground truth and predictions found")
        
        y_true = [self.config.sentiment.label_to_id[a.true_sentiment] for a in valid_articles]
        y_pred = [self.config.sentiment.label_to_id[a.predicted_sentiment] for a in valid_articles]
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, 
            average=None, 
            labels=list(range(len(self.labels))),
            zero_division=0
        )
        
        # Macro averages
        macro_precision = float(np.mean(precision))
        macro_recall = float(np.mean(recall))
        macro_f1 = float(np.mean(f1))
        
        # Weighted averages
        w_precision, w_recall, w_f1, _ = precision_recall_fscore_support(
            y_true, y_pred,
            average='weighted',
            zero_division=0
        )
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(self.labels))))
        
        # Per-class metrics dict
        per_class = {}
        for i, label in enumerate(self.labels):
            per_class[label] = {
                "precision": float(precision[i]) if i < len(precision) else 0.0,
                "recall": float(recall[i]) if i < len(recall) else 0.0,
                "f1_score": float(f1[i]) if i < len(f1) else 0.0,
                "support": int(support[i]) if i < len(support) else 0,
            }
        
        correct = sum(1 for a in valid_articles if a.is_correct)
        
        # Calculate high-confidence metrics if threshold is configured
        high_confidence_count = 0
        high_confidence_correct = 0
        low_confidence_count = 0
        high_confidence_accuracy = None
        confidence_threshold = None
        
        if self.config.openai.use_confidence_threshold:
            confidence_threshold = self.config.openai.confidence_threshold
            
            # Count high-confidence predictions
            for article in valid_articles:
                if article.confidence is not None and article.confidence >= confidence_threshold:
                    high_confidence_count += 1
                    if article.is_correct:
                        high_confidence_correct += 1
                elif article.confidence is not None:
                    low_confidence_count += 1
                else:
                    # Articles without confidence scores are considered low confidence
                    low_confidence_count += 1
            
            # Calculate high-confidence accuracy
            if high_confidence_count > 0:
                high_confidence_accuracy = high_confidence_correct / high_confidence_count
        
        return EvaluationMetrics(
            accuracy=float(accuracy),
            macro_precision=macro_precision,
            macro_recall=macro_recall,
            macro_f1=macro_f1,
            weighted_precision=float(w_precision),
            weighted_recall=float(w_recall),
            weighted_f1=float(w_f1),
            per_class_metrics=per_class,
            confusion_matrix=cm.tolist(),
            total_samples=len(valid_articles),
            correct_predictions=correct,
            high_confidence_count=high_confidence_count,
            high_confidence_correct=high_confidence_correct,
            high_confidence_accuracy=high_confidence_accuracy,
            confidence_threshold=confidence_threshold,
            low_confidence_count=low_confidence_count,
        )


class ReportGenerator:
    """Generates evaluation reports and saves results."""
    
    def __init__(self, config: PipelineConfig = default_config):
        self.config = config
    
    def generate_text_report(self, 
                            metrics: EvaluationMetrics, 
                            articles: List[Article]) -> str:
        """Generate a human-readable text report."""
        lines = [
            "=" * 60,
            "SENTIMENT ANALYSIS EVALUATION REPORT",
            "=" * 60,
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "OVERALL METRICS",
            "-" * 40,
            f"Accuracy:           {metrics.accuracy:.4f} ({metrics.accuracy*100:.2f}%)",
            f"Macro Precision:    {metrics.macro_precision:.4f}",
            f"Macro Recall:       {metrics.macro_recall:.4f}",
            f"Macro F1-Score:     {metrics.macro_f1:.4f}",
            "",
            f"Weighted Precision: {metrics.weighted_precision:.4f}",
            f"Weighted Recall:    {metrics.weighted_recall:.4f}",
            f"Weighted F1-Score:  {metrics.weighted_f1:.4f}",
            "",
            f"Total Samples:      {metrics.total_samples}",
            f"Correct Predictions: {metrics.correct_predictions}",
            "",
        ]
        
        # Add high-confidence metrics if available
        if metrics.confidence_threshold is not None:
            lines.extend([
                "CONFIDENCE THRESHOLD ANALYSIS",
                "-" * 40,
                f"Confidence Threshold: {metrics.confidence_threshold:.0%}",
                f"",
                f"High Confidence (>= {metrics.confidence_threshold:.0%}):",
                f"  Count:     {metrics.high_confidence_count} ({metrics.high_confidence_count/metrics.total_samples*100:.1f}% of total)",
                f"  Correct:   {metrics.high_confidence_correct}",
                f"  Accuracy:  {metrics.high_confidence_accuracy:.4f} ({metrics.high_confidence_accuracy*100:.2f}%)" if metrics.high_confidence_accuracy is not None else "  Accuracy:  N/A",
                f"",
                f"Low Confidence (< {metrics.confidence_threshold:.0%}):",
                f"  Count:     {metrics.low_confidence_count} ({metrics.low_confidence_count/metrics.total_samples*100:.1f}% of total)",
                "",
                f"💡 Insight: By using only high-confidence predictions, we can achieve",
                f"   {metrics.high_confidence_accuracy*100:.2f}% accuracy on {metrics.high_confidence_count} articles" if metrics.high_confidence_accuracy is not None else "   N/A accuracy",
                f"   (compared to {metrics.accuracy*100:.2f}% on all {metrics.total_samples} articles)",
                "",
            ])
        
        lines.extend([
            "PER-CLASS METRICS",
            "-" * 40,
        ])
        
        for label, class_metrics in metrics.per_class_metrics.items():
            lines.extend([
                f"\n{label.upper()}:",
                f"  Precision: {class_metrics['precision']:.4f}",
                f"  Recall:    {class_metrics['recall']:.4f}",
                f"  F1-Score:  {class_metrics['f1_score']:.4f}",
                f"  Support:   {class_metrics['support']}",
            ])
        
        # Confusion Matrix
        lines.extend([
            "",
            "CONFUSION MATRIX",
            "-" * 40,
        ])
        
        labels = self.config.sentiment.labels
        header = "Predicted ->  " + "  ".join(f"{l:>10}" for l in labels)
        lines.append(header)
        
        for i, true_label in enumerate(labels):
            row = f"{true_label:>12}  " + "  ".join(
                f"{metrics.confusion_matrix[i][j]:>10}" for j in range(len(labels))
            )
            lines.append(row)
        
        lines.append("")
        lines.append("=" * 60)
        
        return "\n".join(lines)
    
    def generate_detailed_predictions(self, articles: List[Article]) -> List[Dict[str, Any]]:
        """Generate detailed prediction results for each article."""
        predictions = []
        
        for article in articles:
            if article.has_prediction:
                predictions.append({
                    "id": article.id,
                    "title": article.title[:100] + "..." if len(article.title) > 100 else article.title,
                    "true_sentiment": article.true_sentiment,
                    "predicted_sentiment": article.predicted_sentiment,
                    "is_correct": article.is_correct,
                    "confidence": article.confidence,
                })
        
        return predictions
    
    def save_report(self, 
                   metrics: EvaluationMetrics,
                   articles: List[Article],
                   output_dir: Optional[Path] = None) -> Dict[str, Path]:
        """Save all reports to files."""
        output_dir = output_dir or self.config.paths.reports_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_files = {}
        
        # Save metrics JSON
        metrics_file = output_dir / f"metrics_{timestamp}.json"
        with open(metrics_file, 'w', encoding='utf-8') as f:
            json.dump(metrics.to_dict(), f, ensure_ascii=False, indent=2)
        saved_files['metrics'] = metrics_file
        logger.info(f"Saved metrics to: {metrics_file}")
        
        # Save text report
        report_file = output_dir / f"report_{timestamp}.txt"
        text_report = self.generate_text_report(metrics, articles)
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(text_report)
        saved_files['report'] = report_file
        logger.info(f"Saved report to: {report_file}")
        
        # Save detailed predictions
        if self.config.evaluation.save_predictions:
            predictions_file = output_dir / f"predictions_{timestamp}.json"
            predictions = self.generate_detailed_predictions(articles)
            with open(predictions_file, 'w', encoding='utf-8') as f:
                json.dump(predictions, f, ensure_ascii=False, indent=2)
            saved_files['predictions'] = predictions_file
            logger.info(f"Saved predictions to: {predictions_file}")
        
        return saved_files


class VisualizationGenerator:
    """Generates visualizations for evaluation results."""
    
    def __init__(self, config: PipelineConfig = default_config):
        self.config = config
    
    def create_confusion_matrix_plot(self,
                                     metrics: EvaluationMetrics,
                                     output_path: Optional[Path] = None) -> Optional[Path]:
        """Create and save confusion matrix plot."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            logger.warning("matplotlib/seaborn not installed. Skipping visualization.")
            return None
        
        output_path = output_path or self.config.paths.visualizations_dir / "confusion_matrix.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        labels = self.config.sentiment.labels
        cm = np.array(metrics.confusion_matrix)
        
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels,
            ax=ax
        )
        
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title('Sentiment Analysis Confusion Matrix')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        
        logger.info(f"Saved confusion matrix plot to: {output_path}")
        return output_path
    
    def create_metrics_bar_chart(self,
                                 metrics: EvaluationMetrics,
                                 output_path: Optional[Path] = None) -> Optional[Path]:
        """Create and save per-class metrics bar chart."""
        try:
            import matplotlib.pyplot as plt
            import numpy as np
        except ImportError:
            logger.warning("matplotlib not installed. Skipping visualization.")
            return None
        
        output_path = output_path or self.config.paths.visualizations_dir / "class_metrics.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        labels = list(metrics.per_class_metrics.keys())
        x = np.arange(len(labels))
        width = 0.25
        
        precision = [metrics.per_class_metrics[l]['precision'] for l in labels]
        recall = [metrics.per_class_metrics[l]['recall'] for l in labels]
        f1 = [metrics.per_class_metrics[l]['f1_score'] for l in labels]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        bars1 = ax.bar(x - width, precision, width, label='Precision', color='#2196F3')
        bars2 = ax.bar(x, recall, width, label='Recall', color='#4CAF50')
        bars3 = ax.bar(x + width, f1, width, label='F1-Score', color='#FF9800')
        
        ax.set_xlabel('Sentiment Class')
        ax.set_ylabel('Score')
        ax.set_title('Per-Class Metrics Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()
        ax.set_ylim(0, 1.0)
        
        # Add value labels on bars
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.2f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        
        logger.info(f"Saved metrics bar chart to: {output_path}")
        return output_path


class Evaluator:
    """Main evaluator class that combines all evaluation functionality."""
    
    def __init__(self, config: PipelineConfig = default_config):
        self.config = config
        self.metrics_calculator = MetricsCalculator(config)
        self.report_generator = ReportGenerator(config)
        self.visualization_generator = VisualizationGenerator(config)
    
    def evaluate(self, articles: List[Article]) -> EvaluationMetrics:
        """Evaluate predictions and return metrics."""
        return self.metrics_calculator.calculate(articles)
    
    def evaluate_and_report(self, articles: List[Article]) -> Tuple[EvaluationMetrics, Dict[str, Path]]:
        """Evaluate predictions, generate reports, and visualizations."""
        # Calculate metrics
        metrics = self.evaluate(articles)
        
        # Generate reports
        saved_files = self.report_generator.save_report(metrics, articles)
        
        # Generate visualizations if configured
        if self.config.evaluation.generate_visualizations:
            cm_path = self.visualization_generator.create_confusion_matrix_plot(metrics)
            if cm_path:
                saved_files['confusion_matrix_plot'] = cm_path
            
            chart_path = self.visualization_generator.create_metrics_bar_chart(metrics)
            if chart_path:
                saved_files['metrics_chart'] = chart_path
        
        # Print summary
        self._print_summary(metrics)
        
        return metrics, saved_files
    
    def _print_summary(self, metrics: EvaluationMetrics) -> None:
        """Print evaluation summary to console."""
        print("\n" + "=" * 50)
        print("EVALUATION SUMMARY")
        print("=" * 50)
        print(f"Accuracy: {metrics.accuracy:.4f} ({metrics.accuracy*100:.2f}%)")
        print(f"Macro F1: {metrics.macro_f1:.4f}")
        print(f"Samples:  {metrics.total_samples}")
        print(f"Correct:  {metrics.correct_predictions}")
        print("=" * 50 + "\n")
