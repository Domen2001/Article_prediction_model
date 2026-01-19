"""
Data models for the Sentiment Analysis Pipeline.
Contains dataclasses representing articles and predictions.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime


@dataclass
class Article:
    """Represents a single article for sentiment analysis."""
    id: str
    title: str
    text: str
    true_sentiment: Optional[str] = None
    predicted_sentiment: Optional[str] = None
    confidence: Optional[float] = None
    date_publication: Optional[str] = None
    
    @property
    def has_ground_truth(self) -> bool:
        """Check if article has ground truth label."""
        return self.true_sentiment is not None
    
    @property
    def has_prediction(self) -> bool:
        """Check if article has been predicted."""
        return self.predicted_sentiment is not None
    
    @property
    def is_correct(self) -> Optional[bool]:
        """Check if prediction matches ground truth."""
        if not self.has_ground_truth or not self.has_prediction:
            return None
        return self.true_sentiment == self.predicted_sentiment
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert article to dictionary."""
        return {
            "id": self.id,
            "title": self.title,
            "text": self.text,
            "true_sentiment": self.true_sentiment,
            "predicted_sentiment": self.predicted_sentiment,
            "confidence": self.confidence,
            "date_publication": self.date_publication,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any], article_id: Optional[str] = None) -> "Article":
        """Create Article from dictionary."""
        return cls(
            id=article_id or data.get("id", str(hash(data.get("title", "")))),
            title=data.get("title", ""),
            text=data.get("textversion", data.get("text", "")),
            true_sentiment=data.get("keyMessage"),
            predicted_sentiment=data.get("predicted_sentiment"),
            confidence=data.get("confidence"),
            date_publication=data.get("date_publication"),
        )


@dataclass
class Batch:
    """Represents a batch of articles for processing."""
    batch_id: int
    articles: List[Article]
    processed: bool = False
    processing_time: Optional[float] = None
    error: Optional[str] = None
    
    @property
    def size(self) -> int:
        """Return batch size."""
        return len(self.articles)
    
    @property
    def article_ids(self) -> List[str]:
        """Return list of article IDs in batch."""
        return [article.id for article in self.articles]


@dataclass
class PredictionResult:
    """Represents the result of a sentiment prediction."""
    article_id: str
    predicted_sentiment: str
    confidence: Optional[float] = None
    raw_response: Optional[str] = None
    processing_time: Optional[float] = None
    error: Optional[str] = None
    
    @property
    def is_valid(self) -> bool:
        """Check if prediction is valid."""
        valid_sentiments = ["slecht", "neutraal", "goed"]
        return self.predicted_sentiment in valid_sentiments and self.error is None


@dataclass 
class EvaluationMetrics:
    """Represents evaluation metrics for sentiment predictions."""
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    per_class_metrics: Dict[str, Dict[str, float]]
    confusion_matrix: List[List[int]]
    total_samples: int
    correct_predictions: int
    # High-confidence metrics
    high_confidence_count: int = 0
    high_confidence_correct: int = 0
    high_confidence_accuracy: Optional[float] = None
    confidence_threshold: Optional[float] = None
    low_confidence_count: int = 0
    evaluation_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "accuracy": self.accuracy,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "weighted_precision": self.weighted_precision,
            "weighted_recall": self.weighted_recall,
            "weighted_f1": self.weighted_f1,
            "per_class_metrics": self.per_class_metrics,
            "confusion_matrix": self.confusion_matrix,
            "total_samples": self.total_samples,
            "correct_predictions": self.correct_predictions,
            "high_confidence_count": self.high_confidence_count,
            "high_confidence_correct": self.high_confidence_correct,
            "high_confidence_accuracy": self.high_confidence_accuracy,
            "confidence_threshold": self.confidence_threshold,
            "low_confidence_count": self.low_confidence_count,
            "evaluation_timestamp": self.evaluation_timestamp,
        }


@dataclass
class PipelineResult:
    """Represents the complete result of the sentiment analysis pipeline."""
    articles: List[Article]
    metrics: Optional[EvaluationMetrics]
    total_processing_time: float
    num_successful: int
    num_failed: int
    pipeline_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    @property
    def success_rate(self) -> float:
        """Calculate success rate of predictions."""
        total = self.num_successful + self.num_failed
        return self.num_successful / total if total > 0 else 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        return {
            "num_articles": len(self.articles),
            "num_successful": self.num_successful,
            "num_failed": self.num_failed,
            "success_rate": self.success_rate,
            "total_processing_time": self.total_processing_time,
            "pipeline_timestamp": self.pipeline_timestamp,
            "metrics": self.metrics.to_dict() if self.metrics else None,
        }
