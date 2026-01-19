"""
Sentiment Analysis Package.

This package provides a complete OOP-based sentiment analysis pipeline
using OpenAI's GPT-5.2 model for Dutch news articles.
"""

from .config import PipelineConfig
from .models import Article, Batch, PredictionResult, EvaluationMetrics, PipelineResult
from .preprocessing import DataPreprocessor, DataLoader
from .predictor import BaseSentimentPredictor, GPT52SentimentPredictor, create_predictor
from .evaluation import Evaluator, MetricsCalculator, ReportGenerator
from .pipeline import SentimentAnalysisPipeline, BatchProcessor


__all__ = [
    # Config
    'PipelineConfig',
    
    # Data Models
    'Article',
    'Batch',
    'PredictionResult',
    'EvaluationMetrics',
    'PipelineResult',
    
    # Preprocessing
    'DataPreprocessor',
    'DataLoader',
    
    # Prediction
    'BaseSentimentPredictor',
    'GPT52SentimentPredictor',
    'create_predictor',
    
    # Evaluation
    'Evaluator',
    'MetricsCalculator',
    'ReportGenerator',
    
    # Pipeline
    'SentimentAnalysisPipeline',
    'BatchProcessor',
]

__version__ = '1.0.0'
