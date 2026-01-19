"""
Main Pipeline Module for Sentiment Analysis.
Orchestrates the complete sentiment analysis workflow.
"""

import logging
import time
from pathlib import Path
from typing import List, Optional, Dict, Any

from src.config import PipelineConfig, config as default_config
from src.models import Article, PipelineResult
from src.preprocessing import DataPreprocessor, DataLoader
from src.predictor import BaseSentimentPredictor, create_predictor
from src.evaluation import Evaluator


logger = logging.getLogger(__name__)


class SentimentAnalysisPipeline:
    """
    Main pipeline class that orchestrates the complete sentiment analysis workflow.
    
    The pipeline performs the following steps:
    1. Load raw data from JSON files
    2. Preprocess and clean the data
    3. Predict sentiment using GPT-5.2 (or mock predictor for testing)
    4. Evaluate predictions against ground truth
    5. Generate reports and visualizations
    """
    
    def __init__(self, 
                 config: PipelineConfig = default_config,
                 use_mock_predictor: bool = False):
        self.config = config
        self.preprocessor = DataPreprocessor(config)
        self.loader = DataLoader(config)
        self.predictor = create_predictor(use_mock=use_mock_predictor, config=config)
        self.evaluator = Evaluator(config)
        
        logger.info(f"Initialized SentimentAnalysisPipeline with {self.predictor.name}")
    
    def run(self, 
            input_file: Optional[Path] = None,
            articles: Optional[List[Article]] = None,
            skip_preprocessing: bool = False,
            skip_evaluation: bool = False) -> PipelineResult:
        """
        Run the complete sentiment analysis pipeline.
        
        Args:
            input_file: Path to input JSON file
            articles: Pre-loaded articles (alternative to input_file)
            skip_preprocessing: Skip preprocessing step
            skip_evaluation: Skip evaluation step
            
        Returns:
            PipelineResult with articles, metrics, and statistics
        """
        start_time = time.time()
        
        logger.info("=" * 60)
        logger.info("STARTING SENTIMENT ANALYSIS PIPELINE")
        logger.info("=" * 60)
        
        # Step 1: Load or use provided articles
        if articles is None:
            if input_file is None:
                raise ValueError("Either input_file or articles must be provided")
            articles = self._load_data(input_file)
        
        logger.info(f"Loaded {len(articles)} articles")
        
        # Step 2: Preprocess
        if not skip_preprocessing:
            articles = self._preprocess(articles)
            logger.info(f"After preprocessing: {len(articles)} articles")
        
        # Step 3: Predict
        articles, num_successful, num_failed = self._predict(articles)
        
        # Step 4: Evaluate
        metrics = None
        if not skip_evaluation:
            articles_with_truth = [a for a in articles if a.has_ground_truth]
            if articles_with_truth:
                metrics, _ = self.evaluator.evaluate_and_report(articles_with_truth)
        
        total_time = time.time() - start_time
        
        result = PipelineResult(
            articles=articles,
            metrics=metrics,
            total_processing_time=total_time,
            num_successful=num_successful,
            num_failed=num_failed,
        )
        
        self._print_summary(result)
        
        return result
    
    def _load_data(self, input_file: Path) -> List[Article]:
        """Load articles from file (limited to max_articles_per_run)."""
        logger.info(f"Loading data from: {input_file}")
        max_articles = self.config.openai.max_articles_per_run
        all_articles = self.loader.load_articles(input_file)
        
        if len(all_articles) > max_articles:
            logger.warning(f"Limiting to {max_articles} articles (found {len(all_articles)})")
            return all_articles[:max_articles]
        
        return all_articles
    
    def _preprocess(self, articles: List[Article]) -> List[Article]:
        """Preprocess articles."""
        logger.info("Preprocessing articles...")
        
        processed = []
        for article in articles:
            article = self.preprocessor.pipeline.process_article(article)
            if article.text:  # Only keep articles with valid text
                processed.append(article)
        
        return processed
    
    def _predict(self, articles: List[Article]) -> tuple:
        """Predict sentiment for all articles."""
        logger.info(f"Predicting sentiment for {len(articles)} articles...")
        logger.info(f"Using predictor: {self.predictor.name}")
        
        # Use batched prediction if using GPT predictor
        if hasattr(self.predictor, 'predict_all_batched'):
            results = self.predictor.predict_all_batched(articles)
        else:
            results = self.predictor.predict_batch(articles)
        
        # Count successes and failures
        num_successful = sum(1 for r in results if r.is_valid)
        num_failed = len(results) - num_successful
        
        logger.info(f"Predictions complete: {num_successful} successful, {num_failed} failed")
        
        return articles, num_successful, num_failed
    
    def _print_summary(self, result: PipelineResult) -> None:
        """Print pipeline summary."""
        print("\n" + "=" * 60)
        print("PIPELINE COMPLETE")
        print("=" * 60)
        print(f"Total articles processed: {len(result.articles)}")
        print(f"Successful predictions:   {result.num_successful}")
        print(f"Failed predictions:       {result.num_failed}")
        print(f"Success rate:            {result.success_rate:.2%}")
        print(f"Total processing time:   {result.total_processing_time:.2f}s")
        
        if result.metrics:
            print(f"\nAccuracy: {result.metrics.accuracy:.4f}")
            print(f"Macro F1: {result.metrics.macro_f1:.4f}")
        
        print("=" * 60 + "\n")
    
    def preprocess_file(self, 
                       input_file: Path, 
                       output_file: Optional[Path] = None) -> List[Article]:
        """Preprocess a single file and optionally save results."""
        articles = self.preprocessor.preprocess_file(input_file, output_file)
        return articles
    
    def preprocess_all_raw_data(self) -> Dict[str, List[Article]]:
        """Preprocess all files in the raw data directory."""
        return self.preprocessor.preprocess_directory()
    
    def predict_file(self, input_file: Path) -> List[Article]:
        """Load and predict sentiment for articles in a file."""
        articles = self.loader.load_articles(input_file)
        articles = self._preprocess(articles)
        articles, _, _ = self._predict(articles)
        return articles
    
    def save_predictions(self, articles: List[Article], output_file: Path) -> None:
        """Save articles with predictions to file."""
        self.loader.save_articles(articles, output_file)
        logger.info(f"Saved predictions to: {output_file}")


class BatchProcessor:
    """
    Processes large datasets in manageable batches.
    Useful for very large files that don't fit in memory.
    """
    
    def __init__(self, pipeline: SentimentAnalysisPipeline):
        self.pipeline = pipeline
    
    def process_large_file(self, 
                          input_file: Path,
                          batch_size: int = 100,
                          output_file: Optional[Path] = None) -> PipelineResult:
        """
        Process a large file in batches.
        
        Args:
            input_file: Path to input file
            batch_size: Number of articles per batch
            output_file: Optional path to save results
            
        Returns:
            Combined PipelineResult
        """
        logger.info(f"Processing large file in batches of {batch_size}")
        
        # Load all data
        all_articles = self.pipeline.loader.load_articles(input_file)
        total_articles = len(all_articles)
        
        logger.info(f"Total articles to process: {total_articles}")
        
        all_results = []
        total_successful = 0
        total_failed = 0
        start_time = time.time()
        
        # Process in batches
        for i in range(0, total_articles, batch_size):
            batch = all_articles[i:i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (total_articles + batch_size - 1) // batch_size
            
            logger.info(f"Processing batch {batch_num}/{total_batches}")
            
            result = self.pipeline.run(
                articles=batch,
                skip_evaluation=True  # Evaluate at the end
            )
            
            all_results.extend(result.articles)
            total_successful += result.num_successful
            total_failed += result.num_failed
        
        # Final evaluation
        metrics = None
        articles_with_truth = [a for a in all_results if a.has_ground_truth]
        if articles_with_truth:
            metrics, _ = self.pipeline.evaluator.evaluate_and_report(articles_with_truth)
        
        total_time = time.time() - start_time
        
        # Save if output file specified
        if output_file:
            self.pipeline.save_predictions(all_results, output_file)
        
        return PipelineResult(
            articles=all_results,
            metrics=metrics,
            total_processing_time=total_time,
            num_successful=total_successful,
            num_failed=total_failed,
        )
