"""
Sentiment Predictor Module using OpenAI GPT-5.2.
Handles sentiment prediction in batches with parallel processing.
"""

import asyncio
import logging
import time
from typing import List, Optional, Dict, Any
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # Will be handled in SentimentPredictor

from src.models import Article, Batch, PredictionResult
from src.config import PipelineConfig, config as default_config


logger = logging.getLogger(__name__)


class BaseSentimentPredictor(ABC):
    """Abstract base class for sentiment predictors."""
    
    @abstractmethod
    def predict(self, article: Article) -> PredictionResult:
        """Predict sentiment for a single article."""
        pass
    
    @abstractmethod
    def predict_batch(self, articles: List[Article]) -> List[PredictionResult]:
        """Predict sentiment for a batch of articles."""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Return predictor name."""
        pass


class GPT52SentimentPredictor(BaseSentimentPredictor):
    """
    Sentiment predictor using OpenAI GPT-5.2.
    Processes articles in batches with parallel execution.
    """
    
    def __init__(self, config: PipelineConfig = default_config):
        self.config = config
        self._validate_config()
        self.client = self._create_client()
        self._request_count = 0
        self._total_tokens = 0
    
    @property
    def name(self) -> str:
        return f"GPT-5.2 Sentiment Predictor"
    
    def _validate_config(self) -> None:
        """Validate OpenAI configuration."""
        if not self.config.openai.api_key:
            raise ValueError(
                "OpenAI API key not found. Set OPENAI_API_KEY environment variable "
                "or provide it in config."
            )
    
    def _create_client(self) -> "OpenAI":
        """Create OpenAI client."""
        if OpenAI is None:
            raise ImportError(
                "openai package not installed. Install with: pip install openai"
            )
        return OpenAI(api_key=self.config.openai.api_key)
    
    def _create_prompt(self, article: Article) -> str:
        """Create prompt for sentiment prediction."""
        # Truncate text if too long (to save tokens)
        max_text_length = 3000
        text = article.text[:max_text_length] if len(article.text) > max_text_length else article.text
        
        company = self.config.sentiment.target_company
        
        return f"""Artikel titel: {article.title}

Artikel tekst: {text}

Hoe wordt de kernboodschap van {company} overgenomen in dit artikel? Analyseer specifiek de kernboodschap van {company} (niet het algemene onderwerp).
Classificeer als: slecht (tegenstrijdige boodschap), neutraal (feitelijke berichtgeving zonder kernwaarden), of goed (campagne, persbericht of duidelijke kernwaarden).

Geef ook een betrouwbaarheidsscore (0-100) die aangeeft hoe zeker je bent van je classificatie."""
    
    def predict(self, article: Article) -> PredictionResult:
        """Predict sentiment for a single article."""
        start_time = time.time()
        
        try:
            response = self.client.chat.completions.create(
                model=self.config.openai.model_name,
                messages=[
                    {"role": "system", "content": self.config.openai.system_prompt},
                    {"role": "user", "content": self._create_prompt(article)}
                ],
                max_completion_tokens=self.config.openai.max_completion_tokens,
                temperature=self.config.openai.temperature,
                timeout=self.config.openai.timeout,
            )
            
            self._request_count += 1
            if hasattr(response, 'usage') and response.usage:
                self._total_tokens += response.usage.total_tokens
            
            raw_response = response.choices[0].message.content.strip()
            
            # Parse response to get sentiment and confidence
            predicted_sentiment, confidence = self._parse_response_with_confidence(raw_response)
            
            processing_time = time.time() - start_time
            
            return PredictionResult(
                article_id=article.id,
                predicted_sentiment=predicted_sentiment,
                confidence=confidence,
                raw_response=raw_response,
                processing_time=processing_time,
            )
            
        except Exception as e:
            logger.error(f"Error predicting article {article.id}: {e}")
            return PredictionResult(
                article_id=article.id,
                predicted_sentiment="neutraal",  # Default fallback
                error=str(e),
                processing_time=time.time() - start_time,
            )
    
    def _parse_response_with_confidence(self, response: str) -> tuple[str, Optional[float]]:
        """Parse GPT response to extract sentiment and confidence score."""
        import re
        
        sentiment = None
        confidence = None
        
        # Try to parse structured format: "Sentiment: X\nBetrouwbaarheidsscore: Y"
        lines = response.strip().split('\n')
        
        for line in lines:
            line_lower = line.lower().strip()
            
            # Extract sentiment
            if 'sentiment' in line_lower and sentiment is None:
                for valid_sentiment in ["slecht", "neutraal", "goed"]:
                    if valid_sentiment in line_lower:
                        sentiment = valid_sentiment
                        break
            
            # Extract confidence (betrouwbaarheidsscore)
            if 'betrouwbaarheid' in line_lower or 'score' in line_lower:
                # Look for numbers in the line
                numbers = re.findall(r'\d+', line)
                if numbers:
                    confidence_value = float(numbers[0])
                    # Convert to 0-1 scale if given as 0-100
                    if confidence_value > 1.0:
                        confidence_value = confidence_value / 100.0
                    confidence = confidence_value
        
        # If structured parsing failed, fall back to old method
        if sentiment is None:
            sentiment = self._parse_response(response)
        
        # If no confidence found, set to None (will be filtered if threshold is enabled)
        if confidence is None:
            logger.warning(f"Could not parse confidence from response: {response}")
        
        return sentiment, confidence
    
    def _parse_response(self, response: str) -> str:
        """Parse GPT response to extract sentiment (legacy method)."""
        response = response.lower().strip()
        
        # Direct match
        valid_sentiments = ["slecht", "neutraal", "goed"]
        if response in valid_sentiments:
            return response
        
        # Check if any valid sentiment is in the response
        for sentiment in valid_sentiments:
            if sentiment in response:
                return sentiment
        
        # Fallback mappings
        negative_words = ["negatief", "slecht", "kritisch", "probleem", "schandaal"]
        positive_words = ["positief", "goed", "succes", "innovatie", "prijs"]
        
        for word in negative_words:
            if word in response:
                return "slecht"
        
        for word in positive_words:
            if word in response:
                return "goed"
        
        # Default to neutral if unclear
        logger.warning(f"Could not parse sentiment from response: {response}")
        return "neutraal"
    
    def predict_batch(self, articles: List[Article]) -> List[PredictionResult]:
        """Predict sentiment for a batch of articles sequentially."""
        results = []
        for article in articles:
            result = self.predict(article)
            results.append(result)
            # Update article with prediction and confidence
            article.predicted_sentiment = result.predicted_sentiment
            article.confidence = result.confidence
        return results
    
    def predict_all_batched(self, articles: List[Article]) -> List[PredictionResult]:
        """
        Predict sentiment for all articles using batched sequential processing.
        Sequential to avoid rate limits.
        """
        batch_size = self.config.openai.batch_size
        delay = self.config.openai.delay_between_batches
        
        # Create batches
        batches = self._create_batches(articles, batch_size)
        logger.info(f"Processing {len(articles)} articles in {len(batches)} batches (sequential)")
        
        all_results = []
        
        # Process batches sequentially to avoid rate limits
        for i, batch in enumerate(batches):
            try:
                logger.info(f"Processing batch {batch.batch_id + 1}/{len(batches)}...")
                results = self._process_batch(batch)
                all_results.extend(results)
                logger.info(f"Completed batch {batch.batch_id + 1} with {len(results)} predictions")
                
                # Add delay between batches (except after last batch)
                if i < len(batches) - 1 and delay > 0:
                    logger.info(f"Waiting {delay}s before next batch...")
                    time.sleep(delay)
            except Exception as e:
                logger.error(f"Batch {batch.batch_id} failed: {e}")
                # Add error results for failed batch
                for article in batch.articles:
                    all_results.append(PredictionResult(
                        article_id=article.id,
                        predicted_sentiment="neutraal",
                        error=str(e),
                    ))
        
        return all_results
    
    def _create_batches(self, articles: List[Article], batch_size: int) -> List[Batch]:
        """Create batches from articles."""
        batches = []
        for i in range(0, len(articles), batch_size):
            batch_articles = articles[i:i + batch_size]
            batch = Batch(
                batch_id=i // batch_size,
                articles=batch_articles,
            )
            batches.append(batch)
        return batches
    
    def _process_batch(self, batch: Batch) -> List[PredictionResult]:
        """Process a single batch."""
        start_time = time.time()
        results = self.predict_batch(batch.articles)
        batch.processed = True
        batch.processing_time = time.time() - start_time
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get usage statistics."""
        return {
            "total_requests": self._request_count,
            "total_tokens": self._total_tokens,
            "model": self.config.openai.model_name,
        }


class MockSentimentPredictor(BaseSentimentPredictor):
    """
    Mock predictor for testing without API calls.
    Uses simple heuristics for sentiment detection.
    """
    
    def __init__(self):
        self._negative_words = [
            "probleem", "schandaal", "fout", "slecht", "negatief", "kritiek",
            "mislukt", "verlies", "schade", "gevaar", "dood", "sterfte",
            "ziekte", "infectie", "epidemie", "crisis"
        ]
        self._positive_words = [
            "succes", "goed", "positief", "innovatie", "prijs", "winnaar",
            "groei", "verbetering", "doorbraak", "vooruitgang", "winst",
            "samenwerking", "nieuw", "lancering"
        ]
    
    @property
    def name(self) -> str:
        return "Mock Sentiment Predictor"
    
    def predict(self, article: Article) -> PredictionResult:
        """Predict sentiment using simple word matching."""
        text = (article.title + " " + article.text).lower()
        
        negative_count = sum(1 for word in self._negative_words if word in text)
        positive_count = sum(1 for word in self._positive_words if word in text)
        
        if negative_count > positive_count:
            sentiment = "slecht"
        elif positive_count > negative_count:
            sentiment = "goed"
        else:
            sentiment = "neutraal"
        
        return PredictionResult(
            article_id=article.id,
            predicted_sentiment=sentiment,
            processing_time=0.001,
        )
    
    def predict_batch(self, articles: List[Article]) -> List[PredictionResult]:
        """Predict batch using mock predictor."""
        results = []
        for article in articles:
            result = self.predict(article)
            article.predicted_sentiment = result.predicted_sentiment
            results.append(result)
        return results


def create_predictor(use_mock: bool = False, config: PipelineConfig = default_config) -> BaseSentimentPredictor:
    """Factory function to create appropriate predictor."""
    if use_mock:
        logger.info("Using Mock Sentiment Predictor")
        return MockSentimentPredictor()
    
    provider = config.openai.model_provider
    
    try:
        if provider == "claude":
            from predictor_claude import ClaudeSentimentPredictor
            predictor = ClaudeSentimentPredictor(config)
        elif provider == "gemini":
            from predictor_gemini import GeminiSentimentPredictor
            predictor = GeminiSentimentPredictor(config)
        else:  # default to openai
            predictor = GPT52SentimentPredictor(config)
        
        logger.info(f"Using {predictor.name}")
        return predictor
    except (ValueError, ImportError) as e:
        logger.warning(f"Could not create {provider} predictor: {e}. Falling back to mock.")
        return MockSentimentPredictor()
