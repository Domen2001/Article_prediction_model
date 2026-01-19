"""
Claude (Anthropic) Sentiment Predictor.
"""

import logging
import time
from typing import List

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None

from src.models import Article, PredictionResult
from src.config import PipelineConfig, config as default_config
from src.predictor import BaseSentimentPredictor

logger = logging.getLogger(__name__)


class ClaudeSentimentPredictor(BaseSentimentPredictor):
    """Sentiment predictor using Claude."""
    
    def __init__(self, config: PipelineConfig = default_config):
        self.config = config
        self._validate_config()
        self.client = self._create_client()
        self._request_count = 0
    
    @property
    def name(self) -> str:
        return f"Claude Sentiment Predictor ({self.config.openai.model_name})"
    
    def _validate_config(self) -> None:
        """Validate configuration."""
        if not self.config.openai.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY not set")
    
    def _create_client(self) -> "Anthropic":
        """Create Anthropic client."""
        if Anthropic is None:
            raise ImportError("anthropic package not installed. Run: pip install anthropic")
        return Anthropic(api_key=self.config.openai.anthropic_api_key)
    
    def _create_prompt(self, article: Article) -> str:
        """Create prompt for sentiment prediction."""
        max_text_length = 3000
        text = article.text[:max_text_length] if len(article.text) > max_text_length else article.text
        
        company = self.config.sentiment.target_company
        
        return f"""Artikel titel: {article.title}

Artikel tekst: {text}

Hoe wordt de kernboodschap van {company} overgenomen in dit artikel? Analyseer specifiek de kernboodschap van {company} (niet het algemene onderwerp).
Classificeer als: slecht (tegenstrijdige boodschap), neutraal (feitelijke berichtgeving zonder kernwaarden), of goed (campagne, persbericht of duidelijke kernwaarden)."""
    
    def predict(self, article: Article) -> PredictionResult:
        """Predict sentiment for a single article."""
        start_time = time.time()
        
        try:
            response = self.client.messages.create(
                model=self.config.openai.model_name,
                max_tokens=self.config.openai.max_completion_tokens,
                temperature=self.config.openai.temperature,
                system=self.config.openai.system_prompt,
                messages=[
                    {"role": "user", "content": self._create_prompt(article)}
                ]
            )
            
            self._request_count += 1
            
            # Extract text from response
            sentiment_text = response.content[0].text
            sentiment = self._parse_response(sentiment_text)
            
            processing_time = time.time() - start_time
            
            logger.debug(f"Article {article.id}: {sentiment} (raw: {sentiment_text})")
            
            return PredictionResult(
                article_id=article.id,
                predicted_sentiment=sentiment,
                raw_response=sentiment_text,
                processing_time=processing_time,
            )
            
        except Exception as e:
            logger.error(f"Error predicting sentiment for article {article.id}: {e}")
            return PredictionResult(
                article_id=article.id,
                predicted_sentiment="neutraal",
                error=str(e),
                processing_time=time.time() - start_time,
            )
    
    def _parse_response(self, response: str) -> str:
        """Parse response to extract sentiment."""
        response = response.lower().strip()
        
        valid_sentiments = ["slecht", "neutraal", "goed"]
        if response in valid_sentiments:
            return response
        
        for sentiment in valid_sentiments:
            if sentiment in response:
                return sentiment
        
        # Fallback mappings
        if any(word in response for word in ["negatief", "kritisch", "probleem", "schandaal"]):
            return "slecht"
        if any(word in response for word in ["positief", "succes", "innovatie", "prijs"]):
            return "goed"
        
        logger.warning(f"Could not parse sentiment from response: {response}")
        return "neutraal"
    
    def predict_batch(self, articles: List[Article]) -> List[PredictionResult]:
        """Predict sentiment for a batch of articles."""
        results = []
        for article in articles:
            result = self.predict(article)
            article.predicted_sentiment = result.predicted_sentiment
            results.append(result)
        return results
