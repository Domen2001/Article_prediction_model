"""
Data Preprocessing Module for Sentiment Analysis Pipeline.
Handles loading, cleaning, and preparing data for analysis.
"""

import json
import re
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from abc import ABC, abstractmethod

from src.models import Article
from src.config import PipelineConfig, config as default_config


logger = logging.getLogger(__name__)


def calculate_similarity(text1: str, text2: str) -> float:
    """Calculate similarity between two texts (simple character-based approach)."""
    if not text1 or not text2:
        return 0.0
    
    # Convert to sets of characters for simple similarity
    set1 = set(text1.lower())
    set2 = set(text2.lower())
    
    if not set1 or not set2:
        return 0.0
    
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    
    return intersection / union if union > 0 else 0.0


def is_duplicate(article1: Article, article2: Article, similarity_threshold: float = 0.90) -> bool:
    """Check if two articles are duplicates based on text similarity."""
    # If titles are exactly the same and texts are very similar, it's a duplicate
    if article1.title == article2.title:
        return True
    
    # Calculate text similarity
    similarity = calculate_similarity(article1.text, article2.text)
    return similarity >= similarity_threshold


def remove_duplicates(articles: List[Article], similarity_threshold: float = 0.90) -> List[Article]:
    """Remove duplicate articles, keeping only the first occurrence."""
    if not articles:
        return articles
    
    unique_articles = []
    removed_count = 0
    
    for article in articles:
        is_dup = False
        for unique_article in unique_articles:
            if is_duplicate(article, unique_article, similarity_threshold):
                is_dup = True
                removed_count += 1
                break
        
        if not is_dup:
            unique_articles.append(article)
    
    if removed_count > 0:
        logger.info(f"Removed {removed_count} duplicate articles")
    
    return unique_articles


class BasePreprocessor(ABC):
    """Abstract base class for text preprocessors."""
    
    @abstractmethod
    def process(self, text: str) -> str:
        """Process text and return cleaned version."""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Return preprocessor name."""
        pass


class BackslashFixer(BasePreprocessor):
    """Fixes backslash issues in text."""
    
    @property
    def name(self) -> str:
        return "BackslashFixer"
    
    def process(self, text: str) -> str:
        """Replace problematic backslashes with forward slashes."""
        if not text:
            return text
        # Replace standalone backslashes (not escape sequences)
        fixed = text.replace('\\', '/')
        return fixed


class QuotationFixer(BasePreprocessor):
    """Fixes quotation mark issues in text."""
    
    @property
    def name(self) -> str:
        return "QuotationFixer"
    
    def process(self, text: str) -> str:
        """Remove or fix problematic quotation marks."""
        if not text:
            return text
        # Remove internal quotes that might break JSON
        # Keep quotes at the beginning/end of the text
        cleaned = re.sub(r'(?<!^)"(?!$)', '', text)
        return cleaned


class NewlineFixer(BasePreprocessor):
    """Fixes newline and whitespace issues in text."""
    
    @property
    def name(self) -> str:
        return "NewlineFixer"
    
    def process(self, text: str) -> str:
        """Normalize newlines and whitespace."""
        if not text:
            return text
        # Replace newlines and surrounding whitespace with single space
        cleaned = re.sub(r'\s*\n\s*', ' ', text)
        # Normalize multiple spaces to single space
        cleaned = re.sub(r'\s+', ' ', cleaned)
        return cleaned.strip()


class TextLengthFilter(BasePreprocessor):
    """Filters text based on length."""
    
    def __init__(self, min_length: int = 50, max_length: int = 10000):
        self.min_length = min_length
        self.max_length = max_length
    
    @property
    def name(self) -> str:
        return "TextLengthFilter"
    
    def process(self, text: str) -> str:
        """Return text if within length bounds, otherwise return empty string."""
        if not text:
            return ""
        if len(text) < self.min_length or len(text) > self.max_length:
            return ""
        return text


class PreprocessingPipeline:
    """Pipeline that applies multiple preprocessors in sequence."""
    
    def __init__(self, preprocessors: Optional[List[BasePreprocessor]] = None):
        self.preprocessors = preprocessors or []
    
    def add_preprocessor(self, preprocessor: BasePreprocessor) -> "PreprocessingPipeline":
        """Add a preprocessor to the pipeline."""
        self.preprocessors.append(preprocessor)
        return self
    
    def process(self, text: str) -> str:
        """Apply all preprocessors to text."""
        result = text
        for preprocessor in self.preprocessors:
            result = preprocessor.process(result)
            if not result:  # Early exit if text becomes empty
                break
        return result
    
    def process_article(self, article: Article) -> Article:
        """Process article text."""
        article.text = self.process(article.text)
        article.title = self.process(article.title)
        return article


class DataLoader:
    """Handles loading and parsing data from various sources."""
    
    def __init__(self, config: PipelineConfig = default_config):
        self.config = config
    
    def load_json_file(self, file_path: Path) -> List[Dict[str, Any]]:
        """Load data from a JSON file."""
        logger.info(f"Loading data from: {file_path}")
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            return data
        elif isinstance(data, dict):
            return [data]
        else:
            raise ValueError(f"Unexpected data format in {file_path}")
    
    def find_file(self, filename: str) -> Optional[Path]:
        """Find a file in standard locations."""
        possible_paths = [
            self.config.paths.raw_data_dir / filename,
            self.config.paths.processed_data_dir / filename,
            self.config.paths.data_dir / filename,
            Path(filename),
        ]
        
        for path in possible_paths:
            if path.exists():
                return path
        
        return None
    
    def load_articles(self, file_path: Path) -> List[Article]:
        """Load articles from a JSON file."""
        data = self.load_json_file(file_path)
        
        articles = []
        for idx, item in enumerate(data):
            article = Article.from_dict(item, article_id=str(idx))
            articles.append(article)
        
        logger.info(f"Loaded {len(articles)} articles")
        return articles
    
    def save_json(self, data: Any, file_path: Path) -> None:
        """Save data to a JSON file."""
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved data to: {file_path}")
    
    def save_articles(self, articles: List[Article], file_path: Path) -> None:
        """Save articles to a JSON file."""
        data = [article.to_dict() for article in articles]
        self.save_json(data, file_path)


class DataPreprocessor:
    """Main class for preprocessing data."""
    
    def __init__(self, config: PipelineConfig = default_config):
        self.config = config
        self.loader = DataLoader(config)
        self.pipeline = self._create_pipeline()
    
    def _create_pipeline(self) -> PreprocessingPipeline:
        """Create preprocessing pipeline based on config."""
        pipeline = PreprocessingPipeline()
        
        if self.config.preprocess.fix_backslashes:
            pipeline.add_preprocessor(BackslashFixer())
        
        if self.config.preprocess.fix_quotations:
            pipeline.add_preprocessor(QuotationFixer())
        
        if self.config.preprocess.fix_newlines:
            pipeline.add_preprocessor(NewlineFixer())
        
        pipeline.add_preprocessor(TextLengthFilter(
            min_length=self.config.preprocess.min_text_length,
            max_length=self.config.preprocess.max_text_length
        ))
        
        return pipeline
    
    def preprocess_file(self, input_path: Path, output_path: Optional[Path] = None) -> List[Article]:
        """Preprocess a single file."""
        logger.info(f"Preprocessing file: {input_path}")
        
        articles = self.loader.load_articles(input_path)
        logger.info(f"Loaded {len(articles)} articles")
        
        # Remove duplicates first (before text processing)
        articles = remove_duplicates(articles, similarity_threshold=0.90)
        logger.info(f"After duplicate removal: {len(articles)} articles")
        
        processed_articles = []
        
        for article in articles:
            processed = self.pipeline.process_article(article)
            # Only keep articles with valid text
            if processed.text:
                processed_articles.append(processed)
        
        logger.info(f"Preprocessed {len(processed_articles)} articles (filtered {len(articles) - len(processed_articles)})")
        
        if output_path:
            self.loader.save_articles(processed_articles, output_path)
        
        return processed_articles
    
    def preprocess_directory(self, 
                            input_dir: Optional[Path] = None, 
                            output_dir: Optional[Path] = None) -> Dict[str, List[Article]]:
        """Preprocess all JSON files in a directory."""
        input_dir = input_dir or self.config.paths.raw_data_dir
        output_dir = output_dir or self.config.paths.processed_data_dir
        
        results = {}
        
        for json_file in input_dir.glob("*.json"):
            output_path = output_dir / f"{json_file.stem}_processed.json"
            articles = self.preprocess_file(json_file, output_path)
            results[json_file.name] = articles
        
        return results
    
    def get_statistics(self, articles: List[Article]) -> Dict[str, Any]:
        """Get statistics about the articles."""
        if not articles:
            return {"total": 0}
        
        sentiments = [a.true_sentiment for a in articles if a.true_sentiment]
        sentiment_counts = {}
        for s in sentiments:
            sentiment_counts[s] = sentiment_counts.get(s, 0) + 1
        
        text_lengths = [len(a.text) for a in articles]
        
        return {
            "total": len(articles),
            "with_sentiment": len(sentiments),
            "without_sentiment": len(articles) - len(sentiments),
            "sentiment_distribution": sentiment_counts,
            "avg_text_length": sum(text_lengths) / len(text_lengths) if text_lengths else 0,
            "min_text_length": min(text_lengths) if text_lengths else 0,
            "max_text_length": max(text_lengths) if text_lengths else 0,
        }
