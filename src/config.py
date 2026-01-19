"""
Configuration module for Sentiment Analysis Pipeline.
Contains all configurable parameters and settings.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


@dataclass
class PathConfig:
    """Configuration for file paths."""
    base_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    
    @property
    def data_dir(self) -> Path:
        return self.base_dir / "data"
    
    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"
    
    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"
    
    @property
    def splits_dir(self) -> Path:
        return self.data_dir / "splits"
    
    @property
    def results_dir(self) -> Path:
        return self.base_dir / "results"
    
    @property
    def evaluations_dir(self) -> Path:
        return self.results_dir / "evaluations"
    
    @property
    def visualizations_dir(self) -> Path:
        return self.results_dir / "visualizations"
    
    @property
    def reports_dir(self) -> Path:
        return self.results_dir / "reports"
    
    @property
    def models_dir(self) -> Path:
        return self.base_dir / "models"
    
    @property
    def logs_dir(self) -> Path:
        return self.base_dir / "logs"


@dataclass
class SentimentConfig:
    """Configuration for sentiment analysis."""
    labels: List[str] = field(default_factory=lambda: ["slecht", "neutraal", "goed"])
    target_company: str = "MSD"  # Company to analyze sentiment for (e.g., "MSD", "Cola", etc.)
    
    @property
    def label_to_id(self) -> dict:
        return {label: idx for idx, label in enumerate(self.labels)}
    
    @property
    def id_to_label(self) -> dict:
        return {idx: label for idx, label in enumerate(self.labels)}
    
    @property
    def num_labels(self) -> int:
        return len(self.labels)


@dataclass
class OpenAIConfig:
    """Configuration for LLM API (supports OpenAI, Claude, Gemini)."""
    # API Keys
    openai_api_key: Optional[str] = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    anthropic_api_key: Optional[str] = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY"))
    google_api_key: Optional[str] = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY"))
    
    # Model Configuration
    model_provider: str = "openai"  # Options: "openai", "claude", "gemini"
    model_name: str = "gpt-5.2"  # or "claude-3-5-sonnet-20241022" or "gemini-2.0-flash-exp"
    max_completion_tokens: int = 100  # Max tokens in response
    temperature: float = 0.0  # Low temperature for consistent results
    
    # Batch Processing
    batch_size: int = 2  # Number of articles per batch
    max_concurrent_batches: int = 1  # Sequential processing to avoid rate limits
    max_articles_per_run: int = 100  # Cap total articles per run
    delay_between_batches: float = 2.0  # Delay in seconds between batches
    timeout: int = 60  # API timeout in seconds
    max_retries: int = 3  # Number of retries for failed requests
    
    # Confidence Threshold
    use_confidence_threshold: bool = True  # Whether to use confidence filtering
    confidence_threshold: float = 0.90  # Minimum confidence score (0.0-1.0)
    
    @property
    def api_key(self) -> Optional[str]:
        """Get the appropriate API key based on provider."""
        if self.model_provider == "openai":
            return self.openai_api_key
        elif self.model_provider == "claude":
            return self.anthropic_api_key
        elif self.model_provider == "gemini":
            return self.google_api_key
        return None
    
    def get_system_prompt(self, target_company: Optional[str] = None) -> str:
        """Get system prompt for the specified company."""
        company = target_company or "Coca-Cola"
        return f"""Je bent een expert in het analyseren van kernboodschappen in Nederlandstalige nieuwsartikelen over {company}.

De analyse van de kernboodschap registreert hoe de kernboodschap van het merk, product of de dienst wordt overgenomen in het nieuwsbericht. Voor {company} kan je het volgende aanhouden:
Breed/gevarieerd aanbod van niet-alcoholische dranken, actieve en gezonde leefstijl, verantwoorde marketing, duurzaamheid van verpakkingen en productie, maatschappelijk ondernemen. De kernboodschap gaat over het gevoel dat het merk uitstraalt ('the real thing', gezellige witte kerst, verlichte vrachtwagens, verfrissende dorstlesser ed.).

Je taak is om te bepalen hoe de kernboodschap van {company} wordt overgenomen in het artikel:

- goed: De kernboodschap is GOED wanneer er over een campagne of persbericht wordt gesproken of wanneer de kernwaarde(n) duidelijk in het nieuwsbericht worden genoemd.

- neutraal: De kernboodschap is NEUTRAAL wanneer het gaat om feitelijke berichtgeving waarin niet gesproken wordt over de kernwaarden van de klant.

- slecht: De kernboodschap is SLECHT wanneer een tegenstrijdige boodschap of kernwaarde genoemd wordt.

LET OP: Focus op hoe de kernboodschap van {company} wordt overgenomen, niet op het algemene onderwerp van het artikel.

Antwoord in het volgende formaat:
Kernboodschap: [slecht/neutraal/goed]
Betrouwbaarheidsscore: [0-100]

De betrouwbaarheidsscore geeft aan hoe zeker je bent van je classificatie (0 = helemaal niet zeker, 100 = volledig zeker).
Geen uitleg, alleen het bovenstaande formaat."""
    
    @property
    def system_prompt(self) -> str:
        """Get default system prompt using MSD as target company."""
        return self.get_system_prompt("MSD")


@dataclass
class PreprocessConfig:
    """Configuration for data preprocessing."""
    fix_backslashes: bool = True
    fix_quotations: bool = True
    fix_newlines: bool = True
    min_text_length: int = 50  # Minimum text length in characters
    max_text_length: int = 10000  # Maximum text length in characters


@dataclass
class EvaluationConfig:
    """Configuration for model evaluation."""
    save_predictions: bool = True
    save_detailed_report: bool = True
    save_confusion_matrix: bool = True
    generate_visualizations: bool = True


@dataclass
class PipelineConfig:
    """Main configuration class that combines all configs."""
    paths: PathConfig = field(default_factory=PathConfig)
    sentiment: SentimentConfig = field(default_factory=SentimentConfig)
    openai: OpenAIConfig = field(default_factory=OpenAIConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    
    def __post_init__(self):
        """Ensure all directories exist."""
        self._create_directories()
    
    def _create_directories(self):
        """Create necessary directories if they don't exist."""
        directories = [
            self.paths.data_dir,
            self.paths.raw_data_dir,
            self.paths.processed_data_dir,
            self.paths.splits_dir,
            self.paths.results_dir,
            self.paths.evaluations_dir,
            self.paths.visualizations_dir,
            self.paths.reports_dir,
            self.paths.models_dir,
            self.paths.logs_dir,
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


# Global config instance
config = PipelineConfig()
