# Sentiment Analysis Pipeline

A comprehensive OOP-based sentiment analysis pipeline for Dutch news articles using OpenAI's GPT-5.2 model.

## 🎯 Overview

This pipeline performs sentiment analysis on Dutch news articles, classifying them into three categories:
- **slecht** (bad/negative)
- **neutraal** (neutral)
- **goed** (good/positive)

## 📁 Project Structure

```
Prediction_models/
├── src/                          # Source code (OOP modules)
│   ├── __init__.py              # Package exports
│   ├── config.py                # Configuration classes
│   ├── models.py                # Data models (Article, Batch, etc.)
│   ├── preprocessing.py         # Data preprocessing pipeline
│   ├── predictor.py             # GPT-5.2 sentiment predictor
│   ├── evaluation.py            # Metrics and report generation
│   ├── pipeline.py              # Main pipeline orchestrator
│   └── main.py                  # Entry point / CLI
├── data/
│   ├── raw/                     # Raw input JSON files
│   ├── processed/               # Preprocessed data
│   └── splits/                  # Train/validation splits
├── preprocess_data/             # Legacy preprocessing scripts
├── results/
│   ├── evaluations/             # Evaluation metrics JSON
│   ├── reports/                 # Generated text reports
│   └── visualizations/          # Charts and plots
├── models/                      # Saved model files
├── logs/                        # Pipeline logs
├── select_first_n_objects.py    # 🆕 Create test datasets
├── filter_by_confidence.py      # 🆕 Filter by confidence threshold
├── test_thresholds.py           # 🆕 Compare multiple thresholds
├── example_confidence_threshold.py  # 🆕 Usage example
├── run_complete_workflow.py     # 🆕 Complete workflow demo
├── QUICK_REFERENCE.md           # 🆕 Quick reference guide
├── CONFIDENCE_THRESHOLD_GUIDE.md # 🆕 Detailed feature guide
├── IMPLEMENTATION_SUMMARY.md    # 🆕 Technical implementation
└── README.md                    # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r text_files/requirements.txt
```

Required packages:
- `openai` - For GPT-5.2 API
- `scikit-learn` - For evaluation metrics
- `numpy` - For numerical operations
- `matplotlib` / `seaborn` - For visualizations (optional)

### 2. Set Up OpenAI API Key

Set your OpenAI API key as an environment variable:

```bash
# Windows (PowerShell)
$env:OPENAI_API_KEY = "your-api-key-here"

# Linux/Mac
export OPENAI_API_KEY="your-api-key-here"
```

Or pass it directly via command line:
```bash
python src/main.py --api-key "your-api-key-here"
```

### 3. Configure Confidence Threshold (Optional)

The pipeline now supports confidence-based filtering. Edit `src/config.py`:

```python
@dataclass
class OpenAIConfig:
    # Confidence Threshold
    use_confidence_threshold: bool = True  # Enable/disable confidence filtering
    confidence_threshold: float = 0.90     # Minimum confidence (90%)
```

When enabled, the AI provides a "betrouwbaarheidsscore" (confidence score) for each prediction. The evaluation report will show:
- How many predictions meet the threshold
- Accuracy of high-confidence predictions vs. all predictions
- This helps improve overall quality by focusing on reliable predictions

### 4. Run the Pipeline

```bash
# Run with default settings (uses test dataset)
python src/main.py

# Run with specific input file
python src/main.py --input data/processed/testset_with_sentiment.json

# Run with mock predictor (no API calls - for testing)
python src/main.py --mock

# Only preprocess data (no predictions)
python src/main.py --preprocess-only
```

## 📖 Usage Examples

### Basic Usage

```python
from src import SentimentAnalysisPipeline, PipelineConfig
from pathlib import Path

# Create pipeline with default config
pipeline = SentimentAnalysisPipeline()

# Run on a file
result = pipeline.run(input_file=Path("data/processed/testset_with_sentiment.json"))

# Check results
print(f"Accuracy: {result.metrics.accuracy:.2%}")
print(f"Processed: {len(result.articles)} articles")
```

### Custom Configuration

```python
from src import PipelineConfig, SentimentAnalysisPipeline

# Create custom config
config = PipelineConfig()
config.openai.batch_size = 10  # Process 10 articles per batch
config.openai.max_concurrent_batches = 5  # 5 parallel batches

# Create pipeline with custom config
pipeline = SentimentAnalysisPipeline(config=config)
result = pipeline.run(input_file=Path("data/raw/mydata.json"))
```

### Testing Without API (Mock Mode)

```python
from src import SentimentAnalysisPipeline

# Use mock predictor for testing
pipeline = SentimentAnalysisPipeline(use_mock_predictor=True)
result = pipeline.run(input_file=Path("data/processed/testset_with_sentiment.json"))
```

### Preprocessing Only

```python
from src import DataPreprocessor

preprocessor = DataPreprocessor()

# Preprocess a single file
articles = preprocessor.preprocess_file(
    input_path=Path("data/raw/mydata.json"),
    output_path=Path("data/processed/mydata_clean.json")
)

# Preprocess all files in raw directory
all_results = preprocessor.preprocess_directory()
```

### Custom Evaluation

```python
from src import Evaluator

evaluator = Evaluator()

# Evaluate predictions
metrics = evaluator.evaluate(articles)

# Generate full report with visualizations
metrics, saved_files = evaluator.evaluate_and_report(articles)
print(f"Report saved to: {saved_files['report']}")
```

## 🔧 Command Line Options

```
usage: main.py [-h] [--input INPUT] [--output OUTPUT] [--mock]
               [--preprocess-only] [--skip-preprocess] [--skip-eval]
               [--batch-size BATCH_SIZE] [--concurrent CONCURRENT]
               [--verbose] [--api-key API_KEY]

Options:
  -h, --help            Show help message
  -i, --input INPUT     Path to input JSON file
  -o, --output OUTPUT   Path to save predictions
  --mock                Use mock predictor (no API calls)
  --preprocess-only     Only run preprocessing
  --skip-preprocess     Skip preprocessing step
  --skip-eval           Skip evaluation step
  -b, --batch-size N    Articles per batch (default: 5)
  -c, --concurrent N    Concurrent batch processors (default: 3)
  -v, --verbose         Enable verbose logging
  --api-key KEY         OpenAI API key
```

## 📊 Input Data Format

Input JSON files should be arrays of objects with the following structure:

```json
[
  {
    "title": "Article Title",
    "textversion": "Article text content...",
    "sentiment": "neutraal"  // Optional: for evaluation
  }
]
```

## 📈 Output

The pipeline generates:

1. **Predictions JSON** - Articles with predicted sentiments and confidence scores
2. **Metrics JSON** - Detailed evaluation metrics including high-confidence analysis
3. **Text Report** - Human-readable summary with confidence breakdown
4. **Visualizations** - Confusion matrix, metrics charts

Example metrics output with confidence threshold:
```
EVALUATION SUMMARY
==================================================
Accuracy: 0.7000 (70.00%)
Macro F1: 0.6823
Samples:  100
Correct:  70
==================================================

CONFIDENCE THRESHOLD ANALYSIS
--------------------------------------------------
Confidence Threshold: 90%

High Confidence (>= 90%):
  Count:     65 (65.0% of total)
  Correct:   60
  Accuracy:  0.9231 (92.31%)

Low Confidence (< 90%):
  Count:     35 (35.0% of total)

💡 Insight: By using only high-confidence predictions, we can achieve
   92.31% accuracy on 65 articles
   (compared to 70.00% on all 100 articles)
==================================================
```

### Filtering High-Confidence Predictions

Use the `filter_by_confidence.py` script to extract only high-confidence predictions:

```bash
# Filter with default 90% threshold
python filter_by_confidence.py results/predictions.json results/high_confidence.json

# Use custom threshold (e.g., 85%)
python filter_by_confidence.py results/predictions.json results/high_confidence.json -t 0.85

# Select first N articles for testing
python select_first_n_objects.py data/processed/cola_without_sentiment.json data/processed/cola_test_10.json 10
```

## 🏗️ Architecture

The pipeline follows OOP principles with clear separation of concerns:

- **Config** (`config.py`) - All configuration in dataclasses
- **Models** (`models.py`) - Data classes for articles, batches, results
- **Preprocessing** (`preprocessing.py`) - Text cleaning pipeline
- **Predictor** (`predictor.py`) - GPT-5.2 API interface with batching
- **Evaluation** (`evaluation.py`) - Metrics calculation and reporting
- **Pipeline** (`pipeline.py`) - Main orchestrator

## ⚙️ Configuration

Key configuration options in `config.py`:

```python
@dataclass
class OpenAIConfig:
    model_name: str = "gpt-5.2"
    batch_size: int = 5          # Articles per batch
    max_concurrent_batches: int = 3  # Parallel batches
    temperature: float = 0.0     # Deterministic output
    timeout: int = 60            # API timeout
    
    # Confidence Threshold Feature
    use_confidence_threshold: bool = True   # Enable confidence filtering
    confidence_threshold: float = 0.90      # Minimum confidence (90%)
```

### How Confidence Threshold Works

1. **AI Analysis**: For each article, the AI provides:
   - Sentiment classification (slecht/neutraal/goed)
   - Confidence score (0-100): How certain the AI is about its classification

2. **Threshold Filtering**: 
   - Articles with confidence >= 90% are marked as "high confidence"
   - Articles below the threshold are marked as "low confidence"

3. **Evaluation**:
   - Reports show accuracy for high-confidence predictions separately
   - Typically, high-confidence predictions are much more accurate
   - This allows you to trade coverage for precision

4. **Use Cases**:
   - **High-stakes decisions**: Use only high-confidence predictions (≥90%)
   - **Balanced approach**: Lower threshold to 80% for more coverage
   - **Maximum coverage**: Disable threshold (use all predictions)

## 🐛 Troubleshooting

### "OpenAI API key not found"
Set the `OPENAI_API_KEY` environment variable or pass via `--api-key`.

### "openai package not installed"
Run: `pip install openai`

### Rate Limiting
Reduce batch size and concurrent batches:
```bash
python src/main.py --batch-size 3 --concurrent 2
```

### Out of Memory
Use the BatchProcessor for large files:
```python
from src import SentimentAnalysisPipeline, BatchProcessor

pipeline = SentimentAnalysisPipeline()
processor = BatchProcessor(pipeline)
result = processor.process_large_file(
    input_file=Path("large_file.json"),
    batch_size=50
)
```

## 🎯 Confidence Threshold Feature

**NEW**: The pipeline now includes a confidence threshold feature to improve prediction quality.

### Quick Start with Confidence Threshold

```bash
# 1. Try the complete workflow
python run_complete_workflow.py

# 2. Or run example with default 90% threshold
python example_confidence_threshold.py

# 3. Test multiple thresholds to find optimal
python test_thresholds.py results/reports/predictions_*.json -t 0.85 0.90 0.95
```

### Key Benefits

- **Improved Accuracy**: ~90%+ accuracy on high-confidence predictions (vs ~70% overall)
- **Transparency**: Know which predictions are reliable
- **Flexible**: Adjust threshold based on your use case (85%-95%)
- **No Extra Cost**: Confidence score included in same API call

### Documentation

- **🚀 Quick Start**: See [QUICK_REFERENCE.md](QUICK_REFERENCE.md)
- **📖 Detailed Guide**: See [CONFIDENCE_THRESHOLD_GUIDE.md](CONFIDENCE_THRESHOLD_GUIDE.md)
- **🔧 Implementation**: See [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md)

### Example Output

```
CONFIDENCE THRESHOLD ANALYSIS
High Confidence (>= 90%):
  Count:     65 articles (65.0% of total)
  Accuracy:  92.31%
  
💡 +22% accuracy improvement vs. using all predictions
```

## 📝 License

This project is for internal use.

## 🤝 Contributing

1. Follow the existing OOP structure
2. Add docstrings to all classes and methods
3. Update this README for new features
