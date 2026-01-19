#!/usr/bin/env python
"""
Main Entry Point for Sentiment Analysis Pipeline.

This is the main file that orchestrates the complete sentiment analysis workflow.
Run this file to perform sentiment analysis on your data.

Usage:
    python main.py                          # Run with default settings
    python main.py --input data/raw/myfile.json  # Specify input file
    python main.py --mock                   # Use mock predictor (no API)
    python main.py --preprocess-only        # Only preprocess, no prediction
    python main.py --help                   # Show help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import PipelineConfig
from src.pipeline import SentimentAnalysisPipeline, BatchProcessor
from src.preprocessing import DataPreprocessor


def setup_logging(verbose: bool = False) -> None:
    """Configure logging for the application."""
    level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('logs/pipeline.log', mode='a', encoding='utf-8'),
        ]
    )


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Sentiment Analysis Pipeline using GPT-5.2',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --input data/processed/testset_with_sentiment.json
  python main.py --mock --input data/raw/MSD_all_data.json
  python main.py --preprocess-only
  python main.py --batch-size 10 --concurrent 5
        """
    )
    
    parser.add_argument(
        '--input', '-i',
        type=str,
        help='Path to input JSON file with articles'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        help='Path to save output predictions'
    )
    
    parser.add_argument(
        '--mock',
        action='store_true',
        help='Use mock predictor instead of GPT-5.2 (for testing without API)'
    )
    
    parser.add_argument(
        '--preprocess-only',
        action='store_true',
        help='Only run preprocessing, skip prediction and evaluation'
    )
    
    parser.add_argument(
        '--skip-preprocess',
        action='store_true',
        help='Skip preprocessing step'
    )
    
    parser.add_argument(
        '--skip-eval',
        action='store_true',
        help='Skip evaluation step'
    )
    
    parser.add_argument(
        '--batch-size', '-b',
        type=int,
        default=5,
        help='Number of articles per batch (default: 5)'
    )
    
    parser.add_argument(
        '--concurrent', '-c',
        type=int,
        default=1,
        help='Number of concurrent batch processors (default: 1 for rate limit safety)'
    )
    
    parser.add_argument(
        '--max-articles',
        type=int,
        default=1000,
        help='Maximum number of articles to process (default: 1000)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    parser.add_argument(
        '--api-key',
        type=str,
        help='API key (or set OPENAI_API_KEY/ANTHROPIC_API_KEY/GOOGLE_API_KEY environment variable)'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        choices=['gpt', 'claude', 'gemini'],
        default='gpt',
        help='LLM provider to use (default: gpt)'
    )
    
    parser.add_argument(
        '--company',
        type=str,
        default='MSD',
        help='Target company for sentiment analysis (default: MSD)'
    )
    
    return parser.parse_args()


def run_preprocess_only(config: PipelineConfig) -> None:
    """Run preprocessing only."""
    print("\n" + "=" * 60)
    print("PREPROCESSING ALL RAW DATA FILES")
    print("=" * 60)
    
    preprocessor = DataPreprocessor(config)
    results = preprocessor.preprocess_directory()
    
    print("\nPreprocessing Results:")
    print("-" * 40)
    
    total_articles = 0
    for filename, articles in results.items():
        print(f"  {filename}: {len(articles)} articles")
        total_articles += len(articles)
        
        # Print statistics
        stats = preprocessor.get_statistics(articles)
        if stats.get('sentiment_distribution'):
            print(f"    Distribution: {stats['sentiment_distribution']}")
    
    print("-" * 40)
    print(f"Total: {total_articles} articles processed")
    print("=" * 60 + "\n")


def run_full_pipeline(args: argparse.Namespace, config: PipelineConfig) -> None:
    """Run the full sentiment analysis pipeline."""
    # Update config with command line args
    if args.api_key:
        if args.model == 'gpt':
            config.openai.openai_api_key = args.api_key
        elif args.model == 'claude':
            config.openai.anthropic_api_key = args.api_key
        elif args.model == 'gemini':
            config.openai.google_api_key = args.api_key
    
    # Set model provider
    if args.model == 'gpt':
        config.openai.model_provider = "openai"
        config.openai.model_name = "gpt-5.2"
    elif args.model == 'claude':
        config.openai.model_provider = "claude"
        config.openai.model_name = "claude-3-5-sonnet-20241022"
    elif args.model == 'gemini':
        config.openai.model_provider = "gemini"
        config.openai.model_name = "gemini-2.0-flash-exp"
    
    config.openai.batch_size = args.batch_size
    config.openai.max_concurrent_batches = args.concurrent
    if hasattr(args, 'max_articles'):
        config.openai.max_articles_per_run = args.max_articles
    
    # Create pipeline
    pipeline = SentimentAnalysisPipeline(
        config=config,
        use_mock_predictor=args.mock
    )
    
    # Determine input file
    if args.input:
        input_file = Path(args.input)
        if not input_file.exists():
            # Try to find in standard locations
            input_file = config.paths.data_dir / args.input
            if not input_file.exists():
                print(f"Error: Input file not found: {args.input}")
                sys.exit(1)
    else:
        # Default to test set with sentiment
        input_file = config.paths.processed_data_dir / "testset_with_sentiment.json"
        if not input_file.exists():
            print("Error: No input file specified and default test set not found.")
            print("Use --input to specify an input file.")
            sys.exit(1)
    
    print(f"\nUsing input file: {input_file}")
    
    # Determine output file
    output_file = None
    if args.output:
        output_file = Path(args.output)
    
    # Run pipeline
    result = pipeline.run(
        input_file=input_file,
        skip_preprocessing=args.skip_preprocess,
        skip_evaluation=args.skip_eval,
    )
    
    # Save predictions if output specified
    if output_file:
        pipeline.save_predictions(result.articles, output_file)
    
    return result


def main() -> None:
    """Main entry point."""
    args = parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    
    # Create config
    config = PipelineConfig()
    
    # Set target company if specified
    if args.company:
        config.sentiment.target_company = args.company
    
    # Ensure log directory exists
    config.paths.logs_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("SENTIMENT ANALYSIS PIPELINE")
    print("=" * 60)
    print(f"Target Company: {config.sentiment.target_company}")
    print(f"Mode: {'Mock Predictor' if args.mock else 'GPT-5.2'}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Concurrent Batches: {args.concurrent}")
    print("=" * 60 + "\n")
    
    try:
        if args.preprocess_only:
            run_preprocess_only(config)
        else:
            run_full_pipeline(args, config)
            
        print("\n✅ Pipeline completed successfully!")
        
    except KeyboardInterrupt:
        print("\n\n⚠️ Pipeline interrupted by user.")
        sys.exit(1)
    except Exception as e:
        logging.exception("Pipeline failed")
        print(f"\n❌ Pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
