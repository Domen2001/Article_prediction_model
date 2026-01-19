#!/usr/bin/env python
"""
Preprocess Cola data and create versions with and without sentiment.
Similar to the testset processing.
"""
import sys
import json
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from src.preprocessing import DataPreprocessor
from src.config import PipelineConfig

def main():
    print("=" * 60)
    print("PREPROCESSING COLA DATA")
    print("=" * 60)
    
    # Setup config
    config = PipelineConfig()
    config.sentiment.target_company = "Cola"  # Set target company to Cola
    
    # Setup preprocessor
    preprocessor = DataPreprocessor(config)
    
    # Input file
    input_file = config.paths.raw_data_dir / "cola_2025.json"
    
    if not input_file.exists():
        print(f"ERROR: Input file not found: {input_file}")
        return
    
    print(f"\nInput file: {input_file}")
    print(f"File size: {input_file.stat().st_size / (1024*1024):.2f} MB")
    
    # Preprocess
    print("\nPreprocessing articles...")
    try:
        articles = preprocessor.preprocess_file(input_file)
        print(f"Successfully preprocessed {len(articles)} articles")
    except Exception as e:
        print(f"ERROR during preprocessing: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Create output directory
    output_dir = config.paths.processed_data_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save version WITH sentiment
    output_with_sentiment = output_dir / "cola_with_sentiment.json"
    print(f"\nSaving articles WITH sentiment to: {output_with_sentiment}")
    
    articles_with_sentiment = []
    for article in articles:
        # Only include articles that have a sentiment value
        if article.true_sentiment:
            articles_with_sentiment.append({
                "id": article.id,
                "title": article.title,
                "text": article.text,
                "sentiment": article.true_sentiment,
                "date_publication": article.date_publication
            })
    
    with open(output_with_sentiment, 'w', encoding='utf-8') as f:
        json.dump(articles_with_sentiment, f, ensure_ascii=False, indent=2)
    
    print(f"Saved {len(articles_with_sentiment)} articles with sentiment")
    
    # Save version WITHOUT sentiment
    output_without_sentiment = output_dir / "cola_without_sentiment.json"
    print(f"\nSaving articles WITHOUT sentiment to: {output_without_sentiment}")
    
    articles_without_sentiment = []
    for article in articles:
        articles_without_sentiment.append({
            "id": article.id,
            "title": article.title,
            "text": article.text,
            "date_publication": article.date_publication
        })
    
    with open(output_without_sentiment, 'w', encoding='utf-8') as f:
        json.dump(articles_without_sentiment, f, ensure_ascii=False, indent=2)
    
    print(f"Saved {len(articles_without_sentiment)} articles without sentiment")
    
    # Print statistics
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"\nTotal articles: {len(articles)}")
    print(f"Output files:")
    print(f"  - {output_with_sentiment}")
    print(f"  - {output_without_sentiment}")
    
    # Show some statistics
    text_lengths = [len(a.text) for a in articles]
    if text_lengths:
        print(f"\nText length statistics:")
        print(f"  - Min: {min(text_lengths)} characters")
        print(f"  - Max: {max(text_lengths)} characters")
        print(f"  - Average: {sum(text_lengths)/len(text_lengths):.0f} characters")
    
    # Count sentiments if present
    sentiments = [a.true_sentiment for a in articles if a.true_sentiment]
    if sentiments:
        from collections import Counter
        sentiment_counts = Counter(sentiments)
        print(f"\nSentiment distribution:")
        for sentiment, count in sentiment_counts.items():
            print(f"  - {sentiment}: {count} ({count/len(sentiments)*100:.1f}%)")
    
    print("\n" + "=" * 60 + "\n")

if __name__ == "__main__":
    main()
