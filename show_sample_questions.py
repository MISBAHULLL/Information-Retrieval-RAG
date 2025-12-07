#!/usr/bin/env python3
"""Show sample questions from the dataset"""

import pickle
import random

# Load processed articles
with open('data/processed/processed_articles.pkl', 'rb') as f:
    articles = pickle.load(f)

print("Sample Questions You Can Ask:")
print("=" * 60)

# Get diverse categories
categories = {}
for article in articles:
    cat = article['category']
    if cat not in categories:
        categories[cat] = []
    categories[cat].append(article)

# Show samples from each category
for cat, arts in list(categories.items())[:5]:
    sample = random.choice(arts)
    headline = sample['original_headline']
    
    print(f"\nCategory: {cat}")
    print(f"Headline: {headline}")
    print(f"Sample questions:")
    print(f"  - What is this article about?")
    print(f"  - Tell me about {headline.split()[0:3]}")
    print(f"  - What happened in {cat.lower()}?")

print("\n" + "=" * 60)
print("\nGeneral questions you can try:")
print("  - What are the latest news?")
print("  - Tell me about technology news")
print("  - What happened in politics?")
print("  - Give me business updates")
print("  - What's new in entertainment?")
