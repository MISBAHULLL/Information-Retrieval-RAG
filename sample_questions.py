#!/usr/bin/env python3
"""Script untuk menampilkan contoh pertanyaan berdasarkan dataset"""

import pickle

# Load processed articles
with open('data/processed/processed_articles.pkl', 'rb') as f:
    articles = pickle.load(f)

print("=" * 60)
print("CONTOH PERTANYAAN BERDASARKAN DATASET")
print("=" * 60)

# Group by category
categories = {}
for article in articles:
    cat = article['category']
    if cat not in categories:
        categories[cat] = []
    categories[cat].append(article)

# Show categories and sample headlines
print(f"\nTotal: {len(articles)} artikel dalam {len(categories)} kategori\n")

for cat, arts in list(categories.items())[:15]:
    print(f"### {cat} ({len(arts)} artikel)")
    for art in arts[:2]:
        headline = art['original_headline'][:80]
        print(f"  - {headline}")
    print()

print("=" * 60)
print("PERTANYAAN YANG BISA DITANYAKAN:")
print("=" * 60)

# Generate sample questions based on headlines
for cat, arts in list(categories.items())[:10]:
    art = arts[0]
    headline = art['original_headline']
    
    # Extract key words
    words = headline.split()[:5]
    key_phrase = ' '.join(words)
    
    print(f"\n[{cat}]")
    print(f"  Headline: {headline[:70]}...")
    print(f"  Pertanyaan: Tell me about {key_phrase}")
    print(f"  Pertanyaan: What happened with {words[0]} {words[1] if len(words)>1 else ''}?")
