import pandas as pd
import nltk
import re
import pickle
import os
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from typing import List, Dict, Any
from tqdm import tqdm
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextPreprocessor:
    def __init__(self, preserve_numbers: bool = True, min_token_length: int = 2):
        self.preserve_numbers = preserve_numbers
        self.min_token_length = min_token_length

        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('wordnet', quiet=True)
            self.stop_words = set(stopwords.words('english'))
            self.lemmatizer = WordNetLemmatizer()
            logger.info("NLTK resources initialized successfully")
        except Exception as e:
            logger.warning(f"NLTK initialization warning: {e}")
            self.stop_words = set([
                'the', 'a', 'an', 'in', 'on', 'at', 'and', 'or', 'but',
                'is', 'are', 'was', 'were', 'to', 'of', 'for', 'with', 'by',
                'this', 'that', 'it', 'as', 'be', 'have', 'has', 'had'
            ])
            self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text: str) -> str:
        if pd.isna(text) or text is None:
            return ""

        try:
            text = str(text).lower().strip()
            if not text:
                return ""

            # Remove URLs and HTML tags
            text = re.sub(r'https?://\S+|www\.\S+', '', text)
            text = re.sub(r'<.*?>', '', text)

            if self.preserve_numbers:
                text = re.sub(r'[^a-zA-Z0-9\s\.\?\!,\-]', '', text)
            else:
                text = re.sub(r'[^a-zA-Z\s\.\?\!,\-]', '', text)

            text = re.sub(r'\s+', ' ', text).strip()
            return text
        except Exception as e:
            logger.error(f"Text cleaning error: {e}")
            return ""

    def preprocess_document(self, text: str, for_embedding: bool = True) -> str:
        try:
            text = self.clean_text(text)
            if not text:
                return ""

            tokens = word_tokenize(text)
            processed_tokens = []
            for token in tokens:
                if len(token) >= self.min_token_length and token not in self.stop_words:
                    lemma = self.lemmatizer.lemmatize(token)
                    processed_tokens.append(lemma)

            result = ' '.join(processed_tokens)

            if for_embedding and len(result) > 500:
                result = result[:500]

            return result
        except Exception as e:
            logger.error(f"Document preprocessing error: {e}")
            return ""

    def load_dataset(self, file_path: str):
        logger.info(f"Loading dataset from {file_path}")

        if not os.path.exists(file_path):
            logger.error(f"Dataset file not found: {file_path}")
            return None

        try:
            df = pd.read_json(file_path, lines=True)
            logger.info(f"Successfully loaded dataset with {len(df)} rows")
            return df
        except Exception as e:
            logger.warning(f"JSONL reading failed: {e}. Trying JSON array...")
            try:
                df = pd.read_json(file_path)
                logger.info(f"Successfully loaded JSON array with {len(df)} rows")
                return df
            except Exception as e2:
                logger.error(f"All loading methods failed: {e2}")
                return None

    def process_dataset(self, file_path: str, save_path: str, max_docs: int = 3000) -> List[Dict[str, Any]]:
        df = self.load_dataset(file_path)
        if df is None:
            logger.error("Could not load dataset. Creating sample data...")
            return self._create_sample_data(save_path)

        if len(df) > max_docs:
            df = df.head(max_docs)
            logger.info(f"Limited to {max_docs} documents for processing")

        processed_articles = []
        successful = 0

        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing articles"):
            try:
                # Extract fields
                headline = row.get('headline', '')
                description = row.get('short_description', '')

                if not headline and not description:
                    continue

                content = f"{headline} {description}".strip()
                processed_content = self.preprocess_document(content, for_embedding=True)

                if not processed_content:
                    continue

                article = {
                    'id': idx,
                    'original_headline': headline,
                    'original_content': content,
                    'processed_content': processed_content,
                    'category': row.get('category', 'unknown'),
                    'authors': row.get('authors', 'unknown'),
                    'date': row.get('date', 'unknown'),
                    'link': row.get('link', '')
                }
                processed_articles.append(article)
                successful += 1

            except Exception as e:
                logger.warning(f"Error processing row {idx}: {e}")
                continue

        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'wb') as f:
                pickle.dump(processed_articles, f)
            logger.info(f"✅ Successfully processed {successful}/{len(df)} articles. Saved to {save_path}")
        except Exception as e:
            logger.error(f"Error saving processed data: {e}")

        return processed_articles

    def _create_sample_data(self, save_path: str) -> List[Dict[str, Any]]:
        logger.info("Creating sample dataset for demonstration...")

        sample_articles = [
            {
                'id': 0,
                'original_headline': 'Global Climate Summit Reaches Historic Agreement',
                'original_content': 'World leaders from 195 countries have agreed on ambitious climate targets at the recent global summit in Paris. The agreement focuses on reducing carbon emissions by 50% by 2030 and achieving net-zero by 2050.',
                'processed_content': 'global climate summit reach historic agreement world leader country agree ambitious climate target recent global summit paris agreement focus reducing carbon emission by 2030 achieving netzero by 2050',
                'category': 'ENVIRONMENT',
                'authors': 'Reuters International',
                'date': '2023-11-15',
                'link': ''
            },
            {
                'id': 1,
                'original_headline': 'Tech Giants Announce Comprehensive AI Safety Framework',
                'original_content': 'Major technology companies including Google, Microsoft, and OpenAI have jointly announced a comprehensive safety framework for artificial intelligence development.',
                'processed_content': 'tech giant announce comprehensive ai safety framework major technology company including google microsoft openai jointly announce comprehensive safety framework artificial intelligence development',
                'category': 'TECHNOLOGY',
                'authors': 'AP Technology',
                'date': '2023-11-14',
                'link': ''
            },
            {
                'id': 2,
                'original_headline': 'Economic Recovery Exceeds Expectations with 4.2% GDP Growth',
                'original_content': 'Recent economic indicators show strong signs of recovery with GDP growth exceeding expectations at 4.2% in the last quarter. Unemployment rates have dropped to 3.8%.',
                'processed_content': 'economic recovery exceed expectation gdp growth recent economic indicator show strong sign recovery gdp growth exceeding expectation last quarter unemployment rate have dropped',
                'category': 'BUSINESS',
                'authors': 'Bloomberg Economics',
                'date': '2023-11-13',
                'link': ''
            }
        ]

        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'wb') as f:
                pickle.dump(sample_articles, f)
            logger.info("✅ Sample data created successfully")
        except Exception as e:
            logger.error(f"Error saving sample data: {e}")

        return sample_articles
