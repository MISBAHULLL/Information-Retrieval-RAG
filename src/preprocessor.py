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

class OptimizedTextPreprocessor:
    def __init__(self, preserve_numbers: bool = True, min_token_length: int = 2):
        """
        Initialize optimized preprocessor

        Args:
            preserve_numbers: Whether to keep numbers in text (important for news)
            min_token_length: Minimum length of tokens to keep
        """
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
            # Extended fallback stopwords
            self.stop_words = set([
                'the', 'a', 'an', 'in', 'on', 'at', 'and', 'or', 'but',
                'is', 'are', 'was', 'were', 'to', 'of', 'for', 'with', 'by',
                'this', 'that', 'it', 'as', 'be', 'have', 'has', 'had'
            ])
            self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text: str) -> str:
        """Clean and normalize text while preserving important information"""
        if pd.isna(text) or text is None:
            return ""

        try:
            text = str(text).lower().strip()
            if not text:
                return ""

            # Remove URLs
            text = re.sub(r'https?://\S+|www\.\S+', '', text)

            # Remove HTML tags
            text = re.sub(r'<.*?>', '', text)

            if self.preserve_numbers:
                # Keep letters, numbers, and basic punctuation
                text = re.sub(r'[^a-zA-Z0-9\s\.\?\!,\-]', '', text)
            else:
                # Remove numbers as well
                text = re.sub(r'[^a-zA-Z\s\.\?\!,\-]', '', text)

            # Remove extra whitespace and newlines
            text = re.sub(r'\s+', ' ', text).strip()

            return text
        except Exception as e:
            logger.error(f"Text cleaning error: {e}")
            return ""

    def preprocess_document(self, text: str, for_embedding: bool = True) -> str:
        """
        Preprocess single document with optimization for embedding vs generation

        Args:
            text: Input text to preprocess
            for_embedding: Whether this text is for embedding (more aggressive cleaning)
                         or for generation (preserve more context)
        """
        try:
            text = self.clean_text(text)
            if not text:
                return ""

            # Tokenization
            tokens = word_tokenize(text)

            # Remove stopwords and short tokens, then lemmatize
            processed_tokens = []
            for token in tokens:
                # Keep tokens that meet length requirement and are not stopwords
                if len(token) >= self.min_token_length and token not in self.stop_words:
                    # Lemmatize (convert to base form)
                    lemma = self.lemmatizer.lemmatize(token)
                    processed_tokens.append(lemma)

            result = ' '.join(processed_tokens)

            # Additional cleaning for embedding
            if for_embedding and len(result) > 500:
                # Truncate very long texts for embedding efficiency
                result = result[:500]

            return result

        except Exception as e:
            logger.error(f"Document preprocessing error: {e}")
            return ""

    def load_dataset(self, file_path: str):
        """Load dataset with enhanced format support"""
        logger.info(f"Loading dataset from {file_path}")

        if not os.path.exists(file_path):
            logger.error(f"Dataset file not found: {file_path}")
            return None

        try:
            # Try reading as JSONL first (most common for this dataset)
            df = pd.read_json(file_path, lines=True)
            logger.info(f"Successfully loaded JSONL dataset with {len(df)} rows")
            return df
        except Exception as e:
            logger.warning(f"JSONL reading failed: {e}. Trying other formats...")

            try:
                # Try with different encoding
                df = pd.read_json(file_path, lines=True, encoding='utf-8')
                logger.info(f"Successfully loaded with UTF-8 encoding: {len(df)} rows")
                return df
            except Exception as e2:
                logger.warning(f"UTF-8 loading failed: {e2}. Trying JSON array...")

                try:
                    df = pd.read_json(file_path)
                    logger.info(f"Successfully loaded JSON array with {len(df)} rows")
                    return df
                except Exception as e3:
                    logger.error(f"All loading methods failed: {e3}")
                    return None

    def analyze_dataset(self, df):
        """Analyze dataset structure and content"""
        logger.info("Analyzing dataset structure...")

        # Check available columns
        available_columns = df.columns.tolist()
        logger.info(f"Available columns: {available_columns}")

        # Check for missing values
        missing_data = df.isnull().sum()
        logger.info(f"Missing values per column:\n{missing_data}")

        # Check data types
        logger.info(f"Data types:\n{df.dtypes}")

        return available_columns

    def process_dataset(self, file_path: str, save_path: str, max_docs: int = 3000) -> List[Dict[str, Any]]:
        """Process entire dataset with enhanced error handling and analysis"""
        df = self.load_dataset(file_path)
        if df is None:
            logger.error("Could not load dataset. Creating sample data...")
            return self._create_sample_data(save_path)

        # Analyze dataset first
        available_columns = self.analyze_dataset(df)

        # Limit dataset size for efficiency
        if len(df) > max_docs:
            df = df.head(max_docs)
            logger.info(f"Limited to {max_docs} documents for processing")

        processed_articles = []
        successful = 0
        skipped_empty = 0
        skipped_errors = 0

        # Determine content columns based on available columns
        content_columns = self._determine_content_columns(available_columns)
        logger.info(f"Using content columns: {content_columns}")

        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing articles"):
            try:
                # Extract content using determined columns
                content_parts = []
                for col in content_columns:
                    if col in row and pd.notna(row[col]) and row[col]:
                        content_parts.append(str(row[col]))

                if not content_parts:
                    skipped_empty += 1
                    continue

                content = " ".join(content_parts).strip()

                # Preprocess for embedding (more aggressive cleaning)
                processed_content = self.preprocess_document(content, for_embedding=True)

                if not processed_content:
                    skipped_empty += 1
                    continue

                # Create article with enhanced metadata
                article = {
                    'id': idx,
                    'original_headline': str(row.get('headline', row.get('title', ''))),
                    'original_content': content,
                    'processed_content': processed_content,
                    'category': str(row.get('category', 'unknown')),
                    'authors': str(row.get('authors', 'unknown')),
                    'date': str(row.get('date', 'unknown')),
                    'source': 'dataset'
                }

                # Add any additional available fields
                for field in ['link', 'url', 'source']:
                    if field in row and pd.notna(row[field]):
                        article[field] = str(row[field])

                processed_articles.append(article)
                successful += 1

            except Exception as e:
                logger.warning(f"Error processing row {idx}: {e}")
                skipped_errors += 1
                continue

        # Save processed data
        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'wb') as f:
                pickle.dump(processed_articles, f)

            logger.info(f"✅ Processing completed:")
            logger.info(f"   - Successfully processed: {successful} articles")
            logger.info(f"   - Skipped (empty content): {skipped_empty}")
            logger.info(f"   - Skipped (errors): {skipped_errors}")
            logger.info(f"   - Total saved: {len(processed_articles)}")
            logger.info(f"   - Saved to: {save_path}")

        except Exception as e:
            logger.error(f"Error saving processed data: {e}")

        return processed_articles

    def _determine_content_columns(self, available_columns: List[str]) -> List[str]:
        """Determine which columns to use for content based on available columns"""
        # Priority order for content columns
        content_priority = [
            ['headline', 'short_description'],
            ['title', 'description'],
            ['headline', 'summary'],
            ['title', 'summary'],
            ['headline'],
            ['title']
        ]

        for column_set in content_priority:
            if all(col in available_columns for col in column_set):
                return column_set

        # If no perfect match, use any available text columns
        text_columns = [col for col in available_columns if col in [
            'headline', 'title', 'short_description', 'description', 'summary', 'content'
        ]]

        if text_columns:
            return text_columns

        # Last resort: use all columns except obvious non-text ones
        non_text_columns = ['id', 'date', 'authors', 'link', 'url', 'category']
        return [col for col in available_columns if col not in non_text_columns]

    def _create_sample_data(self, save_path: str) -> List[Dict[str, Any]]:
        """Create enhanced sample data for demonstration"""
        logger.info("Creating enhanced sample dataset for demonstration...")

        sample_articles = [
            {
                'id': 0,
                'original_headline': 'Global Climate Summit Reaches Historic Agreement',
                'original_content': 'World leaders from 195 countries have agreed on ambitious climate targets at the recent global summit in Paris. The agreement focuses on reducing carbon emissions by 50% by 2030 and achieving net-zero by 2050. This marks a significant step in international climate cooperation.',
                'processed_content': 'global climate summit reach historic agreement world leader country agree ambitious climate target recent global summit paris agreement focus reducing carbon emission by 2030 achieving netzero by 2050 mark significant step international climate cooperation',
                'category': 'ENVIRONMENT',
                'authors': 'Reuters International',
                'date': '2023-11-15',
                'source': 'sample'
            },
            {
                'id': 1,
                'original_headline': 'Tech Giants Announce Comprehensive AI Safety Framework',
                'original_content': 'Major technology companies including Google, Microsoft, and OpenAI have jointly announced a comprehensive safety framework for artificial intelligence development. The guidelines address ethical concerns, transparency, and safety measures for advanced AI systems.',
                'processed_content': 'tech giant announce comprehensive ai safety framework major technology company including google microsoft openai jointly announce comprehensive safety framework artificial intelligence development guideline address ethical concern transparency safety measure advanced ai system',
                'category': 'TECHNOLOGY',
                'authors': 'AP Technology',
                'date': '2023-11-14',
                'source': 'sample'
            },
            {
                'id': 2,
                'original_headline': 'Economic Recovery Exceeds Expectations with 4.2% GDP Growth',
                'original_content': 'Recent economic indicators show strong signs of recovery with GDP growth exceeding expectations at 4.2% in the last quarter. Unemployment rates have dropped to 3.8%, the lowest in decades, signaling robust economic health.',
                'processed_content': 'economic recovery exceed expectation gdp growth recent economic indicator show strong sign recovery gdp growth exceeding expectation last quarter unemployment rate have dropped lowest decade signaling robust economic health',
                'category': 'BUSINESS',
                'authors': 'Bloomberg Economics',
                'date': '2023-11-13',
                'source': 'sample'
            },
            {
                'id': 3,
                'original_headline': 'Breakthrough in Battery Technology Could Revolutionize Renewable Energy',
                'original_content': 'Scientists at MIT have announced a major breakthrough in solid-state battery technology that could extend electric vehicle range to 800 miles and reduce charging time to 10 minutes. This development promises to revolutionize renewable energy storage capabilities worldwide.',
                'processed_content': 'breakthrough battery technology could revolutionize renewable energy scientist mit announce major breakthrough solidstate battery technology could extend electric vehicle range mile reduce charging time minute development promise revolutionize renewable energy storage capability worldwide',
                'category': 'SCIENCE',
                'authors': 'Science Daily Research',
                'date': '2023-11-12',
                'source': 'sample'
            },
            {
                'id': 4,
                'original_headline': 'AI System Achieves 95% Accuracy in Rare Disease Diagnosis',
                'original_content': 'A new artificial intelligence system developed by researchers can diagnose rare diseases with 95% accuracy, significantly outperforming human specialists. The system analyzes medical images and patient data to provide accurate diagnoses in minutes, potentially saving thousands of lives annually.',
                'processed_content': 'ai system achieve accuracy rare disease diagnosis new artificial intelligence system developed researcher diagnose rare disease accuracy significantly outperforming human specialist system analyzes medical image patient data provide accurate diagnosis minute potentially saving thousand life annually',
                'category': 'HEALTH',
                'authors': 'Medical Journal Research',
                'date': '2023-11-11',
                'source': 'sample'
            },
            {
                'id': 5,
                'original_headline': 'International Space Station Announces Extended Mission Until 2030',
                'original_content': 'NASA and international partners have agreed to extend the International Space Station mission until 2030. The extension will allow for continued scientific research in microgravity and preparation for future lunar and Mars missions.',
                'processed_content': 'international space station announce extended mission until nasa international partner agree extend international space station mission until extension allow continued scientific research microgravity preparation future lunar mars mission',
                'category': 'SCIENCE',
                'authors': 'Space News Network',
                'date': '2023-11-10',
                'source': 'sample'
            }
        ]

        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'wb') as f:
                pickle.dump(sample_articles, f)
            logger.info("✅ Enhanced sample data created successfully")
        except Exception as e:
            logger.error(f"Error saving sample data: {e}")

        return sample_articles

    def get_processing_stats(self, processed_articles: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Get statistics about processed articles"""
        if not processed_articles:
            return {}

        categories = {}
        content_lengths = []
        processed_lengths = []

        for article in processed_articles:
            # Category distribution
            category = article.get('category', 'unknown')
            categories[category] = categories.get(category, 0) + 1

            # Content length statistics
            content_lengths.append(len(article.get('original_content', '')))
            processed_lengths.append(len(article.get('processed_content', '')))

        return {
            'total_articles': len(processed_articles),
            'categories': categories,
            'avg_original_length': sum(content_lengths) / len(content_lengths) if content_lengths else 0,
            'avg_processed_length': sum(processed_lengths) / len(processed_lengths) if processed_lengths else 0,
            'reduction_ratio': (sum(content_lengths) - sum(processed_lengths)) / sum(content_lengths) if content_lengths else 0
        }
