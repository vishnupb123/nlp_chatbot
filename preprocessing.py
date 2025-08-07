import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
import os
from typing import Tuple, List
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

class FakeNewsPreprocessor:
    def __init__(self, data_folder_path: str = "data"):
        self.data_folder = data_folder_path
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = TfidfVectorizer(
            max_features=5000,  # Reduced from 10000
            ngram_range=(1, 2),
            min_df=3,  # Increased from 2
            max_df=0.90,  # Reduced from 0.95
            stop_words='english'
        )
        
    def load_datasets(self) -> pd.DataFrame:
        """Load and combine all datasets with proper labeling"""
        datasets = []
        
        # Define file mappings
        files = {
            'gossipcop_fake.csv': 0,
            'gossipcop_real.csv': 1,
            'politifact_fake.csv': 0,
            'politifact_real.csv': 1
        }
        
        for filename, label in files.items():
            filepath = os.path.join(self.data_folder, filename)
            if os.path.exists(filepath):
                try:
                    df = pd.read_csv(filepath)
                    df['label'] = label
                    df['source'] = filename.split('_')[0]  # gossipcop or politifact
                    datasets.append(df)
                    print(f"Loaded {filename}: {len(df)} records")
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
            else:
                print(f"File not found: {filepath}")
        
        if not datasets:
            raise FileNotFoundError("No valid datasets found in the data folder")
        
        # Combine all datasets
        combined_df = pd.concat(datasets, ignore_index=True)
        print(f"Total combined records: {len(combined_df)}")
        print(f"Label distribution: {combined_df['label'].value_counts()}")
        
        return combined_df
    
    def clean_text(self, text: str) -> str:
        """Clean and preprocess text data"""
        if pd.isna(text) or text == '':
            return ''
        
        # Convert to string and lowercase
        text = str(text).lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters and digits, keep only alphabets and spaces
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def advanced_text_preprocessing(self, text: str) -> str:
        """Advanced text preprocessing with tokenization and lemmatization"""
        if not text:
            return ''
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        processed_tokens = []
        for token in tokens:
            if token not in self.stop_words and len(token) > 2:
                lemmatized = self.lemmatizer.lemmatize(token)
                processed_tokens.append(lemmatized)
        
        return ' '.join(processed_tokens)
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract additional features for better classification"""
        feature_df = df.copy()
        
        # Text length features
        feature_df['title_length'] = feature_df['title'].str.len().fillna(0)
        feature_df['title_word_count'] = feature_df['title'].str.split().str.len().fillna(0)
        
        # Punctuation features
        feature_df['exclamation_count'] = feature_df['title'].str.count('!').fillna(0)
        feature_df['question_count'] = feature_df['title'].str.count('\?').fillna(0)
        feature_df['caps_ratio'] = (feature_df['title'].str.count(r'[A-Z]') / 
                                   feature_df['title_length']).fillna(0)
        
        # Suspicious words that might indicate fake news
        suspicious_words = ['breaking', 'urgent', 'shocking', 'unbelievable', 'leaked', 
                          'exclusive', 'bombshell', 'scandal', 'exposed', 'secret']
        
        for word in suspicious_words:
            feature_df[f'{word}_count'] = feature_df['title'].str.lower().str.count(word).fillna(0)
        
        return feature_df
    
    def preprocess_data(self) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Main preprocessing pipeline"""
        print("Loading datasets...")
        df = self.load_datasets()
        
        # Handle missing values
        df['title'] = df['title'].fillna('')
        df['news_url'] = df['news_url'].fillna('')
        
        # Remove completely empty records
        df = df[df['title'].str.len() > 0].reset_index(drop=True)
        
        print(f"Records after removing empty titles: {len(df)}")
        
        # Sample data if too large to prevent memory issues
        if len(df) > 50000:
            print(f"Dataset is large ({len(df)} records). Sampling 50,000 records for training...")
            df = df.sample(n=50000, random_state=42).reset_index(drop=True)
            print(f"Sampled dataset size: {len(df)}")
        
        # Clean text
        print("Cleaning text...")
        df['cleaned_title'] = df['title'].apply(self.clean_text)
        df['processed_title'] = df['cleaned_title'].apply(self.advanced_text_preprocessing)
        
        # Remove records with empty processed titles
        df = df[df['processed_title'].str.len() > 0].reset_index(drop=True)
        
        print(f"Records after text preprocessing: {len(df)}")
        
        # Extract features
        print("Extracting features...")
        df = self.extract_features(df)
        
        # Create TF-IDF features with reduced dimensionality
        print("Creating TF-IDF features...")
        try:
            tfidf_features = self.vectorizer.fit_transform(df['processed_title'])
            print(f"TF-IDF feature shape: {tfidf_features.shape}")
        except MemoryError:
            print("Memory error with TF-IDF. Reducing features further...")
            self.vectorizer.max_features = 2000
            tfidf_features = self.vectorizer.fit_transform(df['processed_title'])
            print(f"Reduced TF-IDF feature shape: {tfidf_features.shape}")
        
        # Additional numerical features
        numerical_features = [
            'title_length', 'title_word_count', 'exclamation_count', 
            'question_count', 'caps_ratio'
        ] + [f'{word}_count' for word in ['breaking', 'urgent', 'shocking', 
                                        'unbelievable', 'leaked', 'exclusive', 
                                        'bombshell', 'scandal', 'exposed', 'secret']]
        
        # Combine TF-IDF with numerical features
        numerical_data = df[numerical_features].values
        
        # Convert sparse matrix to dense for concatenation, but do it efficiently
        print("Combining features...")
        try:
            # Use scipy sparse matrix operations to save memory
            from scipy import sparse
            numerical_sparse = sparse.csr_matrix(numerical_data)
            combined_features = sparse.hstack([tfidf_features, numerical_sparse])
            
            # Convert to dense array only if small enough
            if combined_features.shape[1] * combined_features.shape[0] < 50000000:  # ~50M elements
                combined_features = combined_features.toarray()
            else:
                print("Features too large for dense array. Keeping sparse format...")
                # Save sparse matrix instead
                sparse.save_npz("models/combined_features_sparse.npz", combined_features)
                combined_features = combined_features.toarray()  # For compatibility, but risky
                
        except MemoryError:
            print("Memory error during feature combination. Using only TF-IDF features...")
            combined_features = tfidf_features.toarray()
        
        labels = df['label'].values
        
        print(f"Final feature shape: {combined_features.shape}")
        print(f"Final label distribution: {np.bincount(labels)}")
        
        return combined_features, labels, df
    
    def save_preprocessor(self, filepath: str = "models/preprocessor.pkl"):
        """Save the preprocessor for later use"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({
                'vectorizer': self.vectorizer,
                'lemmatizer': self.lemmatizer,
                'stop_words': self.stop_words
            }, f)
        print(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath: str = "models/preprocessor.pkl"):
        """Load a saved preprocessor"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.vectorizer = data['vectorizer']
            self.lemmatizer = data['lemmatizer']
            self.stop_words = data['stop_words']
        print(f"Preprocessor loaded from {filepath}")
    
    def preprocess_single_text(self, text: str) -> np.ndarray:
        """Preprocess a single text for prediction"""
        # Clean and process the text
        cleaned = self.clean_text(text)
        processed = self.advanced_text_preprocessing(cleaned)
        
        if not processed:
            # Return zero vector if text becomes empty after processing
            feature_vector = np.zeros(self.vectorizer.transform(['empty']).shape[1] + 15)
            return feature_vector.reshape(1, -1)
        
        # Transform with TF-IDF
        tfidf_features = self.vectorizer.transform([processed])
        
        # Extract numerical features
        title_length = len(text)
        title_word_count = len(text.split())
        exclamation_count = text.count('!')
        question_count = text.count('?')
        caps_ratio = sum(1 for c in text if c.isupper()) / len(text) if len(text) > 0 else 0
        
        suspicious_words = ['breaking', 'urgent', 'shocking', 'unbelievable', 'leaked', 
                          'exclusive', 'bombshell', 'scandal', 'exposed', 'secret']
        
        suspicious_counts = [text.lower().count(word) for word in suspicious_words]
        
        numerical_features = np.array([
            title_length, title_word_count, exclamation_count, 
            question_count, caps_ratio
        ] + suspicious_counts).reshape(1, -1)
        
        # Combine features
        combined_features = np.hstack([tfidf_features.toarray(), numerical_features])
        
        return combined_features

def main():
    """Main function to run preprocessing"""
    # Initialize preprocessor
    preprocessor = FakeNewsPreprocessor(data_folder_path="data")
    
    try:
        # Preprocess data
        X, y, df = preprocessor.preprocess_data()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        
        # Save preprocessor
        preprocessor.save_preprocessor()
        
        # Save processed data with better memory management
        os.makedirs("models", exist_ok=True)
        
        try:
            # Save in chunks if the arrays are too large
            print(f"Saving training data of shape: {X_train.shape}")
            
            # Use joblib for better handling of large arrays
            import joblib
            joblib.dump(X_train, "models/X_train.pkl")
            joblib.dump(X_test, "models/X_test.pkl")
            joblib.dump(y_train, "models/y_train.pkl")
            joblib.dump(y_test, "models/y_test.pkl")
            
            print("Data saved using joblib format (more memory efficient)")
            
        except Exception as e:
            print(f"Error saving with joblib: {e}")
            # Fallback to numpy with compression
            try:
                np.savez_compressed("models/train_data.npz", 
                                  X_train=X_train, y_train=y_train)
                np.savez_compressed("models/test_data.npz", 
                                  X_test=X_test, y_test=y_test)
                print("Data saved using compressed numpy format")
            except Exception as e2:
                print(f"Error saving compressed data: {e2}")
                # Last resort - save a smaller sample
                sample_size = min(10000, len(X_train))
                indices = np.random.choice(len(X_train), sample_size, replace=False)
                X_train_sample = X_train[indices]
                y_train_sample = y_train[indices]
                
                np.save("models/X_train_sample.npy", X_train_sample)
                np.save("models/y_train_sample.npy", y_train_sample)
                np.save("models/X_test.npy", X_test)
                np.save("models/y_test.npy", y_test)
                
                print(f"Saved sample of {sample_size} training examples due to memory constraints")
        
        # Save the original dataframe for analysis
        df.to_csv("models/processed_data.csv", index=False)
        
        print("Preprocessing completed successfully!")
        print(f"Data saved in models/ directory")
        
    except Exception as e:
        print(f"Error during preprocessing: {e}")
        raise

if __name__ == "__main__":
    main()