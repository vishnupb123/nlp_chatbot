#!/usr/bin/env python3
"""
Debug preprocessing to find where it's failing
"""

import pandas as pd
import numpy as np
import os
import traceback
from preprocessing import FakeNewsPreprocessor

def debug_preprocessing():
    print("🔍 Debugging Preprocessing Pipeline")
    print("=" * 50)
    
    try:
        # Initialize preprocessor
        print("1️⃣ Initializing preprocessor...")
        preprocessor = FakeNewsPreprocessor(data_folder_path="data")
        print("   ✅ Preprocessor initialized")
        
        # Load datasets
        print("\n2️⃣ Loading datasets...")
        df = preprocessor.load_datasets()
        print(f"   ✅ Loaded {len(df)} total records")
        print(f"   📊 Label distribution: {df['label'].value_counts().to_dict()}")
        
        # Handle missing values
        print("\n3️⃣ Handling missing values...")
        print(f"   Before: {len(df)} records")
        df['title'] = df['title'].fillna('')
        df['news_url'] = df['news_url'].fillna('')
        df = df[df['title'].str.len() > 0].reset_index(drop=True)
        print(f"   After removing empty titles: {len(df)} records")
        
        if len(df) == 0:
            print("   ❌ No records left after filtering!")
            return False
        
        # Clean text (just first 100 for debugging)
        print("\n4️⃣ Testing text cleaning (sample of 100)...")
        sample_df = df.head(100).copy()
        sample_df['cleaned_title'] = sample_df['title'].apply(preprocessor.clean_text)
        print("   ✅ Basic cleaning successful")
        
        # Advanced preprocessing (sample)
        print("\n5️⃣ Testing advanced preprocessing...")
        sample_df['processed_title'] = sample_df['cleaned_title'].apply(preprocessor.advanced_text_preprocessing)
        print("   ✅ Advanced preprocessing successful")
        
        # Remove empty processed titles
        sample_df = sample_df[sample_df['processed_title'].str.len() > 0].reset_index(drop=True)
        print(f"   After processing: {len(sample_df)} records remain (from 100 sample)")
        
        if len(sample_df) == 0:
            print("   ❌ All text became empty after processing!")
            return False
        
        # Test feature extraction
        print("\n6️⃣ Testing feature extraction...")
        sample_df = preprocessor.extract_features(sample_df)
        print("   ✅ Feature extraction successful")
        
        # Test TF-IDF (small sample)
        print("\n7️⃣ Testing TF-IDF vectorization...")
        try:
            tfidf_features = preprocessor.vectorizer.fit_transform(sample_df['processed_title'])
            print(f"   ✅ TF-IDF successful: {tfidf_features.shape}")
        except Exception as e:
            print(f"   ❌ TF-IDF failed: {e}")
            return False
        
        print("\n🎉 All preprocessing steps successful on sample data!")
        print("📝 Recommendation: The issue might be with memory or the full dataset size.")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error in preprocessing: {e}")
        print("📋 Full traceback:")
        traceback.print_exc()
        return False

def run_lightweight_preprocessing():
    """Run preprocessing with reduced memory usage"""
    print("\n🔧 Running Lightweight Preprocessing")
    print("=" * 40)
    
    try:
        from preprocessing import FakeNewsPreprocessor
        from sklearn.model_selection import train_test_split
        
        # Initialize with smaller parameters
        preprocessor = FakeNewsPreprocessor(data_folder_path="data")
        # Reduce TF-IDF features
        preprocessor.vectorizer.max_features = 2000
        preprocessor.vectorizer.min_df = 5
        
        print("1️⃣ Loading and sampling data...")
        df = preprocessor.load_datasets()
        
        # Sample data if too large
        if len(df) > 10000:
            print(f"   📊 Large dataset ({len(df)} records). Sampling 10,000 for faster processing...")
            df = df.sample(n=10000, random_state=42).reset_index(drop=True)
        
        print(f"   Working with {len(df)} records")
        
        # Process data
        print("2️⃣ Processing data...")
        X, y, processed_df = preprocessor.preprocess_data()
        
        # Split data
        print("3️⃣ Splitting data...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"   Training set: {X_train.shape}")
        print(f"   Test set: {X_test.shape}")
        
        # Save everything
        print("4️⃣ Saving preprocessed data...")
        os.makedirs("models", exist_ok=True)
        
        import joblib
        joblib.dump(X_train, "models/X_train.pkl")
        joblib.dump(X_test, "models/X_test.pkl")
        joblib.dump(y_train, "models/y_train.pkl")
        joblib.dump(y_test, "models/y_test.pkl")
        
        # Save preprocessor
        preprocessor.save_preprocessor()
        
        print("✅ Lightweight preprocessing completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error in lightweight preprocessing: {e}")
        traceback.print_exc()
        return False

if __name__ == "__main__":
    # First try to debug what's wrong
    if debug_preprocessing():
        print("\n" + "="*50)
        choice = input("🤔 Debug successful. Try lightweight preprocessing? (y/N): ").lower()
        if choice == 'y':
            run_lightweight_preprocessing()
    else:
        print("\n" + "="*50)
        print("❌ Debug found issues. Check the errors above.")
        print("💡 Common solutions:")
        print("   1. Reduce dataset size")
        print("   2. Increase system memory")
        print("   3. Use smaller TF-IDF parameters")y