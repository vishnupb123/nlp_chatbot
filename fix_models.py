#!/usr/bin/env python3
"""
Quick fix script to retrain models and fix TF-IDF vectorizer issues
"""

import os
import sys

def main():
    print("🔧 Fixing Models and TF-IDF Vectorizer Issues")
    print("=" * 50)
    
    # Check if data files exist
    data_files = [
        'data/gossipcop_fake.csv',
        'data/gossipcop_real.csv',
        'data/politifact_fake.csv',
        'data/politifact_real.csv'
    ]
    
    existing_files = [f for f in data_files if os.path.exists(f)]
    
    if not existing_files:
        print("❌ No training data found!")
        print("Please add CSV files to the 'data/' directory:")
        for f in data_files:
            print(f"   - {f}")
        sys.exit(1)
    
    print(f"✅ Found {len(existing_files)} data files:")
    for f in existing_files:
        print(f"   - {f}")
    
    # Clean up old model files
    print("\n🧹 Cleaning up old models...")
    model_files = [
        'models/preprocessor.pkl',
        'models/hybrid_fake_news_detector.pkl',
        'models/fake_news_detector.pkl',
        'models/X_train.pkl',
        'models/X_test.pkl',
        'models/y_train.pkl',
        'models/y_test.pkl'
    ]
    
    for f in model_files:
        if os.path.exists(f):
            os.remove(f)
            print(f"   Removed {f}")
    
    # Run preprocessing
    print("\n📊 Running preprocessing...")
    os.system(f"{sys.executable} preprocessing.py")
    
    # Run model training
    print("\n🤖 Training models...")
    os.system(f"{sys.executable} model.py")
    
    print("\n✅ Model fix complete!")
    print("🚀 You can now restart your Flask server: python app.py")

if __name__ == "__main__":
    main()