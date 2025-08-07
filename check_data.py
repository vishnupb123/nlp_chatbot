#!/usr/bin/env python3
"""
Data Checker Script - Diagnose issues with CSV files
"""

import pandas as pd
import os
import sys

def check_file(filepath):
    """Check individual CSV file"""
    print(f"\n📄 Checking: {filepath}")
    
    if not os.path.exists(filepath):
        print(f"   ❌ File does not exist")
        return False
    
    try:
        # Get file size
        file_size = os.path.getsize(filepath)
        print(f"   📊 File size: {file_size:,} bytes")
        
        if file_size == 0:
            print(f"   ❌ File is empty")
            return False
        
        # Try to read the file
        df = pd.read_csv(filepath)
        print(f"   ✅ Loaded successfully")
        print(f"   📈 Rows: {len(df):,}")
        print(f"   📋 Columns: {list(df.columns)}")
        
        # Check for required columns
        required_cols = ['title']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"   ⚠️ Missing required columns: {missing_cols}")
        
        # Check for empty titles
        if 'title' in df.columns:
            empty_titles = df['title'].isna().sum() + (df['title'] == '').sum()
            print(f"   📝 Valid titles: {len(df) - empty_titles:,} / {len(df):,}")
            
            if len(df) - empty_titles == 0:
                print(f"   ❌ No valid titles found")
                return False
        
        # Show sample data
        print(f"   🔍 Sample titles:")
        valid_titles = df[df['title'].notna() & (df['title'] != '')]['title'].head(3)
        for i, title in enumerate(valid_titles, 1):
            print(f"      {i}. {title[:80]}...")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Error reading file: {e}")
        return False

def main():
    print("🔍 Data Files Diagnostic Report")
    print("=" * 50)
    
    # Check if data directory exists
    if not os.path.exists('data'):
        print("❌ 'data' directory does not exist!")
        print("Create it and add your CSV files:")
        print("   mkdir data")
        sys.exit(1)
    
    # List of expected files
    data_files = [
        'data/gossipcop_fake.csv',
        'data/gossipcop_real.csv',
        'data/politifact_fake.csv',
        'data/politifact_real.csv'
    ]
    
    # Check each file
    valid_files = 0
    total_rows = 0
    
    for filepath in data_files:
        if check_file(filepath):
            valid_files += 1
            try:
                df = pd.read_csv(filepath)
                total_rows += len(df)
            except:
                pass
    
    print(f"\n" + "=" * 50)
    print(f"📊 SUMMARY:")
    print(f"   ✅ Valid files: {valid_files} / {len(data_files)}")
    print(f"   📈 Total rows: {total_rows:,}")
    
    if valid_files == 0:
        print(f"\n❌ NO VALID DATA FILES FOUND!")
        print(f"Solutions:")
        print(f"   1. Check if files are in the 'data/' directory")
        print(f"   2. Verify files are not empty")
        print(f"   3. Ensure files have 'title' column")
        print(f"   4. Check file permissions")
        return False
    elif valid_files < 4:
        print(f"\n⚠️ PARTIAL DATA AVAILABLE")
        print(f"   The system can work with {valid_files} files, but performance may be limited")
        return True
    else:
        print(f"\n✅ ALL DATA FILES LOOK GOOD!")
        print(f"   Ready for training!")
        return True

def create_sample_data():
    """Create sample data files for testing"""
    print("\n🔧 Creating sample data files...")
    
    os.makedirs('data', exist_ok=True)
    
    # Sample fake news data
    fake_data = {
        'id': ['fake_1', 'fake_2', 'fake_3'],
        'news_url': ['http://fake1.com', 'http://fake2.com', 'http://fake3.com'],
        'title': [
            'Breaking: Scientists discover shocking truth about vaccines that doctors don\'t want you to know!',
            'URGENT: Government secretly planning massive conspiracy against citizens',
            'Exclusive: Hidden dangers in everyday food exposed by leaked documents'
        ],
        'tweet_ids': ['123 456', '789 012', '345 678']
    }
    
    # Sample real news data
    real_data = {
        'id': ['real_1', 'real_2', 'real_3'],
        'news_url': ['http://news1.com', 'http://news2.com', 'http://news3.com'],
        'title': [
            'Local mayor announces new infrastructure development plan for downtown area',
            'Study shows increased funding for education leads to better student outcomes',
            'Weather service issues tornado warning for central counties this evening'
        ],
        'tweet_ids': ['111 222', '333 444', '555 666']
    }
    
    # Create CSV files
    pd.DataFrame(fake_data).to_csv('data/gossipcop_fake.csv', index=False)
    pd.DataFrame(real_data).to_csv('data/gossipcop_real.csv', index=False)
    pd.DataFrame(fake_data).to_csv('data/politifact_fake.csv', index=False)
    pd.DataFrame(real_data).to_csv('data/politifact_real.csv', index=False)
    
    print("✅ Sample data files created!")
    print("   - data/gossipcop_fake.csv")
    print("   - data/gossipcop_real.csv")
    print("   - data/politifact_fake.csv")
    print("   - data/politifact_real.csv")

if __name__ == "__main__":
    success = main()
    
    if not success:
        create_sample = input("\n❓ Would you like me to create sample data files for testing? (y/N): ").lower()
        if create_sample == 'y':
            create_sample_data()
            print("\n🚀 Now try running: python preprocessing.py")