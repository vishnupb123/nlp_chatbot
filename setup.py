#!/usr/bin/env python3
"""
Setup and Run Script for Hybrid Fake News Detection Chatbot
This script will set up the environment and run the complete system.
"""

import os
import sys
import subprocess
import platform

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error in {description}: {e}")
        print(f"   Output: {e.stdout}")
        print(f"   Error: {e.stderr}")
        return False

def check_file_exists(filename):
    """Check if required files exist"""
    if os.path.exists(filename):
        print(f"✅ Found {filename}")
        return True
    else:
        print(f"❌ Missing {filename}")
        return False

def main():
    print("🚀 Hybrid Fake News Detection Chatbot Setup")
    print("=" * 50)
    
    # Check Python version
    python_version = sys.version_info
    if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        sys.exit(1)
    
    print(f"✅ Python {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # Check required files
    required_files = [
        'app.py',
        'model.py', 
        'preprocessing.py',
        'chatbot.html',
        'requirements.txt'
    ]
    
    print("\n📁 Checking required files...")
    missing_files = []
    for file in required_files:
        if not check_file_exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"\n❌ Missing files: {', '.join(missing_files)}")
        print("Please ensure all files are in the same directory.")
        sys.exit(1)
    
    # Check if data directory exists
    if not os.path.exists('data'):
        print("\n⚠️ 'data' directory not found. Creating it...")
        os.makedirs('data')
        print("📝 Please place your CSV files in the 'data' directory:")
        print("   - gossipcop_fake.csv")
        print("   - gossipcop_real.csv") 
        print("   - politifact_fake.csv")
        print("   - politifact_real.csv")
        
        proceed = input("\nDo you want to continue without training data? (y/N): ").lower()
        if proceed != 'y':
            print("Please add your data files and run again.")
            sys.exit(0)
    
    # Install requirements
    print("\n📦 Installing Python packages...")
    if not run_command(f"{sys.executable} -m pip install -r requirements.txt", "Installing requirements"):
        print("⚠️ Some packages may have failed to install. Continuing anyway...")
    
    # Download NLTK data
    print("\n📚 Downloading NLTK data...")
    nltk_commands = [
        f"{sys.executable} -c \"import nltk; nltk.download('punkt')\"",
        f"{sys.executable} -c \"import nltk; nltk.download('stopwords')\"",
        f"{sys.executable} -c \"import nltk; nltk.download('wordnet')\""
    ]
    
    for cmd in nltk_commands:
        run_command(cmd, "Downloading NLTK data")
    
    # Create models directory
    if not os.path.exists('models'):
        print("\n📁 Creating models directory...")
        os.makedirs('models')
    
    # Check if we have data to train on
    data_files = [
        'data/gossipcop_fake.csv',
        'data/gossipcop_real.csv', 
        'data/politifact_fake.csv',
        'data/politifact_real.csv'
    ]
    
    has_data = any(os.path.exists(f) for f in data_files)
    
    if has_data:
        print("\n🔄 Found training data. Running preprocessing...")
        if run_command(f"{sys.executable} preprocessing.py", "Data preprocessing"):
            print("\n🤖 Training machine learning models...")
            run_command(f"{sys.executable} model.py", "Model training")
    else:
        print("\n⚠️ No training data found. System will run in heuristic mode.")
    
    # Start the Flask server
    print("\n" + "=" * 50)
    print("🎉 Setup complete! Starting the chatbot server...")
    print("=" * 50)
    print("\n📱 Access your chatbot at: http://localhost:5000")
    print("🔧 API Status: http://localhost:5000/api/status")
    print("\n💡 Tips:")
    print("   - Try analyzing news headlines")
    print("   - Ask questions about fake news detection")
    print("   - Chat about media literacy")
    print("\n🛑 Press Ctrl+C to stop the server")
    print("=" * 50)
    
    try:
        # Run the Flask app
        subprocess.run([sys.executable, 'app.py'], check=True)
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down the server. Thanks for using our chatbot!")
    except Exception as e:
        print(f"\n❌ Error starting server: {e}")
        print("\nTry running manually: python app.py")

if __name__ == "__main__":
    main()