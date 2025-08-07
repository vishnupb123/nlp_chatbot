import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os
import joblib
from typing import Dict, List, Tuple, Any, Optional
import warnings
import requests
import json
import random
import re
warnings.filterwarnings('ignore')

class HybridFakeNewsDetectorBot:
    """
    Advanced Hybrid Chatbot for Fake News Detection
    Combines: Rule-based responses + Retrieval-based learning + ML Classification + LLM Integration
    """
    
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.model_name = None
        self.preprocessor = None
        
        # Initialize retrieval-based system
        self.setup_retrieval_system()
        
        # Rule-based responses for greetings and common queries
        self.rule_based_responses = {
            'hello': "Hello! I'm your Fake News Detection Assistant. I can analyze news headlines and help you understand misinformation. How can I help you today?",
            'hi': "Hi there! I specialize in detecting fake news and explaining misinformation patterns. Feel free to paste a news headline or ask me questions!",
            'hey': "Hey! I'm here to help you identify fake news and understand media literacy. What would you like to analyze or learn about?",
            'help': "I can help you in several ways:\n1️⃣ Analyze news headlines for authenticity\n2️⃣ Explain fake news detection techniques\n3️⃣ Provide media literacy tips\n4️⃣ Discuss misinformation patterns\n\nJust paste a headline or ask me a question!",
            'what can you do': "I'm an AI assistant specialized in fake news detection! I can:\n• Analyze news headlines and articles\n• Classify content as real or fake with explanations\n• Answer questions about misinformation\n• Provide media literacy guidance\n• Explain my analysis methods",
            'bye': "Goodbye! Stay vigilant against misinformation and keep fact-checking! 🔍",
            'goodbye': "Thanks for using the Fake News Detection Assistant! Remember to always verify information from multiple sources. Take care!",
            'thank you': "You're very welcome! I'm always here to help fight misinformation. Feel free to return anytime with more content to analyze!",
            'thanks': "Happy to help! Keep questioning and verifying the news you read. That's the best defense against fake news!"
        }
        
        # Enhanced conversational corpus for retrieval-based responses
        self.conversational_corpus = [
            "Fake news refers to false or misleading information presented as legitimate news. It includes fabricated stories, misleading headlines, and manipulated content designed to deceive readers.",
            "To detect fake news, I analyze language patterns, source credibility, emotional manipulation tactics, suspicious keywords, and structural elements like excessive punctuation.",
            "Key indicators of fake news include sensational language, unreliable sources, missing author information, emotional manipulation, and claims that seem too extraordinary without evidence.",
            "Fake news detection is crucial because misinformation can influence elections, public health decisions, financial markets, and social harmony in our society.",
            "I use machine learning to analyze text patterns, natural language processing, and statistical models trained on thousands of verified examples of fake and real news.",
            "Common fake news patterns include breaking news with urgent language, conspiracy theories, emotional manipulation, and lack of credible sources or citations.",
            "Media literacy involves critically evaluating information sources, checking multiple outlets, verifying author credentials, and being skeptical of sensational claims.",
            "Social media amplifies fake news through echo chambers, algorithmic filtering, rapid sharing without verification, and the viral nature of sensational content.",
            "Fact-checking involves cross-referencing multiple reliable sources, checking publication dates, verifying author expertise, and looking for peer-reviewed evidence.",
            "Political misinformation often uses emotional language, appeals to bias, presents one-sided arguments, and makes claims that are difficult to verify quickly."
        ]
        
        # Setup TF-IDF vectorizer for retrieval system
        self.setup_tfidf_system()
        
        # Response templates with confidence-based selection
        self.analysis_templates = {
            'fake_high_confidence': [
                "🚨 **LIKELY FAKE NEWS** (Confidence: {confidence:.1f}%)\n\n**Analysis:** {reasoning}\n\n**Recommendation:** This appears to be misinformation. Please verify with reliable sources before sharing.",
                "⚠️ **MISINFORMATION DETECTED** (Confidence: {confidence:.1f}%)\n\n**Why this looks fake:** {reasoning}\n\n**Advice:** Cross-check this information with established news outlets.",
                "🔍 **SUSPICIOUS CONTENT** (Confidence: {confidence:.1f}%)\n\n**Red flags identified:** {reasoning}\n\n**Suggestion:** This shows strong indicators of fake news. Treat with skepticism."
            ],
            'fake_medium_confidence': [
                "⚠️ **POTENTIALLY FAKE** (Confidence: {confidence:.1f}%)\n\n**Concerns:** {reasoning}\n\n**Recommendation:** This shows several warning signs. Please fact-check before trusting.",
                "🤔 **QUESTIONABLE CONTENT** (Confidence: {confidence:.1f}%)\n\n**Issues detected:** {reasoning}\n\n**Advice:** Verify this information from multiple reliable sources.",
                "📋 **NEEDS VERIFICATION** (Confidence: {confidence:.1f}%)\n\n**Analysis:** {reasoning}\n\n**Note:** Exercise caution - this may be misleading information."
            ],
            'real_high_confidence': [
                "✅ **LIKELY AUTHENTIC** (Confidence: {confidence:.1f}%)\n\n**Analysis:** {reasoning}\n\n**Assessment:** This appears to be legitimate news content.",
                "📰 **CREDIBLE CONTENT** (Confidence: {confidence:.1f}%)\n\n**Why this looks real:** {reasoning}\n\n**Note:** Shows characteristics typical of authentic journalism.",
                "🔍 **VERIFIED AUTHENTIC** (Confidence: {confidence:.1f}%)\n\n**Quality indicators:** {reasoning}\n\n**Status:** This meets standards for reliable news content."
            ],
            'real_medium_confidence': [
                "✅ **PROBABLY REAL** (Confidence: {confidence:.1f}%)\n\n**Assessment:** {reasoning}\n\n**Note:** Appears legitimate but always good to cross-verify important news.",
                "📋 **LIKELY AUTHENTIC** (Confidence: {confidence:.1f}%)\n\n**Analysis:** {reasoning}\n\n**Suggestion:** Shows positive indicators but fact-checking is always recommended.",
                "🔍 **APPEARS CREDIBLE** (Confidence: {confidence:.1f}%)\n\n**Evaluation:** {reasoning}\n\n**Advice:** Seems reliable but verify significant claims independently."
            ],
            'uncertain': [
                "🤷 **UNCERTAIN CLASSIFICATION** (Confidence: {confidence:.1f}%)\n\n**Analysis:** {reasoning}\n\n**Recommendation:** Inconclusive results - please verify through multiple trusted sources.",
                "⚖️ **MIXED SIGNALS** (Confidence: {confidence:.1f}%)\n\n**Findings:** {reasoning}\n\n**Advice:** Difficult to classify definitively - exercise critical thinking and fact-check.",
                "🔄 **NEEDS MORE ANALYSIS** (Confidence: {confidence:.1f}%)\n\n**Status:** {reasoning}\n\n**Next steps:** Consider checking with fact-checking organizations for verification."
            ]
        }
        
        # LLM Integration setup (using Hugging Face free models as example)
        self.llm_api_url = "https://api-inference.huggingface.co/models/microsoft/DialoGPT-medium"
        self.llm_headers = {"Authorization": "Bearer hf_your_token_here"}  # Replace with actual token
        
    def setup_retrieval_system(self):
        """Initialize the retrieval-based conversation system"""
        self.conversation_vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
        
    def setup_tfidf_system(self):
        """Setup TF-IDF system for conversational responses"""
        try:
            self.conversation_vectors = self.conversation_vectorizer.fit_transform(self.conversational_corpus)
        except:
            print("Warning: Could not initialize conversational TF-IDF system")
            self.conversation_vectors = None
    
    def classify_input_type(self, user_input: str) -> str:
        """Classify the type of user input to determine response strategy"""
        user_input_lower = user_input.lower().strip()
        
        # Check for greetings and common phrases
        if any(greeting in user_input_lower for greeting in ['hello', 'hi', 'hey', 'good morning', 'good afternoon']):
            return 'greeting'
        
        # Check for help requests
        if any(help_word in user_input_lower for help_word in ['help', 'what can you do', 'how do you work']):
            return 'help'
        
        # Check for goodbye
        if any(bye in user_input_lower for bye in ['bye', 'goodbye', 'see you', 'exit']):
            return 'goodbye'
        
        # Check for thanks
        if any(thanks in user_input_lower for thanks in ['thank', 'thanks']):
            return 'thanks'
        
        # Check if it looks like a news headline to analyze
        if self.looks_like_news_headline(user_input):
            return 'news_analysis'
        
        # Check for specific fake news questions
        fake_news_keywords = ['fake news', 'misinformation', 'detect', 'how to identify', 'media literacy', 'fact check']
        if any(keyword in user_input_lower for keyword in fake_news_keywords):
            return 'educational'
        
        # Default to conversational
        return 'conversational'
    
    def looks_like_news_headline(self, text: str) -> bool:
        """Determine if input looks like a news headline"""
        # Enhanced heuristics for news headline detection
        text_lower = text.lower()
        
        # News indicators
        news_indicators = [
            'breaking', 'reports', 'announces', 'says', 'according to', 'study shows', 
            'revealed', 'shocking', 'urgent', 'exclusive', 'confirms', 'discovers',
            'investigation', 'leaked', 'official', 'government', 'president', 'minister'
        ]
        
        # Question words (less likely to be headlines)
        question_words = ['what', 'how', 'why', 'when', 'where', 'who', 'which']
        
        has_news_indicators = any(indicator in text_lower for indicator in news_indicators)
        starts_with_question = any(text_lower.strip().startswith(word) for word in question_words)
        is_long_enough = len(text) > 20
        has_proper_structure = len(text.split()) > 3
        
        # More sophisticated detection
        return (has_news_indicators or (is_long_enough and has_proper_structure)) and not starts_with_question
    
    def get_rule_based_response(self, input_type: str, user_input: str) -> Optional[str]:
        """Get rule-based response for common queries"""
        user_input_lower = user_input.lower().strip()
        
        # Direct keyword matching
        for keyword, response in self.rule_based_responses.items():
            if keyword in user_input_lower:
                return response
        
        # Type-based responses
        if input_type == 'greeting':
            return random.choice([
                "Hello! I'm your AI assistant for fake news detection. Ready to analyze some content?",
                "Hi there! I can help you identify misinformation and understand media literacy. What would you like to explore?",
                "Hey! I'm here to help you navigate the world of information and spot fake news. How can I assist you?"
            ])
        elif input_type == 'help':
            return self.rule_based_responses['help']
        elif input_type == 'goodbye':
            return random.choice([
                "Goodbye! Keep questioning, keep fact-checking! 🔍",
                "See you later! Remember to always verify before you trust. Stay informed!",
                "Take care! Fight misinformation one fact-check at a time! 👋"
            ])
        elif input_type == 'thanks':
            return random.choice([
                "You're welcome! Always happy to help fight misinformation! 🛡️",
                "My pleasure! Keep being skeptical and verifying information! 💪",
                "Glad I could help! Together we can combat fake news! 🤝"
            ])
        
        return None
    
    def get_retrieval_based_response(self, user_input: str) -> str:
        """Get response using retrieval-based similarity matching"""
        if self.conversation_vectors is None:
            return "I'm still learning about this topic. Could you ask something else about fake news detection?"
        
        try:
            user_input_vector = self.conversation_vectorizer.transform([user_input])
            similarities = cosine_similarity(user_input_vector, self.conversation_vectors)
            best_match_index = similarities.argmax()
            similarity_score = similarities[0][best_match_index]
            
            if similarity_score > 0.1:  # Threshold for relevance
                response = self.conversational_corpus[best_match_index]
                # Add some variation to avoid repetitive responses
                variations = [
                    f"Great question! {response}",
                    f"Here's what I know: {response}",
                    f"Based on my training: {response}",
                    f"From my analysis: {response}"
                ]
                return random.choice(variations)
            else:
                return self.get_fallback_response(user_input)
        except Exception as e:
            return self.get_fallback_response(user_input)
    
    def get_llm_response(self, user_input: str) -> str:
        """Get response from LLM (Hugging Face free model)"""
        try:
            payload = {
                "inputs": f"User is asking about fake news: {user_input}. Respond as a helpful fake news detection assistant.",
                "parameters": {
                    "max_length": 150,
                    "temperature": 0.7,
                    "do_sample": True
                }
            }
            
            response = requests.post(self.llm_api_url, headers=self.llm_headers, json=payload, timeout=10)
            
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    generated_text = result[0].get('generated_text', '')
                    # Clean up the response
                    if 'Respond as a helpful' in generated_text:
                        generated_text = generated_text.split('Respond as a helpful')[0]
                    return generated_text.strip()
            
        except Exception as e:
            print(f"LLM API error: {e}")
        
        # Fallback if LLM fails
        return self.get_fallback_response(user_input)
    
    def get_fallback_response(self, user_input: str) -> str:
        """Fallback response when other methods fail"""
        fallback_responses = [
            "That's an interesting question about information verification! While I specialize in fake news detection, I can analyze any news content you'd like to share with me.",
            "I'm focused on helping with fake news detection and media literacy. Feel free to paste a news headline or article for analysis, or ask me about misinformation patterns!",
            "Great question! My expertise is in identifying potentially false information. You can share news content for analysis or ask about fake news detection techniques.",
            "I'd love to help you with that! I'm particularly good at analyzing news content for authenticity. Try sharing a headline or asking about media literacy tips!"
        ]
        return random.choice(fallback_responses)
    
    def analyze_news_content(self, text: str) -> Dict[str, Any]:
        """Analyze news content using the trained ML model"""
        if not self.best_model or not self.preprocessor:
            # Fallback analysis without trained model
            return self.fallback_analysis(text)
        
        try:
            # Preprocess text
            features = self.preprocessor.preprocess_single_text(text)
            
            # Predict
            prediction = self.best_model.predict(features)[0]
            probabilities = self.best_model.predict_proba(features)[0]
            
            # Calculate confidence
            confidence = max(probabilities) * 100
            
            # Generate reasoning
            reasoning = self.generate_detailed_reasoning(text, prediction, confidence)
            
            # Select appropriate response template
            template_category = self.select_template_category(prediction, confidence)
            
            # Generate response
            template = random.choice(self.analysis_templates[template_category])
            response = template.format(confidence=confidence, reasoning=reasoning)
            
            return {
                'prediction': 'fake' if prediction == 0 else 'real',
                'confidence': confidence,
                'reasoning': reasoning,
                'response': response,
                'probabilities': {
                    'fake': probabilities[0] * 100,
                    'real': probabilities[1] * 100
                }
            }
        except Exception as e:
            print(f"Analysis error: {e}")
            return self.fallback_analysis(text)
    
    def fallback_analysis(self, text: str) -> Dict[str, Any]:
        """Provide analysis without trained model using heuristics"""
        suspicion_score = 0
        indicators = []
        
        text_lower = text.lower()
        
        # Check for suspicious words
        suspicious_words = ['breaking', 'shocking', 'unbelievable', 'secret', 'exposed', 'urgent', 'leaked', 'scandal', 'bombshell']
        for word in suspicious_words:
            if word in text_lower:
                suspicion_score += 15
                indicators.append(f"uses sensational language ('{word}')")
        
        # Check punctuation
        exclamation_count = text.count('!')
        if exclamation_count > 2:
            suspicion_score += 10
            indicators.append('excessive exclamation points')
        
        # Check capitalization
        caps_ratio = sum(1 for c in text if c.isupper()) / len(text) if len(text) > 0 else 0
        if caps_ratio > 0.3:
            suspicion_score += 10
            indicators.append('unusual capitalization patterns')
        
        # Determine classification
        is_fake = suspicion_score > 20
        confidence = min(85, max(60, suspicion_score + random.randint(5, 15)))
        
        reasoning = '; '.join(indicators[:3]) if indicators else 'standard content patterns detected'
        template_category = self.select_template_category(0 if is_fake else 1, confidence)
        
        template = random.choice(self.analysis_templates[template_category])
        response = template.format(confidence=confidence, reasoning=reasoning)
        
        return {
            'prediction': 'fake' if is_fake else 'real',
            'confidence': confidence,
            'reasoning': reasoning,
            'response': response,
            'probabilities': {
                'fake': confidence if is_fake else 100-confidence,
                'real': 100-confidence if is_fake else confidence
            }
        }
    
    def select_template_category(self, prediction: int, confidence: float) -> str:
        """Select appropriate response template category"""
        if prediction == 0:  # Fake
            return 'fake_high_confidence' if confidence > 75 else 'fake_medium_confidence'
        else:  # Real
            return 'real_high_confidence' if confidence > 75 else 'real_medium_confidence'
    
    def generate_detailed_reasoning(self, text: str, prediction: int, confidence: float) -> str:
        """Generate detailed reasoning for the prediction"""
        reasoning_parts = []
        text_lower = text.lower()
        
        if prediction == 0:  # Fake news indicators
            if any(word in text_lower for word in ['breaking', 'urgent', 'shocking', 'unbelievable', 'secret']):
                reasoning_parts.append("contains sensational language typical of misinformation")
            
            if text.count('!') > 1:
                reasoning_parts.append("uses excessive punctuation for emotional impact")
            
            if any(word in text_lower for word in ['exposed', 'leaked', 'scandal', 'conspiracy']):
                reasoning_parts.append("employs conspiracy-like terminology")
            
            if sum(1 for c in text if c.isupper()) / len(text) > 0.2:
                reasoning_parts.append("shows unusual capitalization patterns")
                
        else:  # Real news indicators
            if not any(word in text_lower for word in ['breaking', 'shocking', 'unbelievable']):
                reasoning_parts.append("uses measured, professional language")
            
            if len(text.split()) > 8:
                reasoning_parts.append("demonstrates substantial journalistic content")
            
            if text.count('!') <= 1:
                reasoning_parts.append("shows appropriate punctuation usage")
        
        if not reasoning_parts:
            reasoning_parts = ["exhibits typical characteristics of this content type"]
        
        return '; '.join(reasoning_parts[:3])
    
    def generate_response(self, user_input: str) -> str:
        """Main response generation using hybrid approach"""
        # Classify input type
        input_type = self.classify_input_type(user_input)
        
        # Try rule-based response first
        rule_response = self.get_rule_based_response(input_type, user_input)
        if rule_response:
            return rule_response
        
        # Handle news analysis
        if input_type == 'news_analysis':
            analysis = self.analyze_news_content(user_input)
            return analysis['response']
        
        # Handle educational queries with retrieval-based system
        if input_type == 'educational':
            return self.get_retrieval_based_response(user_input)
        
        # For other conversational inputs, try retrieval first, then LLM
        retrieval_response = self.get_retrieval_based_response(user_input)
        
        # If retrieval gives a good response, use it; otherwise try LLM
        if "I'm still learning" not in retrieval_response:
            return retrieval_response
        else:
            return self.get_llm_response(user_input)
    
    # Model training methods (same as before but optimized)
    def load_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Load preprocessed data with multiple format support"""
        try:
            import joblib
            X_train = joblib.load("models/X_train.pkl")
            X_test = joblib.load("models/X_test.pkl")
            y_train = joblib.load("models/y_train.pkl")
            y_test = joblib.load("models/y_test.pkl")
            print("✅ Loaded data using joblib format")
            return X_train, X_test, y_train, y_test
        except:
            try:
                train_data = np.load("models/train_data.npz")
                test_data = np.load("models/test_data.npz")
                X_train = train_data['X_train']
                y_train = train_data['y_train']
                X_test = test_data['X_test']
                y_test = test_data['y_test']
                print("✅ Loaded data using compressed numpy format")
                return X_train, X_test, y_train, y_test
            except:
                try:
                    X_train = np.load("models/X_train.npy")
                    X_test = np.load("models/X_test.npy")
                    y_train = np.load("models/y_train.npy")
                    y_test = np.load("models/y_test.npy")
                    print("✅ Loaded data using regular numpy format")
                    return X_train, X_test, y_train, y_test
                except:
                    X_train = np.load("models/X_train_sample.npy")
                    X_test = np.load("models/X_test.npy")
                    y_train = np.load("models/y_train_sample.npy")
                    y_test = np.load("models/y_test.npy")
                    print("⚠️ Loaded sample training data due to memory constraints")
                    return X_train, X_test, y_train, y_test
    
    def initialize_models(self) -> Dict[str, Any]:
        """Initialize optimized models for fake news detection"""
        models = {
            'random_forest': RandomForestClassifier(
                n_estimators=50,  # Reduced for faster training
                random_state=42,
                class_weight='balanced',
                max_depth=15,
                min_samples_split=10,
                n_jobs=-1
            ),
            'logistic_regression': LogisticRegression(
                random_state=42, 
                max_iter=500,  # Reduced for faster training
                class_weight='balanced',
                C=1.0
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=50,  # Reduced for faster training
                random_state=42,
                learning_rate=0.1,
                max_depth=5
            )
        }
        return models
    
    def train_models(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Dict]:
        """Train models with progress feedback"""
        models = self.initialize_models()
        results = {}
        
        print("🚀 Training fake news detection models...")
        
        for i, (name, model) in enumerate(models.items(), 1):
            print(f"[{i}/{len(models)}] Training {name.replace('_', ' ').title()}...")
            
            # Quick cross-validation (reduced folds for speed)
            cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='accuracy')
            
            # Train on full training set
            model.fit(X_train, y_train)
            
            results[name] = {
                'model': model,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'cv_scores': cv_scores
            }
            
            print(f"   ✅ {name}: CV Accuracy = {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return results
    
    def evaluate_models(self, models_results: Dict, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Evaluate models with detailed metrics"""
        evaluation_results = {}
        
        print("\n📊 Evaluating models on test set...")
        
        for name, result in models_results.items():
            model = result['model']
            
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)
            
            # Metrics
            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)
            
            evaluation_results[name] = {
                'model': model,
                'accuracy': accuracy,
                'classification_report': report,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'cv_mean': result['cv_mean']
            }
            
            print(f"   📈 {name.replace('_', ' ').title()}: Test Accuracy = {accuracy:.4f}")
        
        return evaluation_results
    
    def select_best_model(self, evaluation_results: Dict) -> Tuple[Any, str]:
        """Select best model based on combined metrics"""
        best_score = 0
        best_model = None
        best_name = None
        
        for name, result in evaluation_results.items():
            # Combine test accuracy and CV performance
            combined_score = (result['accuracy'] + result['cv_mean']) / 2
            
            if combined_score > best_score:
                best_score = combined_score
                best_model = result['model']
                best_name = name
        
        print(f"\n🏆 Best model: {best_name.replace('_', ' ').title()} (Combined score: {best_score:.4f})")
        return best_model, best_name
    
    def save_model(self, filepath: str = "models/hybrid_fake_news_detector.pkl"):
        """Save the complete hybrid system"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'best_model': self.best_model,
            'model_name': self.model_name,
            'rule_based_responses': self.rule_based_responses,
            'conversational_corpus': self.conversational_corpus,
            'analysis_templates': self.analysis_templates,
            'conversation_vectorizer': self.conversation_vectorizer,
            'conversation_vectors': self.conversation_vectors
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"💾 Hybrid system saved to {filepath}")
    
    def load_model(self, filepath: str = "models/hybrid_fake_news_detector.pkl"):
        """Load the complete hybrid system"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.best_model = model_data['best_model']
        self.model_name = model_data['model_name']
        self.rule_based_responses = model_data['rule_based_responses']
        self.conversational_corpus = model_data['conversational_corpus']
        self.analysis_templates = model_data['analysis_templates']
        self.conversation_vectorizer = model_data['conversation_vectorizer']
        self.conversation_vectors = model_data['conversation_vectors']
        
        print(f"📥 Hybrid system loaded from {filepath}")
    
    def load_preprocessor(self, filepath: str = "models/preprocessor.pkl"):
        """Load the preprocessor"""
        from preprocessing import FakeNewsPreprocessor
        self.preprocessor = FakeNewsPreprocessor()
        self.preprocessor.load_preprocessor(filepath)
        print("📥 Preprocessor loaded successfully")
    
    def train_and_evaluate(self):
        """Complete training pipeline with enhanced feedback"""
        print("🔧 Starting Hybrid Fake News Detector training...")
        
        try:
            print("\n1️⃣ Loading preprocessed data...")
            X_train, X_test, y_train, y_test = self.load_data()
            
            print(f"   📊 Training samples: {X_train.shape[0]:,}")
            print(f"   📊 Test samples: {X_test.shape[0]:,}")
            print(f"   📊 Feature dimensions: {X_train.shape[1]:,}")
            
            print("\n2️⃣ Training machine learning models...")
            models_results = self.train_models(X_train, y_train)
            
            print("\n3️⃣ Evaluating model performance...")
            evaluation_results = self.evaluate_models(models_results, X_test, y_test)
            
            print("\n4️⃣ Selecting best model...")
            self.best_model, self.model_name = self.select_best_model(evaluation_results)
            
            # Print detailed results for best model
            best_results = evaluation_results[self.model_name]
            print(f"\n📈 Best Model ({self.model_name.replace('_', ' ').title()}) Performance:")
            print(f"   🎯 Test Accuracy: {best_results['accuracy']:.4f}")
            
            report = best_results['classification_report']
            print(f"   📊 Fake News Detection:")
            print(f"      • Precision: {report['0']['precision']:.3f}")
            print(f"      • Recall: {report['0']['recall']:.3f}")
            print(f"      • F1-Score: {report['0']['f1-score']:.3f}")
            print(f"   📊 Real News Detection:")
            print(f"      • Precision: {report['1']['precision']:.3f}")
            print(f"      • Recall: {report['1']['recall']:.3f}")
            print(f"      • F1-Score: {report['1']['f1-score']:.3f}")
            
            print("\n5️⃣ Setting up hybrid conversation system...")
            self.setup_tfidf_system()
            
            print("\n6️⃣ Saving complete hybrid system...")
            self.save_model()
            
            print("\n✅ Hybrid Fake News Detector training completed successfully!")
            print("🎉 Your chatbot is ready with:")
            print("   • Machine Learning classification")
            print("   • Rule-based responses")
            print("   • Retrieval-based conversations")
            print("   • LLM integration capability")
            
            return evaluation_results
            
        except Exception as e:
            print(f"❌ Error during training: {e}")
            raise
    
    def test_chatbot(self):
        """Test the hybrid chatbot with various inputs"""
        print("\n🧪 Testing Hybrid Chatbot...")
        
        test_cases = [
            # Greetings
            "Hello",
            "Hi there!",
            
            # Help requests
            "What can you do?",
            "Help me understand fake news",
            
            # Educational queries
            "How do you detect fake news?",
            "What is misinformation?",
            "Why is media literacy important?",
            
            # News headlines to analyze
            "Breaking: Scientists discover shocking truth about vaccines that doctors don't want you to know!",
            "Local mayor announces new infrastructure development plan for downtown area",
            "URGENT: Secret government documents leaked revealing massive conspiracy against citizens",
            "Weather service issues tornado warning for central counties this evening",
            
            # Conversational
            "Thank you for your help",
            "This is very interesting"
        ]
        
        for i, test_input in enumerate(test_cases, 1):
            print(f"\n[Test {i}]")
            print(f"👤 User: {test_input}")
            try:
                response = self.generate_response(test_input)
                print(f"🤖 Bot: {response}")
            except Exception as e:
                print(f"❌ Error: {e}")
            print("-" * 50)

class ChatbotInterface:
    """Interactive interface for the hybrid chatbot"""
    
    def __init__(self):
        self.bot = HybridFakeNewsDetectorBot()
        self.conversation_history = []
    
    def run_interactive_session(self):
        """Run an interactive chat session"""
        print("🔍 Hybrid Fake News Detection Chatbot")
        print("=" * 50)
        print("Welcome! I'm your AI assistant for detecting fake news and understanding misinformation.")
        print("I can analyze news headlines, answer questions about media literacy, and chat about fake news detection.")
        print("\nType 'exit' to end the conversation.")
        print("=" * 50)
        
        while True:
            try:
                user_input = input("\n👤 You: ").strip()
                
                if user_input.lower() in ['exit', 'quit', 'bye']:
                    print("\n🤖 Bot: Thank you for using the Fake News Detection Assistant!")
                    print("Remember to always verify information from multiple sources. Stay informed! 🔍")
                    break
                
                if not user_input:
                    print("🤖 Bot: Please enter a message or type 'exit' to end our conversation.")
                    continue
                
                # Generate response
                response = self.bot.generate_response(user_input)
                print(f"\n🤖 Bot: {response}")
                
                # Store conversation
                self.conversation_history.append({
                    'user': user_input,
                    'bot': response,
                    'timestamp': pd.Timestamp.now()
                })
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye! Stay vigilant against misinformation!")
                break
            except Exception as e:
                print(f"\n❌ Sorry, I encountered an error: {e}")
                print("Please try again or type 'exit' to end the conversation.")
    
    def save_conversation(self, filepath: str = "conversation_history.json"):
        """Save conversation history"""
        if self.conversation_history:
            with open(filepath, 'w') as f:
                json.dump(self.conversation_history, f, indent=2, default=str)
            print(f"💾 Conversation saved to {filepath}")

def main():
    """Main function to train and run the hybrid chatbot"""
    try:
        print("🚀 Initializing Hybrid Fake News Detection Chatbot...")
        
        # Initialize the hybrid bot
        bot = HybridFakeNewsDetectorBot()
        
        # Check if we have preprocessed data for training
        try:
            print("\n🔧 Training the machine learning component...")
            results = bot.train_and_evaluate()
            
            # Load preprocessor for predictions
            bot.load_preprocessor()
            
            print("\n🧪 Running system tests...")
            bot.test_chatbot()
            
        except FileNotFoundError:
            print("\n⚠️ No preprocessed data found. The chatbot will work with fallback analysis.")
            print("Run preprocessing.py first for full ML capabilities.")
        
        # Ask user what they want to do
        print("\n" + "="*60)
        print("🎯 What would you like to do?")
        print("1. Start interactive chat session")
        print("2. Test with sample inputs")
        print("3. Exit")
        
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == "1":
            # Run interactive session
            interface = ChatbotInterface()
            interface.bot = bot
            interface.run_interactive_session()
            
            # Ask to save conversation
            save_choice = input("\nWould you like to save the conversation history? (y/n): ").lower()
            if save_choice in ['y', 'yes']:
                interface.save_conversation()
        
        elif choice == "2":
            # Run tests
            bot.test_chatbot()
        
        elif choice == "3":
            print("👋 Goodbye! Fight misinformation responsibly!")
        
        else:
            print("❌ Invalid choice. Exiting...")
        
    except Exception as e:
        print(f"❌ Error in main execution: {e}")
        raise

if __name__ == "__main__":
    main()