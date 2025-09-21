#!/usr/bin/env python3

"""
Enhanced TF-IDF + SVM Classifier with Train/Val/Test Split
Proper three-way data splitting for more robust evaluation
"""

import json
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import logging
from pathlib import Path
import joblib
from datetime import datetime

# Machine Learning libraries
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV, validation_curve
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

# Text preprocessing
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import re
import string

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ArXivTfIdfSvmClassifierWithVal:
    """
    Enhanced TF-IDF + SVM classifier with proper Train/Validation/Test split
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.discipline_classifier = None
        self.subfield_classifier = None
        self.tfidf_vectorizer = None
        self.discipline_encoder = None
        self.subfield_encoder = None
        self.lemmatizer = WordNetLemmatizer()
        
        # Download required NLTK data
        self._download_nltk_data()
        
        # Get English stopwords
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            self.stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        
        # Add CS-specific stopwords
        cs_stopwords = {
            'paper', 'approach', 'method', 'model', 'result', 'study', 'research',
            'analysis', 'algorithm', 'technique', 'framework', 'system', 'work',
            'show', 'present', 'propose', 'evaluate', 'experiment', 'performance',
            'data', 'problem', 'solution', 'based', 'using', 'used', 'new'
        }
        self.stop_words.update(cs_stopwords)
        
        # Performance metrics storage
        self.discipline_metrics = {}
        self.subfield_metrics = {}
        
    def _download_nltk_data(self):
        """Download required NLTK data"""
        try:
            nltk.data.find('tokenizers/punkt')
            nltk.data.find('corpora/stopwords')
            nltk.data.find('corpora/wordnet')
        except:
            try:
                logger.info("Downloading required NLTK data...")
                nltk.download('punkt', quiet=True)
                nltk.download('stopwords', quiet=True)
                nltk.download('wordnet', quiet=True)
            except:
                logger.warning("Could not download NLTK data. Using basic preprocessing.")
    
    def preprocess_text(self, text: str) -> str:
        """Preprocess text for TF-IDF vectorization"""
        if not text or pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs, emails, and special patterns
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'\$[^$]*\$', '', text)  # Remove LaTeX math
        
        # Remove punctuation and digits
        text = re.sub(r'[{}]'.format(re.escape(string.punctuation)), ' ', text)
        text = re.sub(r'\d+', '', text)
        
        # Basic tokenization
        try:
            tokens = word_tokenize(text)
        except:
            tokens = text.split()
        
        # Remove stopwords and short words
        tokens = [token for token in tokens if token not in self.stop_words and len(token) > 2]
        
        # Lemmatize if available
        try:
            tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        except:
            pass
        
        return ' '.join(tokens)
    
    def load_data(self, json_file_path: str) -> pd.DataFrame:
        """Load and process data from arXiv JSON file"""
        logger.info(f"Loading data from {json_file_path}")
        
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        papers = []
        
        for subfield_code, subfield_data in data.items():
            for paper in subfield_data['papers']:
                paper_info = {
                    'id': paper.get('id', ''),
                    'title': paper.get('title', ''),
                    'summary': paper.get('summary', ''),
                    'authors': paper.get('authors', []),
                    'categories': paper.get('categories', []),
                    'discipline': paper.get('discipline', ''),
                    'discipline_readable': paper.get('discipline_readable', ''),
                    'subfield_snake_case': paper.get('subfield_snake_case', ''),
                    'subfield_readable': paper.get('subfield_readable', ''),
                    'subfield_code': paper.get('subfield_code', ''),
                }
                papers.append(paper_info)
        
        df = pd.DataFrame(papers)
        df = df[df['summary'].notna() & (df['summary'] != '')]
        
        logger.info(f"Loaded {len(df)} papers with abstracts")
        logger.info("Discipline distribution:")
        print(df['discipline_readable'].value_counts())
        logger.info("\nSubfield distribution:")
        print(df['subfield_readable'].value_counts().head(20))
        
        return df
    
    def create_train_val_test_split(self, df: pd.DataFrame, 
                                   train_size: float = 0.6, 
                                   val_size: float = 0.2, 
                                   test_size: float = 0.2) -> Tuple:
        """
        Create proper Train/Validation/Test split
        
        Args:
            df: DataFrame with paper data
            train_size: Fraction for training (default: 60%)
            val_size: Fraction for validation (default: 20%)
            test_size: Fraction for testing (default: 20%)
            
        Returns:
            Tuple of split datasets
        """
        # Validate split sizes
        if abs(train_size + val_size + test_size - 1.0) > 1e-6:
            raise ValueError("Split sizes must sum to 1.0")
        
        logger.info(f"Creating Train/Val/Test split: {train_size:.1%}/{val_size:.1%}/{test_size:.1%}")
        
        # Preprocess abstracts
        processed_texts = [self.preprocess_text(text) for text in df['summary'].tolist()]
        
        # Encode labels
        self.discipline_encoder = LabelEncoder()
        self.subfield_encoder = LabelEncoder()
        
        discipline_labels = self.discipline_encoder.fit_transform(df['discipline_readable'])
        subfield_labels = self.subfield_encoder.fit_transform(df['subfield_readable'])
        
        # First split: Train vs (Val + Test)
        val_test_size = val_size + test_size
        X_train, X_val_test, y_disc_train, y_disc_val_test, y_sub_train, y_sub_val_test = train_test_split(
            processed_texts, discipline_labels, subfield_labels,
            test_size=val_test_size, random_state=self.random_state, stratify=discipline_labels
        )
        
        # Second split: Val vs Test
        relative_test_size = test_size / val_test_size
        X_val, X_test, y_disc_val, y_disc_test, y_sub_val, y_sub_test = train_test_split(
            X_val_test, y_disc_val_test, y_sub_val_test,
            test_size=relative_test_size, random_state=self.random_state, stratify=y_disc_val_test
        )
        
        logger.info(f"Split sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return X_train, X_val, X_test, y_disc_train, y_disc_val, y_disc_test, y_sub_train, y_sub_val, y_sub_test
    
    def create_tfidf_features(self, X_train: List[str], X_val: List[str], X_test: List[str]) -> Tuple:
        """Create TF-IDF features for all splits"""
        logger.info("Creating TF-IDF features...")
        
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=10000,
            min_df=2,
            max_df=0.95,
            ngram_range=(1, 2),
            sublinear_tf=True,
            norm='l2'
        )
        
        # Fit only on training data
        X_train_tfidf = self.tfidf_vectorizer.fit_transform(X_train)
        
        # Transform validation and test data
        X_val_tfidf = self.tfidf_vectorizer.transform(X_val)
        X_test_tfidf = self.tfidf_vectorizer.transform(X_test)
        
        logger.info(f"TF-IDF matrix shapes - Train: {X_train_tfidf.shape}, Val: {X_val_tfidf.shape}, Test: {X_test_tfidf.shape}")
        logger.info(f"Vocabulary size: {len(self.tfidf_vectorizer.vocabulary_)}")
        
        return X_train_tfidf, X_val_tfidf, X_test_tfidf
    
    def hyperparameter_tuning_with_validation(self, X_train, y_train, X_val, y_val, task_name: str):
        """
        Perform hyperparameter tuning using validation set
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            task_name: 'discipline' or 'subfield'
            
        Returns:
            Best SVM classifier
        """
        logger.info(f"Hyperparameter tuning for {task_name} classifier...")
        
        # Define parameter grid
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto', 0.001, 0.01]
        }
        
        best_score = 0
        best_params = None
        best_classifier = None
        
        # Manual grid search using validation set
        for C in param_grid['C']:
            for kernel in param_grid['kernel']:
                for gamma in param_grid['gamma']:
                    if kernel == 'linear' and gamma != 'scale':
                        continue  # Skip gamma for linear kernel
                    
                    # Train classifier
                    svm = SVC(C=C, kernel=kernel, gamma=gamma, random_state=self.random_state, probability=True)
                    svm.fit(X_train, y_train)
                    
                    # Evaluate on validation set
                    val_score = svm.score(X_val, y_val)
                    
                    if val_score > best_score:
                        best_score = val_score
                        best_params = {'C': C, 'kernel': kernel, 'gamma': gamma}
                        best_classifier = svm
                    
                    logger.info(f"  {task_name} - C={C}, kernel={kernel}, gamma={gamma}: val_score={val_score:.4f}")
        
        logger.info(f"Best {task_name} parameters: {best_params}")
        logger.info(f"Best {task_name} validation score: {best_score:.4f}")
        
        return best_classifier, best_params, best_score
    
    def train(self, json_file_path: str, 
              train_size: float = 0.6, 
              val_size: float = 0.2, 
              test_size: float = 0.2):
        """
        Complete training pipeline with Train/Val/Test split
        
        Args:
            json_file_path: Path to arXiv JSON data
            train_size: Fraction for training
            val_size: Fraction for validation  
            test_size: Fraction for testing
        """
        logger.info("Starting enhanced training pipeline with Train/Val/Test split...")
        
        # Load and prepare data
        df = self.load_data(json_file_path)
        
        # Create Train/Val/Test split
        X_train, X_val, X_test, y_disc_train, y_disc_val, y_disc_test, y_sub_train, y_sub_val, y_sub_test = \
            self.create_train_val_test_split(df, train_size, val_size, test_size)
        
        # Create TF-IDF features
        X_train_tfidf, X_val_tfidf, X_test_tfidf = self.create_tfidf_features(X_train, X_val, X_test)
        
        # Train discipline classifier
        self.discipline_classifier, disc_params, disc_val_score = \
            self.hyperparameter_tuning_with_validation(X_train_tfidf, y_disc_train, X_val_tfidf, y_disc_val, 'discipline')
        
        # Train subfield classifier
        self.subfield_classifier, sub_params, sub_val_score = \
            self.hyperparameter_tuning_with_validation(X_train_tfidf, y_sub_train, X_val_tfidf, y_sub_val, 'subfield')
        
        # Final evaluation on test set
        logger.info("\n" + "="*60)
        logger.info("FINAL EVALUATION ON TEST SET")
        logger.info("="*60)
        
        # Discipline test evaluation
        y_disc_pred = self.discipline_classifier.predict(X_test_tfidf)
        disc_test_accuracy = accuracy_score(y_disc_test, y_disc_pred)
        
        # Subfield test evaluation
        y_sub_pred = self.subfield_classifier.predict(X_test_tfidf)
        sub_test_accuracy = accuracy_score(y_sub_test, y_sub_pred)
        
        # Store comprehensive metrics
        self.discipline_metrics = {
            'best_params': disc_params,
            'validation_score': disc_val_score,
            'test_accuracy': disc_test_accuracy,
            'classification_report': classification_report(
                y_disc_test, y_disc_pred, target_names=self.discipline_encoder.classes_
            )
        }
        
        self.subfield_metrics = {
            'best_params': sub_params,
            'validation_score': sub_val_score,
            'test_accuracy': sub_test_accuracy,
            'classification_report': classification_report(
                y_sub_test, y_sub_pred, target_names=self.subfield_encoder.classes_
            )
        }
        
        # Print results
        print(f"\n📊 DISCIPLINE CLASSIFIER RESULTS:")
        print(f"  Validation Accuracy: {disc_val_score:.4f}")
        print(f"  Test Accuracy: {disc_test_accuracy:.4f}")
        print(f"  Best Parameters: {disc_params}")
        print(f"\n{self.discipline_metrics['classification_report']}")
        
        print(f"\n📊 SUBFIELD CLASSIFIER RESULTS:")
        print(f"  Validation Accuracy: {sub_val_score:.4f}")
        print(f"  Test Accuracy: {sub_test_accuracy:.4f}")
        print(f"  Best Parameters: {sub_params}")
        print(f"\n{self.subfield_metrics['classification_report']}")
        
        # Create visualizations
        try:
            self.plot_results(X_test_tfidf, y_disc_test, y_sub_test)
        except Exception as e:
            logger.warning(f"Could not create plots: {e}")
        
        logger.info("Enhanced training completed successfully!")
        
        return {
            'discipline_metrics': self.discipline_metrics,
            'subfield_metrics': self.subfield_metrics
        }
    
    def plot_results(self, X_test_tfidf, y_disc_test, y_sub_test):
        """Create comprehensive result visualizations"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 16))
        
        # Discipline confusion matrix
        y_disc_pred = self.discipline_classifier.predict(X_test_tfidf)
        cm_disc = confusion_matrix(y_disc_test, y_disc_pred)
        
        sns.heatmap(cm_disc, annot=True, fmt='d', ax=ax1,
                   xticklabels=self.discipline_encoder.classes_,
                   yticklabels=self.discipline_encoder.classes_)
        ax1.set_title('Discipline Classification - Test Set Confusion Matrix')
        ax1.set_xlabel('Predicted')
        ax1.set_ylabel('Actual')
        
        # Subfield confusion matrix (top classes)
        y_sub_pred = self.subfield_classifier.predict(X_test_tfidf)
        cm_sub = confusion_matrix(y_sub_test, y_sub_pred)
        
        if len(self.subfield_encoder.classes_) > 10:
            unique, counts = np.unique(y_sub_test, return_counts=True)
            top_indices = np.argsort(counts)[-10:]
            cm_sub_filtered = cm_sub[np.ix_(top_indices, top_indices)]
            top_classes = self.subfield_encoder.classes_[top_indices]
            
            sns.heatmap(cm_sub_filtered, annot=True, fmt='d', ax=ax2,
                       xticklabels=top_classes, yticklabels=top_classes)
            ax2.set_title('Subfield Classification - Test Set Confusion Matrix (Top 10)')
        else:
            sns.heatmap(cm_sub, annot=True, fmt='d', ax=ax2,
                       xticklabels=self.subfield_encoder.classes_,
                       yticklabels=self.subfield_encoder.classes_)
            ax2.set_title('Subfield Classification - Test Set Confusion Matrix')
        
        ax2.set_xlabel('Predicted')
        ax2.set_ylabel('Actual')
        
        # Performance comparison
        metrics_data = {
            'Classifier': ['Discipline', 'Subfield'],
            'Validation Accuracy': [
                self.discipline_metrics['validation_score'],
                self.subfield_metrics['validation_score']
            ],
            'Test Accuracy': [
                self.discipline_metrics['test_accuracy'],
                self.subfield_metrics['test_accuracy']
            ]
        }
        
        x = np.arange(len(metrics_data['Classifier']))
        width = 0.35
        
        ax3.bar(x - width/2, metrics_data['Validation Accuracy'], width, label='Validation Accuracy', alpha=0.8)
        ax3.bar(x + width/2, metrics_data['Test Accuracy'], width, label='Test Accuracy', alpha=0.8)
        
        ax3.set_xlabel('Classifier')
        ax3.set_ylabel('Accuracy')
        ax3.set_title('Model Performance Comparison')
        ax3.set_xticks(x)
        ax3.set_xticklabels(metrics_data['Classifier'])
        ax3.legend()
        ax3.set_ylim(0, 1)
        
        # Add accuracy values on bars
        for i, (val_acc, test_acc) in enumerate(zip(metrics_data['Validation Accuracy'], metrics_data['Test Accuracy'])):
            ax3.text(i - width/2, val_acc + 0.01, f'{val_acc:.3f}', ha='center', va='bottom')
            ax3.text(i + width/2, test_acc + 0.01, f'{test_acc:.3f}', ha='center', va='bottom')
        
        # Data split visualization
        train_size = 0.6  # Default from function call
        val_size = 0.2
        test_size = 0.2
        
        sizes = [train_size, val_size, test_size]
        labels = ['Training (60%)', 'Validation (20%)', 'Test (20%)']
        colors = ['#ff9999', '#66b3ff', '#99ff99']
        
        ax4.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax4.set_title('Train/Validation/Test Split')
        
        plt.tight_layout()
        plt.savefig('enhanced_classifier_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info("Results visualization saved as 'enhanced_classifier_results.png'")
    
    def predict(self, abstract: str) -> Dict[str, Any]:
        """Predict discipline and subfield for a single abstract"""
        if not all([self.discipline_classifier, self.subfield_classifier, self.tfidf_vectorizer]):
            raise ValueError("Model not trained yet. Call train() first.")
        
        # Preprocess text
        processed_text = self.preprocess_text(abstract)
        
        # Vectorize
        X = self.tfidf_vectorizer.transform([processed_text])
        
        # Predict discipline
        discipline_pred = self.discipline_classifier.predict(X)[0]
        discipline_proba = self.discipline_classifier.predict_proba(X)[0]
        discipline_name = self.discipline_encoder.inverse_transform([discipline_pred])[0]
        
        # Predict subfield
        subfield_pred = self.subfield_classifier.predict(X)[0]
        subfield_proba = self.subfield_classifier.predict_proba(X)[0]
        subfield_name = self.subfield_encoder.inverse_transform([subfield_pred])[0]
        
        # Get top probabilities
        discipline_top_probs = [(self.discipline_encoder.classes_[i], prob) 
                               for i, prob in enumerate(discipline_proba)]
        discipline_top_probs.sort(key=lambda x: x[1], reverse=True)
        
        subfield_top_probs = [(self.subfield_encoder.classes_[i], prob) 
                             for i, prob in enumerate(subfield_proba)]
        subfield_top_probs.sort(key=lambda x: x[1], reverse=True)
        
        return {
            'discipline': {
                'prediction': discipline_name,
                'confidence': max(discipline_proba),
                'top_3_probabilities': discipline_top_probs[:3]
            },
            'subfield': {
                'prediction': subfield_name,
                'confidence': max(subfield_proba),
                'top_3_probabilities': subfield_top_probs[:3]
            }
        }
    
    def save_model(self, filename: str = None):
        """Save the trained model"""
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"enhanced_tfidf_svm_classifier_{timestamp}.pkl"
        
        model_data = {
            'discipline_classifier': self.discipline_classifier,
            'subfield_classifier': self.subfield_classifier,
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'discipline_encoder': self.discipline_encoder,
            'subfield_encoder': self.subfield_encoder,
            'discipline_metrics': self.discipline_metrics,
            'subfield_metrics': self.subfield_metrics,
            'stop_words': self.stop_words
        }
        
        joblib.dump(model_data, filename)
        logger.info(f"Enhanced model saved to {filename}")
        
        return filename
    
    def load_model(self, filename: str):
        """Load a trained model"""
        model_data = joblib.load(filename)
        
        self.discipline_classifier = model_data['discipline_classifier']
        self.subfield_classifier = model_data['subfield_classifier']
        self.tfidf_vectorizer = model_data['tfidf_vectorizer']
        self.discipline_encoder = model_data['discipline_encoder']
        self.subfield_encoder = model_data['subfield_encoder']
        self.discipline_metrics = model_data.get('discipline_metrics', {})
        self.subfield_metrics = model_data.get('subfield_metrics', {})
        self.stop_words = model_data.get('stop_words', set())
        
        logger.info(f"Enhanced model loaded from {filename}")


def main():
    """Main function for enhanced classifier"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Enhanced TF-IDF + SVM Classifier with Train/Val/Test Split")
    parser.add_argument("json_file", help="Path to arXiv JSON file")
    parser.add_argument("--train-size", type=float, default=0.6, help="Training set size (default: 0.6)")
    parser.add_argument("--val-size", type=float, default=0.2, help="Validation set size (default: 0.2)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test set size (default: 0.2)")
    parser.add_argument("--save-model", help="Save model to file")
    parser.add_argument("--load-model", help="Load model from file")
    parser.add_argument("--predict", help="Predict discipline/subfield for given abstract")
    
    args = parser.parse_args()
    
    # Validate split sizes
    if abs(args.train_size + args.val_size + args.test_size - 1.0) > 1e-6:
        print("Error: Train, validation, and test sizes must sum to 1.0")
        return
    
    classifier = ArXivTfIdfSvmClassifierWithVal()
    
    if args.load_model:
        classifier.load_model(args.load_model)
        logger.info("Enhanced model loaded successfully")
    else:
        classifier.train(args.json_file, args.train_size, args.val_size, args.test_size)
        
        if args.save_model:
            classifier.save_model(args.save_model)
    
    if args.predict:
        result = classifier.predict(args.predict)
        print(f"\n🎯 Prediction Results:")
        print(f"Discipline: {result['discipline']['prediction']} (confidence: {result['discipline']['confidence']:.3f})")
        print(f"Subfield: {result['subfield']['prediction']} (confidence: {result['subfield']['confidence']:.3f})")


if __name__ == "__main__":
    main() 