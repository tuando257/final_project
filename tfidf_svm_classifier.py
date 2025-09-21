#!/usr/bin/env python3

"""
TF-IDF + SVM Classifier for ArXiv CS Papers
Predicts Discipline and Subfield from abstracts using TF-IDF vectorization and SVM classification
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
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, hamming_loss
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputClassifier

# Text preprocessing
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
import re
import string

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ArXivTfIdfSvmClassifier:
    """
    TF-IDF + SVM classifier for predicting CS disciplines and subfields from abstracts
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.discipline_classifier = None
        self.subfield_classifier = None
        self.tfidf_vectorizer = None
        self.discipline_encoder = None
        self.subfield_encoder = None
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        
        # Download required NLTK data
        self._download_nltk_data()
        
        # Get English stopwords
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            # Fallback if NLTK data not available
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
        """
        Preprocess text for TF-IDF vectorization
        
        Args:
            text: Raw text to preprocess
            
        Returns:
            Preprocessed text
        """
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
        
        # Basic tokenization if NLTK not available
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
            pass  # Skip lemmatization if not available
        
        # Join back to string
        return ' '.join(tokens)
    
    def load_data(self, json_file_path: str) -> pd.DataFrame:
        """
        Load and process data from arXiv JSON file
        
        Args:
            json_file_path: Path to the arXiv JSON file
            
        Returns:
            DataFrame with processed data
        """
        logger.info(f"Loading data from {json_file_path}")
        
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        papers = []
        
        for subfield_code, subfield_data in data.items():
            for paper in subfield_data['papers']:
                # Extract relevant fields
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
                    'all_subfields': paper.get('subfields_snake_case', []),
                    'all_disciplines': paper.get('disciplines', [])
                }
                papers.append(paper_info)
        
        df = pd.DataFrame(papers)
        
        # Remove papers without summaries
        df = df[df['summary'].notna() & (df['summary'] != '')]
        
        logger.info(f"Loaded {len(df)} papers with abstracts")
        
        # Print data distribution
        logger.info("Discipline distribution:")
        print(df['discipline_readable'].value_counts())
        logger.info("\nSubfield distribution:")
        print(df['subfield_readable'].value_counts().head(20))
        
        return df
    
    def prepare_features_and_labels(self, df: pd.DataFrame) -> Tuple[List[str], np.ndarray, np.ndarray]:
        """
        Prepare features (abstracts) and labels (discipline, subfield) for training
        
        Args:
            df: DataFrame with paper data
            
        Returns:
            Tuple of (processed_texts, discipline_labels, subfield_labels)
        """
        logger.info("Preprocessing texts and preparing labels...")
        
        # Preprocess abstracts
        processed_texts = [self.preprocess_text(text) for text in df['summary'].tolist()]
        
        # Encode labels
        self.discipline_encoder = LabelEncoder()
        self.subfield_encoder = MultiLabelBinarizer()
        
        discipline_labels = self.discipline_encoder.fit_transform(df['discipline_readable'])
        subfield_labels = self.subfield_encoder.fit_transform(df['all_subfields'])
        
        logger.info(f"Found {len(self.discipline_encoder.classes_)} unique disciplines")
        logger.info(f"Found {len(self.subfield_encoder.classes_)} unique subfields (for multi-label classification)")
        
        return processed_texts, discipline_labels, subfield_labels
    
    def create_tfidf_features(self, texts: List[str]) -> Any:
        """
        Create TF-IDF features from preprocessed texts
        
        Args:
            texts: List of preprocessed texts
            
        Returns:
            TF-IDF feature matrix
        """
        logger.info("Creating TF-IDF features...")
        
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=10000,  # Limit vocabulary size
            min_df=2,           # Ignore terms that appear in less than 2 documents
            max_df=0.95,        # Ignore terms that appear in more than 95% of documents
            ngram_range=(1, 2), # Use unigrams and bigrams
            sublinear_tf=True,  # Apply sublinear TF scaling
            norm='l2'           # L2 normalization
        )
        
        X = self.tfidf_vectorizer.fit_transform(texts)
        
        logger.info(f"Created TF-IDF matrix with shape: {X.shape}")
        logger.info(f"Vocabulary size: {len(self.tfidf_vectorizer.vocabulary_)}")
        
        return X
    
    def train_discipline_classifier(self, X_train, y_discipline_train, X_test, y_discipline_test):
        """Train SVM classifier for discipline prediction with best parameters."""
        logger.info("Training discipline classifier with pre-defined best parameters...")
        
        best_params = {'C': 1, 'gamma': 'scale', 'kernel': 'linear', 'probability': True, 'random_state': self.random_state}
        logger.info(f"Using parameters: {best_params}")

        self.discipline_classifier = SVC(**best_params)
        self.discipline_classifier.fit(X_train, y_discipline_train)
        
        logger.info("Discipline classifier training completed.")
        
        # Evaluate on test set
        y_pred = self.discipline_classifier.predict(X_test)
        accuracy = accuracy_score(y_discipline_test, y_pred)
        discipline_hamming = hamming_loss(y_discipline_test, y_pred)

        logger.info(f"Discipline classifier test accuracy: {accuracy:.4f}")
        logger.info(f"Discipline classifier Hamming loss: {discipline_hamming:.4f}")
        
        # Store metrics
        self.discipline_metrics = {
            'best_params': best_params,
            'cv_score': 'N/A (GridSearch skipped)',
            'test_accuracy': accuracy,
            'hamming_loss': discipline_hamming,
            'classification_report': classification_report(
                y_discipline_test, y_pred, 
                target_names=self.discipline_encoder.classes_
            )
        }
        
        print("\nDiscipline Classification Report:")
        print(self.discipline_metrics['classification_report'])
        
        return self.discipline_classifier
    
    def train_subfield_classifier(self, X_train, y_subfield_train, X_test, y_subfield_test):
        """Train multi-label SVM classifier for subfield prediction with best parameters."""
        logger.info("Training subfield classifier (multi-label) with pre-defined best parameters...")

        # Best parameters for the base SVC estimator
        best_estimator_params = {'C': 10, 'gamma': 'scale', 'kernel': 'linear', 'probability': True, 'random_state': self.random_state}
        logger.info(f"Using base estimator parameters: {best_estimator_params}")
        
        svm = SVC(**best_estimator_params)
        self.subfield_classifier = MultiOutputClassifier(svm, n_jobs=-1)
        
        self.subfield_classifier.fit(X_train, y_subfield_train)
        
        logger.info("Subfield classifier training completed.")
        
        # Evaluate on test set
        y_pred = self.subfield_classifier.predict(X_test)
        accuracy = accuracy_score(y_subfield_test, y_pred) # Subset accuracy
        subfield_hamming = hamming_loss(y_subfield_test, y_pred)

        logger.info(f"Subfield classifier test accuracy (subset accuracy): {accuracy:.4f}")
        logger.info(f"Subfield classifier Hamming loss: {subfield_hamming:.4f}")
        
        # Calculate Top-k accuracy
        top3_acc = 0.0
        top5_acc = 0.0
        try:
            subfield_probas_list = self.subfield_classifier.predict_proba(X_test)
            # Transpose to get (n_samples, n_labels)
            subfield_probas = np.array([p[:, 1] for p in subfield_probas_list]).T

            def top_k_accuracy(y_true, y_pred_proba, k):
                top_k_preds = np.argsort(y_pred_proba, axis=1)[:, -k:]
                hits = [1 if np.any(np.isin(top_k_preds[i], np.where(y_true[i] == 1)[0])) else 0 for i in range(len(y_true))]
                return np.mean(hits)

            top3_acc = top_k_accuracy(y_subfield_test, subfield_probas, 3)
            top5_acc = top_k_accuracy(y_subfield_test, subfield_probas, 5)

            logger.info(f"Subfield classifier Top-3 accuracy: {top3_acc:.4f}")
            logger.info(f"Subfield classifier Top-5 accuracy: {top5_acc:.4f}")
        except Exception as e:
            logger.warning(f"Could not calculate Top-k accuracy: {e}")
        
        # Store metrics
        self.subfield_metrics = {
            'best_params': {'estimator__C': 10, 'estimator__gamma': 'scale', 'estimator__kernel': 'linear'},
            'cv_score': 'N/A (GridSearch skipped)',
            'test_accuracy': accuracy,
            'hamming_loss': subfield_hamming,
            'top3_accuracy': top3_acc,
            'top5_accuracy': top5_acc,
            'classification_report': classification_report(
                y_subfield_test, y_pred, 
                target_names=self.subfield_encoder.classes_,
                zero_division=0
            )
        }
        
        print("\nSubfield Classification Report (Multi-label):")
        print(self.subfield_metrics['classification_report'])
        
        return self.subfield_classifier
    
    def train(self, json_file_path: str, test_size: float = 0.2):
        """
        Complete training pipeline
        
        Args:
            json_file_path: Path to arXiv JSON data
            test_size: Fraction of data to use for testing
        """
        logger.info("Starting training pipeline...")
        
        # Load and prepare data
        df = self.load_data(json_file_path)
        texts, discipline_labels, subfield_labels = self.prepare_features_and_labels(df)
        
        # Create TF-IDF features
        X = self.create_tfidf_features(texts)
        
        # Split data
        X_train, X_test, y_discipline_train, y_discipline_test, y_subfield_train, y_subfield_test = train_test_split(
            X, discipline_labels, subfield_labels, 
            test_size=test_size, random_state=self.random_state, stratify=discipline_labels
        )
        
        logger.info(f"Training set size: {X_train.shape[0]}")
        logger.info(f"Test set size: {X_test.shape[0]}")
        
        # Train classifiers
        self.train_discipline_classifier(X_train, y_discipline_train, X_test, y_discipline_test)
        self.train_subfield_classifier(X_train, y_subfield_train, X_test, y_subfield_test)
        
        # Create confusion matrices
        try:
            self.plot_confusion_matrices(X_test, y_discipline_test, y_subfield_test)
        except Exception as e:
            logger.warning(f"Could not create confusion matrices: {e}")
        
        logger.info("Training completed successfully!")
    
    def predict(self, abstract: str) -> Dict[str, Any]:
        """
        Predict discipline and subfield for a single abstract
        
        Args:
            abstract: Paper abstract text
            
        Returns:
            Dictionary with predictions and probabilities
        """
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
        
        # Predict subfield (multi-label)
        subfield_pred_binary = self.subfield_classifier.predict(X)
        subfield_names = self.subfield_encoder.inverse_transform(subfield_pred_binary)[0]
        
        # Get probabilities for subfields. predict_proba returns a list of (n_samples, n_classes) arrays.
        # For SVC, n_classes is 2 (not label, is label). We want the probability for "is label".
        subfield_probas = self.subfield_classifier.predict_proba(X)
        subfield_confidences = [p[0, 1] for p in subfield_probas]

        # Combine predicted labels with their confidences
        subfield_predictions_with_conf = []
        for i, class_name in enumerate(self.subfield_encoder.classes_):
            if class_name in subfield_names:
                subfield_predictions_with_conf.append({
                    'name': class_name,
                    'confidence': subfield_confidences[i]
                })
        
        # Sort by confidence
        subfield_predictions_with_conf.sort(key=lambda x: x['confidence'], reverse=True)

        # Get top probabilities for all possible subfields
        all_subfield_probs = [
            (self.subfield_encoder.classes_[i], prob) 
            for i, prob in enumerate(subfield_confidences)
        ]
        all_subfield_probs.sort(key=lambda x: x[1], reverse=True)
        
        # Get top probabilities for discipline
        discipline_top_probs = [(self.discipline_encoder.classes_[i], prob) 
                               for i, prob in enumerate(discipline_proba)]
        discipline_top_probs.sort(key=lambda x: x[1], reverse=True)
        
        return {
            'discipline': {
                'prediction': discipline_name,
                'confidence': max(discipline_proba),
                'top_3_probabilities': discipline_top_probs[:3]
            },
            'subfield': {
                'predictions': subfield_predictions_with_conf,
                'top_3_probabilities': all_subfield_probs[:3]
            }
        }
    
    def plot_confusion_matrices(self, X_test, y_discipline_test, y_subfield_test):
        """Plot confusion matrix for the discipline classifier."""
        try:
            # For multi-label subfield, a single confusion matrix is not appropriate.
            # We will plot only for the discipline.
            plt.figure(figsize=(10, 8))
            
            # Discipline confusion matrix
            y_discipline_pred = self.discipline_classifier.predict(X_test)
            cm_discipline = confusion_matrix(y_discipline_test, y_discipline_pred)
            
            ax = sns.heatmap(cm_discipline, annot=True, fmt='d',
                       xticklabels=self.discipline_encoder.classes_,
                       yticklabels=self.discipline_encoder.classes_)
            ax.set_title('Discipline Classification Confusion Matrix')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            
            plt.tight_layout()
            plt.savefig('discipline_confusion_matrix.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            logger.info("Discipline confusion matrix saved as 'discipline_confusion_matrix.png'")
            logger.info("Subfield confusion matrix is not generated for multi-label classification.")
        except Exception as e:
            logger.warning(f"Could not create confusion matrices: {e}")
    
    def save_model(self, filename: str = None):
        """Save the trained model"""
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"tfidf_svm_classifier_{timestamp}.pkl"
        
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
        logger.info(f"Model saved to {filename}")
        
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
        
        logger.info(f"Model loaded from {filename}")
    
    def get_feature_importance(self, top_n: int = 20) -> Dict[str, List[Tuple[str, float]]]:
        """
        Get most important features for each classifier
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            Dictionary with top features for each classifier
        """
        if not self.tfidf_vectorizer:
            raise ValueError("Model not trained yet.")
        
        feature_names = self.tfidf_vectorizer.get_feature_names_out()
        
        results = {}
        
        # Discipline classifier feature importance
        if hasattr(self.discipline_classifier, 'coef_'):
            # For linear SVM, use coefficients
            discipline_coefs = np.abs(self.discipline_classifier.coef_).mean(axis=0)
            discipline_top_indices = np.argsort(discipline_coefs)[-top_n:][::-1]
            
            results['discipline'] = [
                (feature_names[i], discipline_coefs[i]) 
                for i in discipline_top_indices
            ]
        
        # Subfield classifier feature importance  
        if hasattr(self.subfield_classifier, 'estimators_') and \
           self.subfield_classifier.estimators_ and \
           hasattr(self.subfield_classifier.estimators_[0], 'coef_'):
            
            # For multi-output linear SVM, average coefficients across all output classifiers
            coefs = np.array([est.coef_.ravel() for est in self.subfield_classifier.estimators_])
            subfield_coefs = np.abs(coefs).mean(axis=0)
            
            subfield_top_indices = np.argsort(subfield_coefs)[-top_n:][::-1]
            
            results['subfield'] = [
                (feature_names[i], subfield_coefs[i]) 
                for i in subfield_top_indices
            ]
        
        return results


def main():
    """Main function to demonstrate the classifier"""
    import argparse
    
    parser = argparse.ArgumentParser(description="TF-IDF + SVM Classifier for ArXiv CS Papers")
    parser.add_argument("json_file", help="Path to arXiv JSON file")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test set size (default: 0.2)")
    parser.add_argument("--save-model", help="Save model to file")
    parser.add_argument("--load-model", help="Load model from file")
    parser.add_argument("--predict", help="Predict discipline/subfield for given abstract")
    
    args = parser.parse_args()
    
    classifier = ArXivTfIdfSvmClassifier()
    
    if args.load_model:
        # Load existing model
        classifier.load_model(args.load_model)
        logger.info("Model loaded successfully")
    else:
        # Train new model
        classifier.train(args.json_file, test_size=args.test_size)
        
        # Save model if requested
        if args.save_model:
            classifier.save_model(args.save_model)
    
    # Test prediction if requested
    if args.predict:
        result = classifier.predict(args.predict)
        print(f"\nPrediction Results:")
        print(f"Discipline: {result['discipline']['prediction']} (confidence: {result['discipline']['confidence']:.3f})")
        
        print("\nPredicted Subfields:")
        if result['subfield']['predictions']:
            for pred in result['subfield']['predictions']:
                print(f"  - {pred['name']} (confidence: {pred['confidence']:.3f})")
        else:
            print("  No subfields predicted.")
        
        print(f"\nTop 3 Discipline Probabilities:")
        for name, prob in result['discipline']['top_3_probabilities']:
            print(f"  {name}: {prob:.3f}")
        
        print(f"\nTop 3 Subfield Probabilities:")
        for name, prob in result['subfield']['top_3_probabilities']:
            print(f"  {name}: {prob:.3f}")
    
    # Show feature importance
    try:
        importance = classifier.get_feature_importance()
        
        if 'discipline' in importance:
            print(f"\nTop Features for Discipline Classification:")
            for feature, score in importance['discipline'][:10]:
                print(f"  {feature}: {score:.4f}")
        
        if 'subfield' in importance:
            print(f"\nTop Features for Subfield Classification:")
            for feature, score in importance['subfield'][:10]:
                print(f"  {feature}: {score:.4f}")
    except Exception as e:
        logger.warning(f"Could not extract feature importance: {e}")


if __name__ == "__main__":
    main() 
