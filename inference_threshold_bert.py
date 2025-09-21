#!/usr/bin/env python3

"""
Threshold Optimization for Trained BERT Classifier
Optimizes classification thresholds on validation set to improve F1 scores
Uses the already trained model from bert_model_subfield/ - NO RETRAINING!
"""

import json
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import logging
from pathlib import Path
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Import the same components from bert_classifier
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ArXivDataset(Dataset):
    """Custom dataset for ArXiv abstracts (same as bert_classifier.py)"""
    
    def __init__(self, texts: List[str], discipline_labels: np.ndarray, 
                 subfield_labels: np.ndarray, tokenizer, max_length: int = 512):
        self.texts = texts
        self.discipline_labels = discipline_labels
        self.subfield_labels = subfield_labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        discipline_label = self.discipline_labels[idx]
        subfield_label = self.subfield_labels[idx]
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'discipline_label': torch.tensor(discipline_label, dtype=torch.long),
            'subfield_label': torch.tensor(subfield_label, dtype=torch.float)
        }


class BERTMultiTaskClassifier(nn.Module):
    """BERT model with two classification heads (same as bert_classifier.py)"""
    
    def __init__(self, model_name: str, num_disciplines: int, num_subfields: int, 
                 dropout: float = 0.1):
        super().__init__()
        
        # Load pre-trained BERT
        self.bert = AutoModel.from_pretrained(model_name)
        self.config = self.bert.config
        hidden_size = self.config.hidden_size
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Classification heads
        self.discipline_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_disciplines)
        )
        
        self.subfield_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_subfields)
        )
    
    def forward(self, input_ids, attention_mask):
        # Get BERT outputs
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Use pooled output (CLS token)
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        
        # Get predictions from both heads
        discipline_logits = self.discipline_classifier(pooled_output)
        subfield_logits = self.subfield_classifier(pooled_output)
        
        return discipline_logits, subfield_logits


class BERTThresholdOptimizer:
    """
    Threshold optimizer for trained BERT classifier
    """
    
    def __init__(self, model_path: str, device: str = None, random_state: int = 42):
        """
        Initialize the threshold optimizer
        
        Args:
            model_path: Path to saved model directory
            device: Device to use ('cuda', 'cpu', or None for auto-detect)
            random_state: Random seed for reproducibility
        """
        self.model_path = model_path
        self.random_state = random_state
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        
        # Model components (loaded from saved model)
        self.model = None
        self.tokenizer = None
        self.discipline_encoder = None
        self.subfield_encoder = None
        
        # Optimization results
        self.optimal_thresholds = None
        self.threshold_results = {}
        
        # Load the trained model
        self.load_model()
    
    def load_model(self):
        """Load the trained model and encoders"""
        logger.info(f"Loading trained model from {self.model_path}")
        
        # Load config
        config_path = os.path.join(self.model_path, 'config.json')
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Load encoders (fix for PyTorch 2.6+ security)
        encoder_path = os.path.join(self.model_path, 'label_encoders.pkl')
        try:
            # Try with safe loading first
            from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
            with torch.serialization.safe_globals([LabelEncoder, MultiLabelBinarizer]):
                encoders = torch.load(encoder_path, map_location='cpu')
        except:
            # Fallback to weights_only=False for older saved models
            encoders = torch.load(encoder_path, map_location='cpu', weights_only=False)
        self.discipline_encoder = encoders['discipline_encoder']
        self.subfield_encoder = encoders['subfield_encoder']
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
        
        # Initialize model
        self.model = BERTMultiTaskClassifier(
            config['model_name'],
            config['num_disciplines'],
            config['num_subfields']
        ).to(self.device)
        
        # Load weights
        model_path = os.path.join(self.model_path, 'pytorch_model.bin')
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        
        logger.info("Model loaded successfully")
    
    def load_data(self, json_file_path: str) -> pd.DataFrame:
        """Load and process data (same as bert_classifier.py)"""
        logger.info(f"Loading data from {json_file_path}")
        
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        papers = []
        
        for subfield_code, subfield_data in data.items():
            for paper in subfield_data['papers']:
                # Combine title and abstract for better context
                full_text = f"{paper.get('title', '')}. {paper.get('summary', '')}"
                
                paper_info = {
                    'id': paper.get('id', ''),
                    'text': full_text,
                    'discipline': paper.get('discipline', ''),
                    'discipline_readable': paper.get('discipline_readable', ''),
                    'subfield_snake_case': paper.get('subfield_snake_case', ''),
                    'subfield_readable': paper.get('subfield_readable', ''),
                    'all_subfields': paper.get('subfields_snake_case', [])
                }
                papers.append(paper_info)
        
        df = pd.DataFrame(papers)
        
        # Remove papers without text
        df = df[df['text'].notna() & (df['text'] != '')]
        
        logger.info(f"Loaded {len(df)} papers with abstracts")
        
        return df
    
    def prepare_data(self, df: pd.DataFrame, val_size: float = 0.1, test_size: float = 0.2):
        """Prepare data for inference (same splitting as bert_classifier.py)"""
        
        discipline_labels = self.discipline_encoder.transform(df['discipline_readable'])
        subfield_labels = self.subfield_encoder.transform(df['all_subfields'])
        
        logger.info(f"Found {len(self.discipline_encoder.classes_)} unique disciplines")
        logger.info(f"Found {len(self.subfield_encoder.classes_)} unique subfields")
        
        # Split data (same as BERT classifier)
        texts = df['text'].tolist()
        
        # First split: train+val vs test
        X_temp, X_test, y_disc_temp, y_disc_test, y_sub_temp, y_sub_test = train_test_split(
            texts, discipline_labels, subfield_labels,
            test_size=test_size, random_state=self.random_state, stratify=discipline_labels
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_disc_train, y_disc_val, y_sub_train, y_sub_val = train_test_split(
            X_temp, y_disc_temp, y_sub_temp,
            test_size=val_size_adjusted, random_state=self.random_state, stratify=y_disc_temp
        )
        
        logger.info(f"Train size: {len(X_train)}")
        logger.info(f"Validation size: {len(X_val)}")
        logger.info(f"Test size: {len(X_test)}")
        
        return {
            'train': {'texts': X_train, 'discipline_labels': y_disc_train, 'subfield_labels': y_sub_train},
            'val': {'texts': X_val, 'discipline_labels': y_disc_val, 'subfield_labels': y_sub_val},
            'test': {'texts': X_test, 'discipline_labels': y_disc_test, 'subfield_labels': y_sub_test}
        }
    
    def get_predictions(self, texts: List[str], discipline_labels: np.ndarray, subfield_labels: np.ndarray):
        """Get probability predictions from the trained model"""
        logger.info(f"Getting predictions for {len(texts)} samples...")
        
        # Create dataset
        dataset = ArXivDataset(texts, discipline_labels, subfield_labels, self.tokenizer)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=False)
        
        self.model.eval()
        
        all_discipline_probs = []
        all_subfield_probs = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Getting predictions"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                discipline_logits, subfield_logits = self.model(input_ids, attention_mask)
                
                # Convert to probabilities
                discipline_probs = torch.softmax(discipline_logits, dim=1)
                subfield_probs = torch.sigmoid(subfield_logits)
                
                all_discipline_probs.extend(discipline_probs.cpu().numpy())
                all_subfield_probs.extend(subfield_probs.cpu().numpy())
        
        return np.array(all_discipline_probs), np.array(all_subfield_probs)
    
    def optimize_thresholds(self, val_data: Dict, threshold_range: List[float] = None):
        """Optimize thresholds for subfield classification on validation set"""
        if threshold_range is None:
            # Fine-grained optimization with 0.01 increments
            threshold_range = [i/100.0 for i in range(1, 100)]  # 0.01, 0.02, ..., 0.99
        
        logger.info("Optimizing thresholds on validation set...")
        
        # Get predictions on validation set
        val_discipline_probs, val_subfield_probs = self.get_predictions(
            val_data['texts'], 
            val_data['discipline_labels'], 
            val_data['subfield_labels']
        )
        
        y_val_subfield = val_data['subfield_labels']
        num_subfields = len(self.subfield_encoder.classes_)
        
        # Find optimal threshold for each subfield
        optimal_thresholds = []
        threshold_details = []
        
        for class_idx in range(num_subfields):
            class_name = self.subfield_encoder.classes_[class_idx]
            logger.info(f"Optimizing threshold for {class_name} ({class_idx+1}/{num_subfields})")
            
            best_f1 = 0
            best_threshold = 0.5
            class_results = []
            
            for threshold in threshold_range:
                # Apply threshold
                y_pred = (val_subfield_probs[:, class_idx] >= threshold).astype(int)
                y_true = y_val_subfield[:, class_idx]
                
                # Calculate metrics
                f1 = f1_score(y_true, y_pred, zero_division=0)
                precision = precision_score(y_true, y_pred, zero_division=0)
                recall = recall_score(y_true, y_pred, zero_division=0)
                
                class_results.append({
                    'threshold': threshold,
                    'f1': f1,
                    'precision': precision,
                    'recall': recall
                })
                
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = threshold
            
            optimal_thresholds.append(best_threshold)
            threshold_details.append({
                'class_name': class_name,
                'optimal_threshold': best_threshold,
                'best_f1': best_f1,
                'all_results': class_results
            })
            
            logger.info(f"  Best threshold: {best_threshold:.2f}, F1: {best_f1:.3f}")
        
        self.optimal_thresholds = np.array(optimal_thresholds)
        self.threshold_results = threshold_details
        
        logger.info("Threshold optimization completed!")
        
        # Print summary
        logger.info("\nOptimal Thresholds Summary:")
        for i, details in enumerate(threshold_details):
            logger.info(f"  {details['class_name']}: {details['optimal_threshold']:.2f} (F1: {details['best_f1']:.3f})")
    
    def evaluate_with_thresholds(self, test_data: Dict, use_optimal: bool = True):
        """Evaluate model on test set with original (0.5) and optimal thresholds"""
        logger.info("Evaluating on test set...")
        
        # Get predictions on test set
        test_discipline_probs, test_subfield_probs = self.get_predictions(
            test_data['texts'], 
            test_data['discipline_labels'], 
            test_data['subfield_labels']
        )
        
        y_test_discipline = test_data['discipline_labels']
        y_test_subfield = test_data['subfield_labels']
        
        # Discipline predictions (unchanged - still use argmax)
        discipline_preds = np.argmax(test_discipline_probs, axis=1)
        discipline_acc = accuracy_score(y_test_discipline, discipline_preds)
        
        # Subfield predictions with different thresholds
        results = {}
        
        # Original threshold (0.5 for all classes)
        subfield_preds_original = (test_subfield_probs >= 0.5).astype(int)
        f1_original = f1_score(y_test_subfield, subfield_preds_original, average='micro', zero_division=0)
        precision_original = precision_score(y_test_subfield, subfield_preds_original, average='micro', zero_division=0)
        recall_original = recall_score(y_test_subfield, subfield_preds_original, average='micro', zero_division=0)
        
        # Top-k accuracy (unchanged)
        top3_original = self.calculate_top_k_accuracy(y_test_subfield, test_subfield_probs, 3)
        top5_original = self.calculate_top_k_accuracy(y_test_subfield, test_subfield_probs, 5)
        
        results['original'] = {
            'discipline_accuracy': discipline_acc,
            'subfield_f1_micro': f1_original,
            'subfield_precision_micro': precision_original,
            'subfield_recall_micro': recall_original,
            'subfield_top3_accuracy': top3_original,
            'subfield_top5_accuracy': top5_original,
            'thresholds': [0.5] * len(self.subfield_encoder.classes_)
        }
        
        if use_optimal and self.optimal_thresholds is not None:
            # Optimal thresholds
            subfield_preds_optimal = np.zeros_like(test_subfield_probs)
            for i, threshold in enumerate(self.optimal_thresholds):
                subfield_preds_optimal[:, i] = (test_subfield_probs[:, i] >= threshold).astype(int)
            
            f1_optimal = f1_score(y_test_subfield, subfield_preds_optimal, average='micro', zero_division=0)
            precision_optimal = precision_score(y_test_subfield, subfield_preds_optimal, average='micro', zero_division=0)
            recall_optimal = recall_score(y_test_subfield, subfield_preds_optimal, average='micro', zero_division=0)
            
            # Top-k accuracy (unchanged - doesn't depend on thresholds)
            top3_optimal = top3_original  # Same as original
            top5_optimal = top5_original  # Same as original
            
            results['optimized'] = {
                'discipline_accuracy': discipline_acc,
                'subfield_f1_micro': f1_optimal,
                'subfield_precision_micro': precision_optimal,
                'subfield_recall_micro': recall_optimal,
                'subfield_top3_accuracy': top3_optimal,
                'subfield_top5_accuracy': top5_optimal,
                'thresholds': self.optimal_thresholds.tolist()
            }
        
        return results
    
    def calculate_top_k_accuracy(self, y_true: np.ndarray, y_pred_proba: np.ndarray, k: int) -> float:
        """Calculate top-k accuracy for multi-label classification"""
        hits = []
        for i in range(len(y_true)):
            true_labels = set(np.where(y_true[i] == 1)[0])
            
            # Get top-k predictions
            top_k_indices = np.argsort(y_pred_proba[i])[-k:]
            
            # Check if any true label is in top-k predictions
            hit = len(true_labels.intersection(set(top_k_indices))) > 0
            hits.append(1 if hit else 0)
        
        return np.mean(hits)
    
    def generate_subfield_classification_report(self, test_data: Dict):
        """Generate detailed subfield classification report with optimized thresholds"""
        if self.optimal_thresholds is None:
            logger.warning("No optimal thresholds found. Run optimize_thresholds first.")
            return
        
        logger.info("Generating detailed subfield classification report...")
        
        # Get predictions on test set
        test_discipline_probs, test_subfield_probs = self.get_predictions(
            test_data['texts'], 
            test_data['discipline_labels'], 
            test_data['subfield_labels']
        )
        
        y_test_subfield = test_data['subfield_labels']
        
        # Apply optimal thresholds
        subfield_preds_optimal = np.zeros_like(test_subfield_probs)
        for i, threshold in enumerate(self.optimal_thresholds):
            subfield_preds_optimal[:, i] = (test_subfield_probs[:, i] >= threshold).astype(int)
        
        # Generate classification report
        print("\n" + "=" * 100)
        print("DETAILED SUBFIELD CLASSIFICATION REPORT (with Optimized Thresholds)")
        print("=" * 100)
        
        from sklearn.metrics import classification_report
        report = classification_report(
            y_test_subfield, 
            subfield_preds_optimal,
            target_names=self.subfield_encoder.classes_,
            zero_division=0,
            output_dict=True
        )
        
        # Print per-class metrics with thresholds
        print(f"{'Subfield':<35} {'Threshold':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
        print("-" * 95)
        
        for i, class_name in enumerate(self.subfield_encoder.classes_):
            if class_name in report:
                metrics = report[class_name]
                threshold = self.optimal_thresholds[i]
                print(f"{class_name:<35} {threshold:<10.2f} {metrics['precision']:<10.3f} {metrics['recall']:<10.3f} {metrics['f1-score']:<10.3f} {int(metrics['support']):<10}")
        
        # Print summary metrics
        print("-" * 95)
        print(f"{'MICRO AVG':<35} {'-':<10} {report['micro avg']['precision']:<10.3f} {report['micro avg']['recall']:<10.3f} {report['micro avg']['f1-score']:<10.3f} {int(report['micro avg']['support']):<10}")
        print(f"{'MACRO AVG':<35} {'-':<10} {report['macro avg']['precision']:<10.3f} {report['macro avg']['recall']:<10.3f} {report['macro avg']['f1-score']:<10.3f} {int(report['macro avg']['support']):<10}")
        print(f"{'WEIGHTED AVG':<35} {'-':<10} {report['weighted avg']['precision']:<10.3f} {report['weighted avg']['recall']:<10.3f} {report['weighted avg']['f1-score']:<10.3f} {int(report['weighted avg']['support']):<10}")
        
        print("=" * 100)
        
        # Summary of threshold distribution
        threshold_stats = {
            'min': np.min(self.optimal_thresholds),
            'max': np.max(self.optimal_thresholds),
            'mean': np.mean(self.optimal_thresholds),
            'median': np.median(self.optimal_thresholds),
            'std': np.std(self.optimal_thresholds)
        }
        
        print(f"\nOptimal Threshold Statistics:")
        print(f"  Min: {threshold_stats['min']:.2f}")
        print(f"  Max: {threshold_stats['max']:.2f}")
        print(f"  Mean: {threshold_stats['mean']:.2f}")
        print(f"  Median: {threshold_stats['median']:.2f}")
        print(f"  Std Dev: {threshold_stats['std']:.2f}")
        
        # Count thresholds in different ranges
        low_thresh = np.sum(self.optimal_thresholds < 0.3)
        mid_thresh = np.sum((self.optimal_thresholds >= 0.3) & (self.optimal_thresholds < 0.7))
        high_thresh = np.sum(self.optimal_thresholds >= 0.7)
        
        print(f"\nThreshold Distribution:")
        print(f"  Low (< 0.30): {low_thresh} classes ({low_thresh/len(self.optimal_thresholds)*100:.1f}%)")
        print(f"  Mid (0.30-0.69): {mid_thresh} classes ({mid_thresh/len(self.optimal_thresholds)*100:.1f}%)")
        print(f"  High (≥ 0.70): {high_thresh} classes ({high_thresh/len(self.optimal_thresholds)*100:.1f}%)")
        
        return report
    
    def print_results(self, results: Dict):
        """Print comparison results"""
        print("\n" + "=" * 80)
        print("THRESHOLD OPTIMIZATION RESULTS")
        print("=" * 80)
        
        if 'original' in results and 'optimized' in results:
            # Comparison table
            print(f"{'Metric':<30} {'Original (0.5)':<15} {'Optimized':<15} {'Improvement':<15}")
            print("-" * 75)
            
            orig = results['original']
            opt = results['optimized']
            
            # Discipline accuracy (unchanged)
            print(f"{'Discipline Accuracy':<30} {orig['discipline_accuracy']:<15.4f} {opt['discipline_accuracy']:<15.4f} {'(unchanged)':<15}")
            
            # Subfield metrics
            f1_imp = opt['subfield_f1_micro'] - orig['subfield_f1_micro']
            prec_imp = opt['subfield_precision_micro'] - orig['subfield_precision_micro']
            rec_imp = opt['subfield_recall_micro'] - orig['subfield_recall_micro']
            
            print(f"{'Subfield F1 (micro)':<30} {orig['subfield_f1_micro']:<15.4f} {opt['subfield_f1_micro']:<15.4f} {f1_imp:+.4f}")
            print(f"{'Subfield Precision (micro)':<30} {orig['subfield_precision_micro']:<15.4f} {opt['subfield_precision_micro']:<15.4f} {prec_imp:+.4f}")
            print(f"{'Subfield Recall (micro)':<30} {orig['subfield_recall_micro']:<15.4f} {opt['subfield_recall_micro']:<15.4f} {rec_imp:+.4f}")
            print(f"{'Subfield Top-3 Acc':<30} {orig['subfield_top3_accuracy']:<15.4f} {opt['subfield_top3_accuracy']:<15.4f} {'(unchanged)':<15}")
            print(f"{'Subfield Top-5 Acc':<30} {orig['subfield_top5_accuracy']:<15.4f} {opt['subfield_top5_accuracy']:<15.4f} {'(unchanged)':<15}")
            
        else:
            # Single result
            result = results['original'] if 'original' in results else results['optimized']
            print(f"{'Metric':<30} {'Score':<15}")
            print("-" * 45)
            print(f"{'Discipline Accuracy':<30} {result['discipline_accuracy']:<15.4f}")
            print(f"{'Subfield F1 (micro)':<30} {result['subfield_f1_micro']:<15.4f}")
            print(f"{'Subfield Precision (micro)':<30} {result['subfield_precision_micro']:<15.4f}")
            print(f"{'Subfield Recall (micro)':<30} {result['subfield_recall_micro']:<15.4f}")
            print(f"{'Subfield Top-3 Acc':<30} {result['subfield_top3_accuracy']:<15.4f}")
            print(f"{'Subfield Top-5 Acc':<30} {result['subfield_top5_accuracy']:<15.4f}")
        
        print("=" * 80)
    
    def save_thresholds(self, output_file: str = None):
        """Save optimal thresholds to file"""
        if self.optimal_thresholds is None:
            logger.warning("No optimal thresholds to save. Run optimize_thresholds first.")
            return
        
        if output_file is None:
            output_file = "optimal_thresholds.json"
        
        threshold_data = {
            'optimal_thresholds': self.optimal_thresholds.tolist(),
            'subfield_classes': self.subfield_encoder.classes_.tolist(),
            'threshold_details': self.threshold_results
        }
        
        with open(output_file, 'w') as f:
            json.dump(threshold_data, f, indent=2)
        
        logger.info(f"Optimal thresholds saved to {output_file}")
    
    def run_optimization(self, json_file_path: str):
        """Complete threshold optimization pipeline"""
        logger.info("Starting threshold optimization pipeline...")
        
        # Load and prepare data
        df = self.load_data(json_file_path)
        data_splits = self.prepare_data(df)
        
        # Optimize thresholds on validation set
        self.optimize_thresholds(data_splits['val'])
        
        # Evaluate on test set
        results = self.evaluate_with_thresholds(data_splits['test'])
        
        # Print results
        self.print_results(results)
        
        # Generate detailed classification report
        self.generate_subfield_classification_report(data_splits['test'])
        
        # Save thresholds
        self.save_thresholds()
        
        logger.info("Threshold optimization completed!")
        
        return results


def main():
    """Main function with command-line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Threshold Optimization for Trained BERT Classifier")
    parser.add_argument("json_file", help="Path to arXiv JSON file")
    parser.add_argument("--model-path", default="bert_model_subfield", 
                       help="Path to trained model directory")
    parser.add_argument("--device", choices=['cuda', 'cpu'], help="Device to use")
    parser.add_argument("--output", help="Output file for optimal thresholds")
    
    args = parser.parse_args()
    
    # Initialize optimizer
    optimizer = BERTThresholdOptimizer(
        model_path=args.model_path,
        device=args.device
    )
    
    # Run optimization
    results = optimizer.run_optimization(args.json_file)
    
    if args.output:
        optimizer.save_thresholds(args.output)


if __name__ == "__main__":
    main() 