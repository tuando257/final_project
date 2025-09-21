#!/usr/bin/env python3

"""
BERT-based Classifier for ArXiv CS Papers
Uses fine-tuned SciBERT (or similar) to predict Discipline and Subfield from abstracts
"""

import json
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import logging
from pathlib import Path
from datetime import datetime
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Transformers and ML libraries
from transformers import (
    AutoTokenizer, 
    AutoModel,
    AutoConfig,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ArXivDataset(Dataset):
    """Custom dataset for ArXiv abstracts"""
    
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
    """BERT model with two classification heads for discipline and subfield"""
    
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


class ArXivBERTClassifier:
    """
    BERT-based classifier for predicting CS disciplines and subfields from abstracts
    """
    
    def __init__(self, model_name: str = "allenai/scibert_scivocab_uncased", 
                 device: str = None, random_state: int = 42):
        """
        Initialize the BERT classifier
        
        Args:
            model_name: Hugging Face model name (default: SciBERT)
            device: Device to use ('cuda', 'cpu', or None for auto-detect)
            random_state: Random seed for reproducibility
        """
        self.model_name = model_name
        self.random_state = random_state
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Model components (initialized during training)
        self.model = None
        self.discipline_encoder = None
        self.subfield_encoder = None
        self.subfield_pos_weight = None
        
        # Training history
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'val_discipline_acc': [],
            'val_subfield_f1': [],
            'val_subfield_top3_acc': [],
            'val_subfield_top5_acc': []
        }
        
        # Best model state
        self.best_model_state = None
        self.best_val_loss = float('inf')
        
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
        
        # Print data distribution
        logger.info("\nDiscipline distribution:")
        print(df['discipline_readable'].value_counts())
        logger.info("\nSubfield distribution:")
        print(df['subfield_readable'].value_counts().head(20))
        
        return df
    
    def prepare_data(self, df: pd.DataFrame, val_size: float = 0.1, test_size: float = 0.2):
        """
        Prepare data for training
        
        Args:
            df: DataFrame with paper data
            val_size: Validation set size
            test_size: Test set size
            
        Returns:
            Train, validation, and test DataLoaders
        """
        # Encode labels
        self.discipline_encoder = LabelEncoder()
        self.subfield_encoder = MultiLabelBinarizer()
        
        discipline_labels = self.discipline_encoder.fit_transform(df['discipline_readable'])
        subfield_labels = self.subfield_encoder.fit_transform(df['all_subfields'])
        
        logger.info(f"Found {len(self.discipline_encoder.classes_)} unique disciplines")
        logger.info(f"Found {len(self.subfield_encoder.classes_)} unique subfields (for multi-label classification)")
        
        # Split data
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
        
        # Calculate pos_weight for subfield loss to handle imbalance
        num_positives = y_sub_train.sum(axis=0)
        num_negatives = len(y_sub_train) - num_positives
        pos_weight = np.where(num_positives > 0, num_negatives / num_positives, 1)
        self.subfield_pos_weight = torch.tensor(pos_weight, dtype=torch.float)
        logger.info("Calculated positive weights for subfield loss to handle imbalance.")
        
        logger.info(f"Train size: {len(X_train)}")
        logger.info(f"Validation size: {len(X_val)}")
        logger.info(f"Test size: {len(X_test)}")
        
        # Create datasets
        train_dataset = ArXivDataset(X_train, y_disc_train, y_sub_train, self.tokenizer)
        val_dataset = ArXivDataset(X_val, y_disc_val, y_sub_val, self.tokenizer)
        test_dataset = ArXivDataset(X_test, y_disc_test, y_sub_test, self.tokenizer)
        
        # Create DataLoaders
        batch_size = 16 if self.device.type == 'cuda' else 8
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader, test_loader
    
    def train(self, json_file_path: str, epochs: int = 5, learning_rate: float = 2e-5,
              warmup_steps: int = 500, early_stopping_patience: int = 3, 
              train_discipline: bool = True, train_subfield: bool = True):
        """
        Train the BERT classifier
        
        Args:
            json_file_path: Path to arXiv JSON data
            epochs: Number of training epochs
            learning_rate: Learning rate for optimizer
            warmup_steps: Number of warmup steps for scheduler
            early_stopping_patience: Patience for early stopping
            train_discipline: Whether to train discipline classification
            train_subfield: Whether to train subfield classification
        """
        if not train_discipline and not train_subfield:
            raise ValueError("At least one of train_discipline or train_subfield must be True")
            
        logger.info("Starting BERT training pipeline...")
        logger.info(f"Training discipline: {train_discipline}")
        logger.info(f"Training subfield: {train_subfield}")
        
        # Load and prepare data
        df = self.load_data(json_file_path)
        train_loader, val_loader, test_loader = self.prepare_data(df)
        
        # Initialize model
        num_disciplines = len(self.discipline_encoder.classes_)
        num_subfields = len(self.subfield_encoder.classes_)
        
        self.model = BERTMultiTaskClassifier(
            self.model_name, num_disciplines, num_subfields
        ).to(self.device)
        
        # Loss functions
        discipline_criterion = nn.CrossEntropyLoss() if train_discipline else None
        subfield_criterion = None
        if train_subfield:
            # Move pos_weight to device and initialize criterion
            if self.subfield_pos_weight is not None:
                self.subfield_pos_weight = self.subfield_pos_weight.to(self.device)
            subfield_criterion = nn.BCEWithLogitsLoss(pos_weight=self.subfield_pos_weight)
        
        # Optimizer and scheduler
        optimizer = AdamW(self.model.parameters(), lr=learning_rate, eps=1e-8)
        
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Training loop
        patience_counter = 0
        
        for epoch in range(epochs):
            logger.info(f"\nEpoch {epoch + 1}/{epochs}")
            
            # Train
            train_loss = self.train_epoch(
                self.model, train_loader, optimizer, scheduler,
                discipline_criterion, subfield_criterion, train_discipline, train_subfield
            )
            
            # Evaluate
            val_results = self.evaluate(
                self.model, val_loader, discipline_criterion, subfield_criterion, 
                train_discipline, train_subfield
            )
            
            # Log metrics
            logger.info(f"Train Loss: {train_loss:.4f}")
            logger.info(f"Val Loss: {val_results['loss']:.4f}")
            
            if train_discipline:
                logger.info(f"Val Discipline Acc: {val_results['discipline_acc']:.4f}")
            if train_subfield:
                logger.info(f"Val Subfield F1 (micro): {val_results['subfield_f1']:.4f}")
                logger.info(f"Val Subfield Top-3 Acc: {val_results['subfield_top3_acc']:.4f}")
                logger.info(f"Val Subfield Top-5 Acc: {val_results['subfield_top5_acc']:.4f}")
            
            # Store history
            self.training_history['train_loss'].append(train_loss)
            self.training_history['val_loss'].append(val_results['loss'])
            
            if train_discipline:
                self.training_history['val_discipline_acc'].append(val_results['discipline_acc'])
            if train_subfield:
                self.training_history['val_subfield_f1'].append(val_results['subfield_f1'])
                self.training_history['val_subfield_top3_acc'].append(val_results['subfield_top3_acc'])
                self.training_history['val_subfield_top5_acc'].append(val_results['subfield_top5_acc'])
            
            # Early stopping
            if val_results['loss'] < self.best_val_loss:
                self.best_val_loss = val_results['loss']
                self.best_model_state = self.model.state_dict()
                patience_counter = 0
                logger.info("New best model saved!")
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    logger.info(f"Early stopping triggered after {epoch + 1} epochs")
                    break
        
        # Load best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        # Final evaluation on test set
        logger.info("\nEvaluating on test set...")
        test_results = self.evaluate(
            self.model, test_loader, discipline_criterion, subfield_criterion,
            train_discipline, train_subfield
        )
        
        logger.info(f"Test Loss: {test_results['loss']:.4f}")
        if train_discipline:
            logger.info(f"Test Discipline Acc: {test_results['discipline_acc']:.4f}")
        if train_subfield:
            logger.info(f"Test Subfield F1 (micro): {test_results['subfield_f1']:.4f}")
            logger.info(f"Test Subfield Top-3 Acc: {test_results['subfield_top3_acc']:.4f}")
            logger.info(f"Test Subfield Top-5 Acc: {test_results['subfield_top5_acc']:.4f}")
        
        # Generate detailed classification reports
        try:
            self.generate_classification_reports(test_loader, train_discipline, train_subfield)
        except Exception as e:
            logger.warning(f"Could not generate detailed classification reports: {e}")
            logger.info("Generating basic classification reports...")
            self.generate_basic_classification_reports(test_loader, train_discipline, train_subfield)
        
        # Plot training history
        try:
            self.plot_training_history(train_discipline, train_subfield)
        except Exception as e:
            logger.warning(f"Could not plot training history: {e}")
        
        logger.info("Training completed successfully!")
    
    def train_epoch(self, model, train_loader, optimizer, scheduler, discipline_criterion, subfield_criterion, train_discipline, train_subfield):
        """Train for one epoch"""
        model.train()
        total_loss = 0
        
        progress_bar = tqdm(train_loader, desc="Training", leave=False)
        
        for batch in progress_bar:
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            discipline_labels = batch['discipline_label'].to(self.device)
            subfield_labels = batch['subfield_label'].to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            discipline_logits, subfield_logits = model(input_ids, attention_mask)
            
            # Calculate losses
            loss = 0
            if train_discipline and discipline_criterion is not None:
                discipline_loss = discipline_criterion(discipline_logits, discipline_labels)
                loss += discipline_loss
            
            if train_subfield and subfield_criterion is not None:
                subfield_loss = subfield_criterion(subfield_logits, subfield_labels)
                loss += subfield_loss
            
            # If both tasks are being trained, average the losses
            if train_discipline and train_subfield:
                loss = loss / 2
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
        
        return total_loss / len(train_loader)
    
    def evaluate(self, model, val_loader, discipline_criterion, subfield_criterion, train_discipline, train_subfield):
        """Evaluate model on validation set"""
        model.eval()
        total_loss = 0
        
        discipline_preds = []
        discipline_labels = []
        subfield_preds = []
        subfield_labels = []
        
        top3_hits = []
        top5_hits = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Evaluating", leave=False):
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                disc_labels = batch['discipline_label'].to(self.device)
                sub_labels = batch['subfield_label'].to(self.device)
                
                # Forward pass
                discipline_logits, subfield_logits = model(input_ids, attention_mask)
                
                # Calculate losses
                loss = 0
                if train_discipline and discipline_criterion is not None:
                    discipline_loss = discipline_criterion(discipline_logits, disc_labels)
                    loss += discipline_loss
                
                if train_subfield and subfield_criterion is not None:
                    subfield_loss = subfield_criterion(subfield_logits, sub_labels)
                    loss += subfield_loss
                
                # If both tasks are being trained, average the losses
                if train_discipline and train_subfield:
                    loss = loss / 2
                
                total_loss += loss.item()
                
                # Get predictions
                if train_discipline:
                    discipline_preds.extend(torch.argmax(discipline_logits, dim=1).cpu().numpy())
                    discipline_labels.extend(disc_labels.cpu().numpy())
                
                if train_subfield:
                    # For subfields (multi-label)
                    subfield_probs = torch.sigmoid(subfield_logits)
                    sub_preds_binary = (subfield_probs > 0.5).cpu().numpy()
                    subfield_preds.extend(sub_preds_binary)
                    subfield_labels.extend(sub_labels.cpu().numpy())
                    
                    # Top-k accuracy calculation
                    for k in [3, 5]:
                        topk_preds = torch.topk(subfield_probs, k=k, dim=1).indices
                        
                        # Gather true labels at top-k predicted indices
                        # A 'hit' is when at least one true label is in the top-k predictions
                        true_labels_in_topk = torch.gather(sub_labels, 1, topk_preds).sum(dim=1)
                        hits = (true_labels_in_topk > 0).cpu().numpy()
                        
                        if k == 3:
                            top3_hits.extend(hits)
                        elif k == 5:
                            top5_hits.extend(hits)

        # Calculate metrics
        results = {'loss': total_loss / len(val_loader)}
        
        if train_discipline:
            results['discipline_acc'] = accuracy_score(discipline_labels, discipline_preds)
        else:
            results['discipline_acc'] = 0.0
            
        if train_subfield:
            results['subfield_f1'] = f1_score(subfield_labels, subfield_preds, average='micro', zero_division=0)
            results['subfield_top3_acc'] = np.mean(top3_hits) if top3_hits else 0.0
            results['subfield_top5_acc'] = np.mean(top5_hits) if top5_hits else 0.0
        else:
            results['subfield_f1'] = 0.0
            results['subfield_top3_acc'] = 0.0
            results['subfield_top5_acc'] = 0.0
        
        return results
    
    def generate_classification_reports(self, test_loader, train_discipline=True, train_subfield=True):
        """Generate detailed classification reports for test set"""
        self.model.eval()
        
        discipline_preds = []
        discipline_labels = []
        subfield_preds = []
        subfield_labels = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Generating reports"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                disc_labels = batch['discipline_label']
                sub_labels = batch['subfield_label']
                
                discipline_logits, subfield_logits = self.model(input_ids, attention_mask)
                
                if train_discipline:
                    discipline_preds.extend(torch.argmax(discipline_logits, dim=1).cpu().numpy())
                    discipline_labels.extend(disc_labels.numpy())
                
                if train_subfield:
                    sub_preds_binary = (torch.sigmoid(subfield_logits) > 0.5).cpu().numpy()
                    subfield_preds.extend(sub_preds_binary)
                    subfield_labels.extend(sub_labels.numpy())
        
        # Generate reports
        if train_discipline:
            print("\nDiscipline Classification Report:")
            print(classification_report(
                discipline_labels, discipline_preds,
                target_names=self.discipline_encoder.classes_
            ))
        
        if train_subfield:
            print("\nSubfield Classification Report (Multi-label):")
            print(classification_report(
                subfield_labels, subfield_preds,
                target_names=self.subfield_encoder.classes_,
                zero_division=0
            ))
    
    def generate_basic_classification_reports(self, test_loader, train_discipline=True, train_subfield=True):
        """Generate basic classification reports without filtering"""
        self.model.eval()
        
        discipline_preds = []
        discipline_labels = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Generating basic reports"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                disc_labels = batch['discipline_label']
                
                discipline_logits, subfield_logits = self.model(input_ids, attention_mask)
                
                if train_discipline:
                    discipline_preds.extend(torch.argmax(discipline_logits, dim=1).cpu().numpy())
                    discipline_labels.extend(disc_labels.numpy())
        
        # Generate basic reports
        print("\nBasic Classification Results:")
        print("=" * 50)
        
        if train_discipline:
            # Discipline accuracy
            discipline_acc = accuracy_score(discipline_labels, discipline_preds)
            print(f"Discipline Accuracy: {discipline_acc:.4f}")
            
            # Basic discipline report (should work)
            try:
                print("\nDiscipline Classification Report:")
                print(classification_report(discipline_labels, discipline_preds))
            except Exception as e:
                print(f"Could not generate discipline report: {e}")
        
        if train_subfield:
            print(f"\nSubfield Classification Summary:")
            print(f"Number of unique subfields: {len(self.subfield_encoder.classes_)}")
    
    def plot_training_history(self, train_discipline=True, train_subfield=True):
        """Plot training history"""
        if not self.training_history['train_loss']:
            return
        
        # Determine number of subplots needed
        num_plots = 1 + train_discipline + train_subfield  # loss + discipline + subfield
        if num_plots == 2:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            axes = [ax1, ax2]
        elif num_plots == 3:
            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
            axes = [ax1, ax2, ax3]
        else:  # num_plots == 1 (just loss)
            fig, ax1 = plt.subplots(1, 1, figsize=(6, 5))
            axes = [ax1]
        
        epochs = range(1, len(self.training_history['train_loss']) + 1)
        
        # Loss plot
        axes[0].plot(epochs, self.training_history['train_loss'], 'b-', label='Train Loss')
        axes[0].plot(epochs, self.training_history['val_loss'], 'r-', label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        ax_idx = 1
        
        if train_discipline and 'val_discipline_acc' in self.training_history and self.training_history['val_discipline_acc']:
            # Discipline accuracy
            axes[ax_idx].plot(epochs, self.training_history['val_discipline_acc'], 'g-', label='Val Discipline Acc')
            axes[ax_idx].set_xlabel('Epoch')
            axes[ax_idx].set_ylabel('Accuracy')
            axes[ax_idx].set_title('Discipline Classification Accuracy')
            axes[ax_idx].legend()
            axes[ax_idx].grid(True)
            ax_idx += 1
        
        if train_subfield and 'val_subfield_f1' in self.training_history and self.training_history['val_subfield_f1']:
            # Subfield metrics
            axes[ax_idx].plot(epochs, self.training_history['val_subfield_f1'], 'm-', label='Val Subfield F1')
            if 'val_subfield_top3_acc' in self.training_history and self.training_history['val_subfield_top3_acc']:
                axes[ax_idx].plot(epochs, self.training_history['val_subfield_top3_acc'], 'c-', label='Val Top-3 Acc')
            if 'val_subfield_top5_acc' in self.training_history and self.training_history['val_subfield_top5_acc']:
                axes[ax_idx].plot(epochs, self.training_history['val_subfield_top5_acc'], 'y-', label='Val Top-5 Acc')
            axes[ax_idx].set_xlabel('Epoch')
            axes[ax_idx].set_ylabel('Score')
            axes[ax_idx].set_title('Subfield Classification Metrics')
            axes[ax_idx].legend()
            axes[ax_idx].grid(True)
        
        plt.tight_layout()
        plt.savefig('bert_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info("Training history plot saved as 'bert_training_history.png'")
    
    def save_model(self, save_dir: str = None):
        """Save the trained model"""
        if save_dir is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            save_dir = f"bert_classifier_{timestamp}"
        
        os.makedirs(save_dir, exist_ok=True)
        
        # Save model
        model_path = os.path.join(save_dir, 'pytorch_model.bin')
        torch.save(self.model.state_dict(), model_path)
        
        # Save encoders
        encoders = {
            'discipline_encoder': self.discipline_encoder,
            'subfield_encoder': self.subfield_encoder
        }
        encoder_path = os.path.join(save_dir, 'label_encoders.pkl')
        torch.save(encoders, encoder_path)
        
        # Save config
        config = {
            'model_name': self.model_name,
            'num_disciplines': len(self.discipline_encoder.classes_),
            'num_subfields': len(self.subfield_encoder.classes_),
            'training_history': self.training_history
        }
        config_path = os.path.join(save_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Model saved to {save_dir}")
        return save_dir
    
    def load_model(self, save_dir: str):
        """Load a trained model"""
        # Load config
        config_path = os.path.join(save_dir, 'config.json')
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Load encoders
        encoder_path = os.path.join(save_dir, 'label_encoders.pkl')
        encoders = torch.load(encoder_path)
        self.discipline_encoder = encoders['discipline_encoder']
        self.subfield_encoder = encoders['subfield_encoder']
        
        # Initialize model
        self.model = BERTMultiTaskClassifier(
            config['model_name'],
            config['num_disciplines'],
            config['num_subfields']
        ).to(self.device)
        
        # Load weights
        model_path = os.path.join(save_dir, 'pytorch_model.bin')
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        
        self.training_history = config.get('training_history', {})
        
        logger.info(f"Model loaded from {save_dir}")


def main():
    """Main function to demonstrate the BERT classifier"""
    import argparse
    
    parser = argparse.ArgumentParser(description="BERT Classifier for ArXiv CS Papers")
    parser.add_argument("json_file", help="Path to arXiv JSON file")
    parser.add_argument("--model-name", default="allenai/scibert_scivocab_uncased",
                       help="Hugging Face model name (default: SciBERT)")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--save-model", help="Directory to save model")
    parser.add_argument("--load-model", help="Directory to load model from")
    parser.add_argument("--predict", help="Text to predict (title + abstract)")
    parser.add_argument("--device", choices=['cuda', 'cpu'], help="Device to use")
    parser.add_argument("--train-discipline-only", action="store_true", 
                       help="Train only discipline classification")
    parser.add_argument("--train-subfield-only", action="store_true",
                       help="Train only subfield classification")
    
    args = parser.parse_args()
    
    # Determine which tasks to train
    if args.train_discipline_only and args.train_subfield_only:
        raise ValueError("Cannot specify both --train-discipline-only and --train-subfield-only")
    
    train_discipline = not args.train_subfield_only
    train_subfield = not args.train_discipline_only
    
    # Initialize classifier
    classifier = ArXivBERTClassifier(
        model_name=args.model_name,
        device=args.device
    )
    
    if args.load_model:
        # Load existing model
        classifier.load_model(args.load_model)
        logger.info("Model loaded successfully")
    else:
        # Train new model
        classifier.train(
            args.json_file,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            train_discipline=train_discipline,
            train_subfield=train_subfield
        )
        
        # Save model if requested
        if args.save_model:
            classifier.save_model(args.save_model)
    
    # Test prediction if requested
    if args.predict:
        result = classifier.predict(args.predict)
        print(f"\nPrediction Results:")
        
        if train_discipline:
            print(f"Discipline: {result['discipline']['prediction']} (confidence: {result['discipline']['confidence']:.3f})")
            print(f"\nTop 3 Discipline Probabilities:")
            for name, prob in result['discipline']['top_3_probabilities']:
                print(f"  {name}: {prob:.3f}")
        
        if train_subfield:
            print("\nPredicted Subfields:")
            if result['subfield']['predictions']:
                for pred in result['subfield']['predictions']:
                    print(f"  - {pred['name']} (confidence: {pred['confidence']:.3f})")
            else:
                print("  No subfields predicted.")
            
            print(f"\nTop 3 Subfield Probabilities:")
            for name, prob in result['subfield']['top_3_probabilities']:
                print(f"  {name}: {prob:.3f}")


if __name__ == "__main__":
    main() 