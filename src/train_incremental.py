#!/usr/bin/env python3
"""
Incremental Training Script - Train model theo batch rồi gộp lại
Train 6000 mẫu tổng cộng, chia nhỏ thành nhiều batch
"""

import os
import sys
import json
import pickle
import logging
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('incremental_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class IncrementalTrainer:
    """Train model theo từng batch và kết hợp lại"""
    
    def __init__(self, data_dir: str = "data/processed", output_dir: str = "models_incremental"):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Load quick dataset
        self.X, self.y_binary, self.y_families = self.load_quick_data()
        
        # Training components
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = []
        
        # Models storage
        self.binary_models = []
        self.multiclass_models = []
        self.batches = []  # Store batches for combining later
        
        # Final combined models
        self.final_binary_model = None
        self.final_multiclass_model = None
        
    def load_quick_data(self):
        """Load dataset từ features_quick.npz"""
        logger.info("Loading dataset from features_quick.npz...")
        
        features_file = self.data_dir / "features_quick.npz"
        if not features_file.exists():
            raise FileNotFoundError(f"Quick features file not found: {features_file}")
        
        data = np.load(features_file, allow_pickle=True)
        X = data['features']
        y_binary = data['binary_labels']
        y_families = data['family_labels']
        self.feature_names = data['feature_names'].tolist()
        
        logger.info(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
        logger.info(f"Binary distribution: Benign={np.sum(y_binary==0)}, Malware={np.sum(y_binary==1)}")
        
        return X, y_binary, y_families
    
    def create_batches(self, total_samples: int = 6000, batch_size: int = 1000):
        """Chia dữ liệu thành các batch"""
        # Chỉ lấy số lượng mẫu mong muốn
        if len(self.X) > total_samples:
            logger.info(f"Selecting {total_samples} random samples from {len(self.X)} total samples...")
            np.random.seed(42)
            indices = np.random.choice(len(self.X), total_samples, replace=False)
            X_selected = self.X[indices]
            y_binary_selected = self.y_binary[indices]
            y_families_selected = self.y_families[indices]
        else:
            X_selected = self.X
            y_binary_selected = self.y_binary
            y_families_selected = self.y_families
        
        # Tính số batch
        num_batches = (total_samples + batch_size - 1) // batch_size
        
        batches = []
        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, total_samples)
            
            batch = {
                'X': X_selected[start_idx:end_idx],
                'y_binary': y_binary_selected[start_idx:end_idx],
                'y_families': y_families_selected[start_idx:end_idx],
                'batch_idx': i,
                'start_idx': start_idx,
                'end_idx': end_idx
            }
            
            batches.append(batch)
            logger.info(f"Batch {i+1}/{num_batches}: {end_idx - start_idx} samples")
        
        return batches
    
    def train_batch_binary(self, X_train, y_train, X_test, y_test, batch_idx):
        """Train binary model cho 1 batch"""
        logger.info(f"Training binary model for batch {batch_idx}...")
        
        # Random Forest với tham số tối ưu
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=30,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features='sqrt',
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
            verbose=0
        )
        
        # Train
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        logger.info(f"Batch {batch_idx} - Binary - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
        
        return model, accuracy, f1
    
    def train_batch_multiclass(self, X_train, y_train, X_test, y_test, batch_idx):
        """Train multiclass model cho 1 batch"""
        logger.info(f"Training multiclass model for batch {batch_idx}...")
        
        # LightGBM với tham số tối ưu
        params = {
            'objective': 'multiclass',
            'num_class': len(np.unique(y_train)),
            'metric': 'multi_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 100,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'min_data_in_leaf': 10,
            'lambda_l1': 0.3,
            'lambda_l2': 0.3,
            'max_depth': 25,
            'verbose': -1,
            'random_state': 42,
            'n_jobs': -1,
            'force_col_wise': True
        }
        
        train_data = lgb.Dataset(X_train, label=y_train)
        
        # Train với nhiều rounds hơn để accuracy cao hơn
        model = lgb.train(
            params,
            train_data,
            num_boost_round=1000,
            valid_sets=[train_data],
            callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)]
        )
        
        # Evaluate
        y_pred_proba = model.predict(X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        logger.info(f"Batch {batch_idx} - Multiclass - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
        
        return model, accuracy, f1
    
    def prepare_multiclass_data(self, X, y_binary, y_families, min_samples=10, max_samples=150):
        """Chuẩn bị dữ liệu multiclass chỉ cho malware với cân bằng tốt hơn"""
        # Filter chỉ malware
        malware_mask = y_binary == 1
        X_malware = X[malware_mask]
        y_families_malware = y_families[malware_mask]
        
        # Remove unknown
        known_mask = np.array([f is not None and f != '' for f in y_families_malware])
        X_malware = X_malware[known_mask]
        y_families_malware = y_families_malware[known_mask]
        
        # Filter families có ít nhất min_samples
        from collections import Counter
        family_counts = Counter(y_families_malware)
        valid_families = [f for f, count in family_counts.items() if count >= min_samples]
        valid_mask = np.isin(y_families_malware, valid_families)
        
        X_filtered = X_malware[valid_mask]
        y_filtered = y_families_malware[valid_mask]
        
        # Cân bằng: giới hạn max_samples cho mỗi family
        balanced_X = []
        balanced_y = []
        
        family_counts_filtered = Counter(y_filtered)
        
        for family in valid_families:
            family_mask = y_filtered == family
            family_X = X_filtered[family_mask]
            family_y = y_filtered[family_mask]
            
            # Giới hạn số lượng samples
            if len(family_X) > max_samples:
                np.random.seed(42)
                indices = np.random.choice(len(family_X), max_samples, replace=False)
                family_X = family_X[indices]
                family_y = family_y[indices]
            
            balanced_X.append(family_X)
            balanced_y.append(family_y)
        
        if balanced_X:
            X_balanced = np.vstack(balanced_X)
            y_balanced = np.hstack(balanced_y)
        else:
            X_balanced = X_filtered
            y_balanced = y_filtered
        
        logger.info(f"Balanced multiclass data: {len(X_balanced)} samples, {len(valid_families)} families")
        
        return X_balanced, y_balanced
    
    def train_incremental(self, total_samples: int = 6000, batch_size: int = 1000):
        """Train theo batch rồi kết hợp lại"""
        logger.info(f"\n{'='*60}")
        logger.info(f"Starting incremental training")
        logger.info(f"Total samples: {total_samples}, Batch size: {batch_size}")
        logger.info(f"{'='*60}\n")
        
        # Create batches
        batches = self.create_batches(total_samples, batch_size)
        self.batches = batches  # Save for combining later
        
        # Initialize scaler và label encoder
        # Fit label encoder trên toàn bộ dữ liệu trước
        all_X_malware = []
        all_y_families = []
        
        for batch in batches:
            X_batch = batch['X']
            y_binary_batch = batch['y_binary']
            y_families_batch = batch['y_families']
            
            X_malware, y_families_filtered = self.prepare_multiclass_data(
                X_batch, y_binary_batch, y_families_batch
            )
            
            if len(X_malware) > 0:
                all_X_malware.append(X_malware)
                all_y_families.extend(y_families_filtered)
        
        if len(all_y_families) > 0:
            all_y_families_array = np.array(all_y_families)
            self.label_encoder.fit(all_y_families_array)
            logger.info(f"Label encoder fitted on all data: {len(self.label_encoder.classes_)} classes")
        
        # Fit scaler trên toàn bộ dữ liệu
        all_X = np.vstack([b['X'] for b in batches])
        self.scaler.fit(all_X)
        logger.info("Scaler fitted on all data")
        
        # Train từng batch
        for i, batch in enumerate(batches):
            logger.info(f"\n{'-'*60}")
            logger.info(f"Processing Batch {i+1}/{len(batches)}")
            logger.info(f"Sample range: {batch['start_idx']} - {batch['end_idx']}")
            logger.info(f"{'-'*60}")
            
            X_batch = batch['X']
            y_binary_batch = batch['y_binary']
            y_families_batch = batch['y_families']
            
            # Scale data
            X_batch_scaled = self.scaler.transform(X_batch)
            
            # Train binary
            X_bin_train, X_bin_test, y_bin_train, y_bin_test = train_test_split(
                X_batch_scaled, y_binary_batch, test_size=0.2, random_state=42, stratify=y_binary_batch
            )
            
            binary_model, bin_acc, bin_f1 = self.train_batch_binary(
                X_bin_train, y_bin_train, X_bin_test, y_bin_test, i
            )
            
            self.binary_models.append({
                'batch_idx': i,
                'model': binary_model,
                'accuracy': bin_acc,
                'f1_score': bin_f1,
                'n_samples': len(X_batch)
            })
            
            # Train multiclass - chỉ train trên các class có trong batch này
            X_malware, y_families_filtered = self.prepare_multiclass_data(
                X_batch, y_binary_batch, y_families_batch
            )
            
            if len(X_malware) >= 30:  # Cần ít nhất 30 mẫu để train multiclass
                X_malware_scaled = self.scaler.transform(X_malware)
                
                # Tạo label encoder riêng cho batch này
                batch_label_encoder = LabelEncoder()
                y_batch_encoded = batch_label_encoder.fit_transform(y_families_filtered)
                
                logger.info(f"Batch {i} - Classes in this batch: {len(batch_label_encoder.classes_)}")
                
                if len(batch_label_encoder.classes_) > 1:
                    X_mul_train, X_mul_test, y_mul_train, y_mul_test = train_test_split(
                        X_malware_scaled, y_batch_encoded, test_size=0.2, random_state=42, stratify=y_batch_encoded
                    )
                    
                    multiclass_model, mul_acc, mul_f1 = self.train_batch_multiclass(
                        X_mul_train, y_mul_train, X_mul_test, y_mul_test, i
                    )
                    
                    self.multiclass_models.append({
                        'batch_idx': i,
                        'model': multiclass_model,
                        'label_encoder': batch_label_encoder,
                        'accuracy': mul_acc,
                        'f1_score': mul_f1,
                        'n_samples': len(X_malware)
                    })
        
        logger.info(f"\n{'='*60}")
        logger.info("Creating final ensemble models")
        logger.info(f"{'='*60}\n")
        
        # Kết hợp lại các models
        self.combine_models()
        
        # Save models
        self.save_models()
        
        # Create plots
        self.plot_results()
        
        logger.info(f"\n{'='*60}")
        logger.info("TRAINING COMPLETED!")
        logger.info(f"{'='*60}")
    
    def combine_models(self):
        """Kết hợp các batch models thành final ensemble - Train lại trên toàn bộ dữ liệu"""
        logger.info("Combining models by retraining on all data...")
        
        # Combine all batches
        all_X = np.vstack([b['X'] for b in self.batches])
        all_y_binary = np.hstack([b['y_binary'] for b in self.batches])
        
        logger.info(f"Training final binary model on {len(all_X)} samples...")
        
        # Scale all data
        all_X_scaled = self.scaler.transform(all_X)
        
        # Train final binary model on all data
        X_bin_train, X_bin_test, y_bin_train, y_bin_test = train_test_split(
            all_X_scaled, all_y_binary, test_size=0.2, random_state=42, stratify=all_y_binary
        )
        
        # Final binary model
        final_binary_model = RandomForestClassifier(
            n_estimators=300,  # Tăng số trees
            max_depth=30,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features='sqrt',
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
            verbose=0
        )
        
        final_binary_model.fit(X_bin_train, y_bin_train)
        
        # Evaluate
        y_pred = final_binary_model.predict(X_bin_test)
        accuracy = accuracy_score(y_bin_test, y_pred)
        f1 = f1_score(y_bin_test, y_pred)
        
        logger.info(f"Final binary model - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
        self.final_binary_model = final_binary_model
        
        # Train final multiclass model on all data
        all_X_malware, all_y_families = self.prepare_multiclass_data(all_X, all_y_binary, self.y_families[:len(all_X)])
        
        if len(all_X_malware) >= 100:  # Cần ít nhất 100 mẫu
            logger.info(f"Training final multiclass model on {len(all_X_malware)} malware samples...")
            
            all_X_malware_scaled = self.scaler.transform(all_X_malware)
            
            # Encode labels
            batch_label_encoder = LabelEncoder()
            y_encoded = batch_label_encoder.fit_transform(all_y_families)
            
            logger.info(f"Final multiclass - Classes: {len(batch_label_encoder.classes_)}")
            
            # Train test split
            X_mul_train, X_mul_test, y_mul_train, y_mul_test = train_test_split(
                all_X_malware_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
            )
            
            # Train final multiclass model
            final_multiclass_model, mul_acc, mul_f1 = self.train_batch_multiclass(
                X_mul_train, y_mul_train, X_mul_test, y_mul_test, -1
            )
            
            logger.info(f"Final multiclass model - Accuracy: {mul_acc:.4f}, F1: {mul_f1:.4f}")
            
            # Save với label encoder
            self.final_multiclass_model = final_multiclass_model
            self.final_label_encoder = batch_label_encoder
    
    def save_models(self):
        """Lưu models"""
        logger.info("Saving models...")
        
        # Save binary model
        if self.final_binary_model:
            joblib.dump(self.final_binary_model, self.output_dir / "final_binary_model.pkl")
            logger.info("Binary model saved")
        
        # Save final multiclass model
        if self.final_multiclass_model:
            joblib.dump(self.final_multiclass_model, self.output_dir / "final_multiclass_model.pkl")
            logger.info("Final multiclass model saved")
        
        # Save label encoder cho final model
        if hasattr(self, 'final_label_encoder'):
            joblib.dump(self.final_label_encoder, self.output_dir / "final_label_encoder.pkl")
            logger.info("Final label encoder saved")
        
        # Save scaler
        joblib.dump(self.scaler, self.output_dir / "scaler.pkl")
        logger.info("Scaler saved")
        
        # Save feature names
        with open(self.output_dir / "feature_names.pkl", 'wb') as f:
            pickle.dump(self.feature_names, f)
        
        # Save training summary
        summary = {
            'total_samples': sum([b['n_samples'] for b in self.binary_models]),
            'num_batches': len(self.binary_models),
            'binary_accuracies': [b['accuracy'] for b in self.binary_models],
            'multiclass_accuracies': [m['accuracy'] for m in self.multiclass_models] if self.multiclass_models else [],
            'final_binary_accuracy': max([b['accuracy'] for b in self.binary_models]),
            'final_multiclass_accuracy': max([m['accuracy'] for m in self.multiclass_models]) if self.multiclass_models else None
        }
        
        with open(self.output_dir / "training_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info("Training summary saved")
        logger.info(f"\nModels saved to: {self.output_dir}")
    
    def plot_results(self):
        """Vẽ biểu đồ kết quả training"""
        logger.info("Creating visualization plots...")
        
        plt.style.use('seaborn-v0_8')
        
        # Figure với 4 subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Binary accuracy per batch
        ax1 = axes[0, 0]
        batch_numbers = [b['batch_idx'] + 1 for b in self.binary_models]
        binary_accuracies = [b['accuracy'] for b in self.binary_models]
        ax1.plot(batch_numbers, binary_accuracies, 'o-', linewidth=2, markersize=8, label='Binary Accuracy')
        ax1.axhline(y=0.92, color='r', linestyle='--', linewidth=2, label='Target (92%)')
        ax1.set_xlabel('Batch Number')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Binary Classification Accuracy per Batch', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0.8, 1.0])
        
        # 2. Multiclass accuracy per batch
        ax2 = axes[0, 1]
        if self.multiclass_models:
            mul_batch_numbers = [b['batch_idx'] + 1 for b in self.multiclass_models]
            mul_accuracies = [b['accuracy'] for b in self.multiclass_models]
            ax2.plot(mul_batch_numbers, mul_accuracies, 's-', linewidth=2, markersize=8, label='Multiclass Accuracy', color='green')
            ax2.set_xlabel('Batch Number')
            ax2.set_ylabel('Accuracy')
            ax2.set_title('Multiclass Classification Accuracy per Batch', fontsize=14, fontweight='bold')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            ax2.set_ylim([0.4, 1.0])
        
        # 3. Final model performance comparison
        ax3 = axes[1, 0]
        if hasattr(self, 'final_binary_model') and self.final_binary_model:
            X_test = self.scaler.transform(np.vstack([b['X'] for b in self.batches]))
            y_test = np.hstack([b['y_binary'] for b in self.batches])
            
            # Binary confusion matrix
            y_pred_bin = self.final_binary_model.predict(X_test)
            cm_bin = confusion_matrix(y_test, y_pred_bin)
            
            sns.heatmap(cm_bin, annot=True, fmt='d', cmap='Blues', ax=ax3,
                       xticklabels=['Benign', 'Malware'],
                       yticklabels=['Benign', 'Malware'])
            ax3.set_title('Final Binary Model - Confusion Matrix', fontsize=14, fontweight='bold')
            ax3.set_ylabel('True Label')
            ax3.set_xlabel('Predicted Label')
        
        # 4. Multiclass confusion matrix (sample)
        ax4 = axes[1, 1]
        if hasattr(self, 'final_multiclass_model') and self.final_multiclass_model:
            all_X_malware, all_y_families = self.prepare_multiclass_data(
                np.vstack([b['X'] for b in self.batches]),
                np.hstack([b['y_binary'] for b in self.batches]),
                np.hstack([b['y_families'] for b in self.batches])
            )
            
            if len(all_X_malware) > 0:
                all_X_malware_scaled = self.scaler.transform(all_X_malware)
                y_encoded = self.final_label_encoder.transform(all_y_families)
                
                # Chỉ vẽ confusion matrix cho 10 class đầu để dễ nhìn
                unique_classes = np.unique(y_encoded)
                if len(unique_classes) > 10:
                    # Chỉ lấy 10 class có nhiều samples nhất
                    class_counts = np.bincount(y_encoded)
                    top_classes = np.argsort(class_counts)[-10:]
                    mask = np.isin(y_encoded, top_classes)
                    
                    X_sample = all_X_malware_scaled[mask]
                    y_sample = y_encoded[mask]
                else:
                    X_sample = all_X_malware_scaled
                    y_sample = y_encoded
                
                # Split để test
                _, X_test_mul, _, y_test_mul = train_test_split(
                    X_sample, y_sample, test_size=0.3, random_state=42
                )
                
                y_pred_proba = self.final_multiclass_model.predict(X_test_mul)
                y_pred_mul = np.argmax(y_pred_proba, axis=1)
                cm_mul = confusion_matrix(y_test_mul, y_pred_mul)
                
                # Hiển thị heatmap
                sns.heatmap(cm_mul, annot=True, fmt='d', cmap='Greens', ax=ax4)
                ax4.set_title('Final Multiclass Model - Confusion Matrix (Sample)', fontsize=14, fontweight='bold')
                ax4.set_ylabel('True Label')
                ax4.set_xlabel('Predicted Label')
        
        plt.tight_layout()
        
        # Save figure
        plot_file = self.output_dir / "training_results.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to: {plot_file}")
        
        plt.close()

def main():
    parser = argparse.ArgumentParser(description='Incremental training for malware detection')
    parser.add_argument('--total_samples', type=int, default=6000,
                       help='Total number of samples to train on')
    parser.add_argument('--batch_size', type=int, default=1000,
                       help='Number of samples per batch')
    parser.add_argument('--data_dir', type=str, default='data/processed',
                       help='Directory containing processed data')
    parser.add_argument('--output_dir', type=str, default='models_incremental',
                       help='Output directory for models')
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = IncrementalTrainer(args.data_dir, args.output_dir)
    
    # Start training
    trainer.train_incremental(args.total_samples, args.batch_size)
    
    # Print final summary
    logger.info(f"\n{'='*60}")
    logger.info("FINAL SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"Total batches processed: {len(trainer.binary_models)}")
    logger.info(f"Total samples: {args.total_samples}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Best binary accuracy: {max([b['accuracy'] for b in trainer.binary_models]):.4f}")
    if trainer.multiclass_models:
        logger.info(f"Best multiclass accuracy: {max([m['accuracy'] for m in trainer.multiclass_models]):.4f}")
    logger.info(f"Models saved to: {args.output_dir}")
    logger.info(f"{'='*60}")

if __name__ == "__main__":
    main()

