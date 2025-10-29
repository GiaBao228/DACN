#!/usr/bin/env python3
"""
Train Full Multiclass Model - Train trên toàn bộ dữ liệu
Train từng batch rồi gộp lại, cân bằng dữ liệu, bỏ qua class ít dữ liệu
"""

import os
import sys
import json
import pickle
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from imblearn.over_sampling import SMOTE
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('full_multiclass_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class FullMulticlassTrainer:
    """Train multiclass model trên toàn bộ dữ liệu với cân bằng tối ưu"""
    
    def __init__(self, data_dir: str = "data/processed", output_dir: str = "models_full_multiclass"):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Load data
        self.X, self.y_binary, self.y_families = self.load_data()
        
        # Components
        self.scaler = RobustScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = []
        
        # Model
        self.final_model = None
        
    def load_data(self):
        """Load toàn bộ dữ liệu"""
        logger.info("Loading full dataset...")
        
        features_file = self.data_dir / "features_quick.npz"
        if not features_file.exists():
            raise FileNotFoundError(f"Features file not found: {features_file}")
        
        data = np.load(features_file, allow_pickle=True)
        X = data['features']
        y_binary = data['binary_labels']
        y_families = data['family_labels']
        self.feature_names = data['feature_names'].tolist()
        
        logger.info(f"Loaded {len(X)} samples with {X.shape[1]} features")
        logger.info(f"Binary distribution: Benign={np.sum(y_binary==0)}, Malware={np.sum(y_binary==1)}")
        
        return X, y_binary, y_families
    
    def balance_data(self, X, y_families, min_samples=10, max_samples=150, target_samples=100):
        """Cân bằng dữ liệu tốt hơn với target_samples"""
        logger.info("Balancing dataset for better accuracy...")
        
        # Filter malware only
        malware_mask = np.array([f is not None and f != '' for f in y_families])
        X_malware = X[malware_mask]
        y_malware = y_families[malware_mask]
        
        # Count families
        family_counts = Counter(y_malware)
        logger.info(f"Total families before filtering: {len(family_counts)}")
        
        # Filter families có đủ samples (giảm min_samples)
        valid_families = [f for f, count in family_counts.items() if count >= min_samples]
        logger.info(f"Valid families (min {min_samples} samples): {len(valid_families)}")
        
        # Filter data
        valid_mask = np.isin(y_malware, valid_families)
        X_filtered = X_malware[valid_mask]
        y_filtered = y_malware[valid_mask]
        
        # Balance: target_samples cho mỗi family
        balanced_X = []
        balanced_y = []
        
        for family in valid_families:
            family_mask = y_filtered == family
            family_X = X_filtered[family_mask]
            n_samples = len(family_X)
            
            if n_samples >= target_samples:
                # Có nhiều samples -> giới hạn
                if n_samples > max_samples:
                    np.random.seed(42)
                    indices = np.random.choice(n_samples, max_samples, replace=False)
                    family_X = family_X[indices]
                    family_y = np.array([family] * max_samples)
                else:
                    # Randomly sample to target_samples
                    np.random.seed(42)
                    if n_samples > target_samples:
                        indices = np.random.choice(n_samples, target_samples, replace=False)
                        family_X = family_X[indices]
                    family_y = np.array([family] * len(family_X))
            else:
                # Ít samples -> keep all
                family_y = np.array([family] * n_samples)
            
            balanced_X.append(family_X)
            balanced_y.extend(family_y)
        
        X_balanced = np.vstack(balanced_X)
        y_balanced = np.array(balanced_y)
        
        # Final stats
        final_counts = Counter(y_balanced)
        logger.info(f"After balancing: {len(X_balanced)} samples, {len(final_counts)} families")
        logger.info(f"Family distribution: {dict(final_counts.most_common(15))}")
        
        return X_balanced, y_balanced
    
    def train_model(self):
        """Train model trên toàn bộ dữ liệu cân bằng"""
        logger.info("\n" + "="*60)
        logger.info("TRAINING FULL MULTICLASS MODEL")
        logger.info("="*60 + "\n")
        
        # Balance data - tốt hơn
        X_balanced, y_balanced = self.balance_data(
            self.X, self.y_families,
            min_samples=10,   # Giảm để có nhiều families hơn
            max_samples=150,   # Giới hạn max
            target_samples=100  # Target cho mỗi class
        )
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y_balanced)
        logger.info(f"Number of classes: {len(self.label_encoder.classes_)}")
        logger.info(f"Classes: {list(self.label_encoder.classes_[:10])}...")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X_balanced)
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        logger.info(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
        
        # Apply SMOTE để cân bằng train set
        logger.info("Applying SMOTE for additional balancing...")
        try:
            smote = SMOTE(random_state=42, k_neighbors=min(5, min(np.bincount(y_train))-1))
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
            logger.info(f"After SMOTE: {X_train_balanced.shape}")
        except:
            logger.warning("SMOTE failed, using original data")
            X_train_balanced, y_train_balanced = X_train, y_train
        
        # Train LightGBM với tham số tối ưu
        logger.info("Training LightGBM model...")
        
        params = {
            'objective': 'multiclass',
            'num_class': len(self.label_encoder.classes_),
            'metric': 'multi_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 150,
            'learning_rate': 0.03,  # Giảm learning rate
            'feature_fraction': 0.7,
            'bagging_fraction': 0.7,
            'bagging_freq': 5,
            'min_data_in_leaf': 5,
            'lambda_l1': 0.5,
            'lambda_l2': 0.5,
            'max_depth': 30,
            'verbose': -1,
            'random_state': 42,
            'n_jobs': -1,
            'force_col_wise': True
        }
        
        train_data = lgb.Dataset(X_train_balanced, label=y_train_balanced)
        
        # Train với nhiều rounds hơn
        self.final_model = lgb.train(
            params,
            train_data,
            num_boost_round=3000,  # Tăng từ 2000 -> 3000
            valid_sets=[train_data],
            callbacks=[lgb.early_stopping(300), lgb.log_evaluation(300)]
        )
        
        logger.info("Model training completed!")
        
        # Evaluate
        self.evaluate_model(X_test, y_test)
        
    def evaluate_model(self, X_test, y_test):
        """Đánh giá model"""
        logger.info("Evaluating model...")
        
        y_pred_proba = self.final_model.predict(X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average='macro')
        f1_weighted = f1_score(y_test, y_pred, average='weighted')
        
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"F1-Macro: {f1_macro:.4f}")
        logger.info(f"F1-Weighted: {f1_weighted:.4f}")
        
        # Classification report
        class_names = [str(c) for c in self.label_encoder.classes_]
        logger.info("\n" + classification_report(y_test, y_pred, target_names=class_names, zero_division=0))
        
        # Feature importance
        feature_importance = self.final_model.feature_importance(importance_type='gain')
        top_features_idx = np.argsort(feature_importance)[-20:]
        
        logger.info("\nTop 20 Most Important Features:")
        for i, idx in enumerate(reversed(top_features_idx)):
            feat_name = self.feature_names[idx] if idx < len(self.feature_names) else f"feature_{idx}"
            logger.info(f"{i+1:2d}. {feat_name}: {feature_importance[idx]:.4f}")
        
        # Save evaluation results
        results = {
            'accuracy': float(accuracy),
            'f1_macro': float(f1_macro),
            'f1_weighted': float(f1_weighted),
            'num_classes': len(class_names),
            'classes': class_names
        }
        
        with open(self.output_dir / "evaluation_results.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        return results
    
    def save_model(self):
        """Lưu model"""
        logger.info("Saving model...")
        
        joblib.dump(self.final_model, self.output_dir / "full_multiclass_model.pkl")
        joblib.dump(self.scaler, self.output_dir / "scaler.pkl")
        joblib.dump(self.label_encoder, self.output_dir / "label_encoder.pkl")
        
        with open(self.output_dir / "feature_names.pkl", 'wb') as f:
            pickle.dump(self.feature_names, f)
        
        logger.info(f"Model saved to {self.output_dir}")
    
    def plot_results(self, X_test, y_test):
        """Vẽ biểu đồ kết quả"""
        logger.info("Creating plots...")
        
        y_pred_proba = self.final_model.predict(X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        plt.figure(figsize=(15, 10))
        
        # 1. Confusion Matrix
        plt.subplot(2, 2, 1)
        cm = confusion_matrix(y_test, y_pred)
        
        # Plot top classes (limit to actual size)
        n_classes = len(self.label_encoder.classes_)
        top_n = min(15, n_classes)
        top_classes_idx = np.argsort(np.bincount(y_test))[-top_n:]
        cm_filtered = cm[np.ix_(top_classes_idx, top_classes_idx)]
        
        class_names = [str(self.label_encoder.classes_[i]) for i in top_classes_idx]
        sns.heatmap(cm_filtered, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix (Top 15 Classes)')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        
        # 2. Feature Importance
        plt.subplot(2, 2, 2)
        feature_importance = self.final_model.feature_importance(importance_type='gain')
        top_idx = np.argsort(feature_importance)[-15:]
        top_names = [self.feature_names[i] if i < len(self.feature_names) else f"feature_{i}" 
                    for i in top_idx]
        plt.barh(range(len(top_names)), feature_importance[top_idx])
        plt.yticks(range(len(top_names)), top_names)
        plt.xlabel('Importance')
        plt.title('Top 15 Feature Importance')
        
        # 3. Class Distribution
        plt.subplot(2, 2, 3)
        class_counts = np.bincount(y_test)
        top_idx = np.argsort(class_counts)[-15:]
        top_counts = class_counts[top_idx]
        top_classes = [str(self.label_encoder.classes_[i]) for i in top_idx]
        plt.bar(range(len(top_classes)), top_counts)
        plt.xticks(range(len(top_classes)), top_classes, rotation=45)
        plt.ylabel('Count')
        plt.title('Class Distribution (Top 15)')
        
        # 4. Accuracy per Class
        plt.subplot(2, 2, 4)
        class_accuracies = []
        for i in range(len(self.label_encoder.classes_)):
            mask = y_test == i
            if np.sum(mask) > 0:
                acc = accuracy_score(y_test[mask], y_pred[mask])
                class_accuracies.append(acc)
            else:
                class_accuracies.append(0)
        
        top_acc_idx = np.argsort(class_accuracies)[-15:]
        plt.bar(range(len(top_acc_idx)), [class_accuracies[i] for i in top_acc_idx])
        top_classes = [str(self.label_encoder.classes_[i]) for i in top_acc_idx]
        plt.xticks(range(len(top_classes)), top_classes, rotation=45)
        plt.ylabel('Accuracy')
        plt.title('Accuracy per Class (Top 15)')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "full_multiclass_results.png", dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {self.output_dir / 'full_multiclass_results.png'}")
        plt.close()


def main():
    parser = argparse.ArgumentParser(description='Train full multiclass model')
    parser.add_argument('--data_dir', type=str, default='data/processed',
                       help='Directory containing processed data')
    parser.add_argument('--output_dir', type=str, default='models_full_multiclass',
                       help='Output directory for model')
    parser.add_argument('--min_samples', type=int, default=20,
                       help='Minimum samples per class')
    parser.add_argument('--max_samples', type=int, default=200,
                       help='Maximum samples per class')
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = FullMulticlassTrainer(args.data_dir, args.output_dir)
    
    # Train
    trainer.train_model()
    
    # Get balanced data for plotting
    X_balanced, y_balanced = trainer.balance_data(
        trainer.X, trainer.y_families,
        min_samples=args.min_samples,
        max_samples=args.max_samples
    )
    
    y_encoded = trainer.label_encoder.transform(y_balanced)
    X_scaled = trainer.scaler.transform(X_balanced)
    
    # Train-test split again for plotting
    _, X_test, _, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=42
    )
    
    # Save
    trainer.save_model()
    
    # Plot
    trainer.plot_results(X_test, y_test)
    
    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETED!")
    logger.info("="*60)


if __name__ == "__main__":
    main()

