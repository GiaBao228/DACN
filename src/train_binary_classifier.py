# train_binary_classifier.py
"""
Script để train model binary classification cho malware detection
"""
import argparse
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
import pickle
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class BinaryMalwareClassifier:
    """Binary classifier để phân loại malware/benign"""
    
    def __init__(self, data_dir: str = "data/processed", model_dir: str = "models_binary"):
        self.data_dir = Path(data_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        
    def load_quick_data(self):
        """Load dữ liệu quick để test nhanh"""
        logger.info("Loading quick dataset...")
        
        # Load features
        features_file = self.data_dir / "features_quick.npz"
        if not features_file.exists():
            raise FileNotFoundError(f"Quick features file not found: {features_file}")
        
        data = np.load(features_file, allow_pickle=True)
        X = data['features']
        y_binary = data['binary_labels']
        y_families = data['family_labels']
        self.feature_names = data['feature_names'].tolist()
        
        logger.info(f"Quick dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
        logger.info(f"Binary class distribution: {np.bincount(y_binary)}")
        
        return X, y_binary, y_families
    
    def load_full_data(self, max_samples: int = None):
        """Load dữ liệu full từ các batches"""
        logger.info("Loading full dataset from batches...")
        
        # Get all batch files
        batch_files = sorted((self.data_dir / "batches").glob("batch_*.npz"))
        if not batch_files:
            raise FileNotFoundError("No batch files found in data/processed/batches/")
        
        logger.info(f"Found {len(batch_files)} batch files")
        
        all_features = []
        all_binary_labels = []
        all_family_labels = []
        
        total_samples = 0
        
        for i, batch_file in enumerate(batch_files):
            if max_samples and total_samples >= max_samples:
                break
                
            logger.info(f"Loading batch {i+1}/{len(batch_files)}: {batch_file.name}")
            
            data = np.load(batch_file, allow_pickle=True)
            features = data['features']
            binary_labels = data['binary_labels']
            family_labels = data['family_labels']
            
            # Limit samples if needed
            if max_samples and total_samples + len(features) > max_samples:
                remaining = max_samples - total_samples
                features = features[:remaining]
                binary_labels = binary_labels[:remaining]
                family_labels = family_labels[:remaining]
            
            all_features.append(features)
            all_binary_labels.append(binary_labels)
            all_family_labels.append(family_labels)
            
            total_samples += len(features)
            
            if max_samples and total_samples >= max_samples:
                break
        
        # Combine all batches
        X = np.vstack(all_features)
        y_binary = np.concatenate(all_binary_labels)
        y_families = np.concatenate(all_family_labels)
        
        # Load feature names from summary
        summary_file = self.data_dir / "extraction_summary.json"
        if summary_file.exists():
            with open(summary_file, 'r') as f:
                summary = json.load(f)
                self.feature_names = summary['feature_names']
        
        logger.info(f"Full dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
        logger.info(f"Binary class distribution: {np.bincount(y_binary)}")
        
        return X, y_binary, y_families
    
    def prepare_data(self, X, y_binary, test_size=0.2, random_state=42):
        """Chuẩn bị dữ liệu cho training"""
        logger.info("Preparing data for training...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_binary, test_size=test_size, random_state=random_state, stratify=y_binary
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        logger.info(f"Training set: {X_train_scaled.shape}")
        logger.info(f"Test set: {X_test_scaled.shape}")
        logger.info(f"Training class distribution: {np.bincount(y_train)}")
        logger.info(f"Test class distribution: {np.bincount(y_test)}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_model(self, X_train, y_train, use_grid_search=False):
        """Train binary classification model"""
        logger.info("Training binary classification model...")
        
        if use_grid_search:
            # Grid search for best parameters
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            
            rf = RandomForestClassifier(random_state=42, n_jobs=-1)
            grid_search = GridSearchCV(
                rf, param_grid, cv=3, scoring='roc_auc', n_jobs=-1, verbose=1
            )
            
            logger.info("Performing grid search...")
            grid_search.fit(X_train, y_train)
            
            self.model = grid_search.best_estimator_
            logger.info(f"Best parameters: {grid_search.best_params_}")
            logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
            
        else:
            # Use default parameters
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
                verbose=1
            )
            
            logger.info("Training with default parameters...")
            self.model.fit(X_train, y_train)
        
        logger.info("Model training completed!")
        
    def evaluate_model(self, X_test, y_test):
        """Đánh giá hiệu suất model"""
        logger.info("Evaluating model...")
        
        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Metrics
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        logger.info(f"AUC Score: {auc_score:.4f}")
        logger.info("\nClassification Report:")
        logger.info(classification_report(y_test, y_pred, target_names=['Benign', 'Malware']))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        logger.info("\nConfusion Matrix:")
        logger.info(cm)
        
        # Feature importance
        feature_importance = self.model.feature_importances_
        top_features_idx = np.argsort(feature_importance)[-20:]  # Top 20 features
        
        logger.info("\nTop 20 Most Important Features:")
        for i, idx in enumerate(reversed(top_features_idx)):
            if idx < len(self.feature_names):
                logger.info(f"{i+1:2d}. {self.feature_names[idx]}: {feature_importance[idx]:.4f}")
            else:
                logger.info(f"{i+1:2d}. feature_{idx}: {feature_importance[idx]:.4f}")
        
        # Create top features list safely
        top_features = []
        for idx in reversed(top_features_idx):
            if idx < len(self.feature_names):
                top_features.append((self.feature_names[idx], feature_importance[idx]))
            else:
                top_features.append((f"feature_{idx}", feature_importance[idx]))
        
        return {
            'auc_score': auc_score,
            'classification_report': classification_report(y_test, y_pred, target_names=['Benign', 'Malware'], output_dict=True),
            'confusion_matrix': cm.tolist(),
            'feature_importance': feature_importance.tolist(),
            'top_features': top_features
        }
    
    def save_model(self, evaluation_results=None):
        """Lưu model và scaler"""
        logger.info("Saving model and scaler...")
        
        # Save model
        model_file = self.model_dir / "binary_rf_model.pkl"
        joblib.dump(self.model, model_file)
        
        # Save scaler
        scaler_file = self.model_dir / "scaler.pkl"
        joblib.dump(self.scaler, scaler_file)
        
        # Save feature names
        features_file = self.model_dir / "feature_names.pkl"
        with open(features_file, 'wb') as f:
            pickle.dump(self.feature_names, f)
        
        # Save evaluation results
        if evaluation_results:
            results_file = self.model_dir / "evaluation_results.json"
            with open(results_file, 'w') as f:
                json.dump(evaluation_results, f, indent=2)
        
        logger.info(f"Model saved to {self.model_dir}")
        
    def plot_results(self, X_test, y_test, save_plots=True):
        """Vẽ biểu đồ kết quả"""
        logger.info("Creating plots...")
        
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        plt.figure(figsize=(15, 5))
        
        # ROC Curve
        plt.subplot(1, 3, 1)
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc="lower right")
        
        # Feature Importance
        plt.subplot(1, 3, 2)
        feature_importance = self.model.feature_importances_
        top_features_idx = np.argsort(feature_importance)[-15:]
        top_features_names = []
        for idx in top_features_idx:
            if idx < len(self.feature_names):
                top_features_names.append(self.feature_names[idx])
            else:
                top_features_names.append(f"feature_{idx}")
        top_features_importance = feature_importance[top_features_idx]
        
        plt.barh(range(len(top_features_names)), top_features_importance)
        plt.yticks(range(len(top_features_names)), top_features_names)
        plt.xlabel('Feature Importance')
        plt.title('Top 15 Feature Importance')
        
        # Confusion Matrix
        plt.subplot(1, 3, 3)
        y_pred = self.model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Benign', 'Malware'], 
                   yticklabels=['Benign', 'Malware'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        plt.tight_layout()
        
        if save_plots:
            plot_file = self.model_dir / "binary_classification_results.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            logger.info(f"Plots saved to {plot_file}")
        
        plt.show()

def main():
    parser = argparse.ArgumentParser(description='Train binary malware classifier')
    parser.add_argument('--data_type', type=str, choices=['quick', 'full'], default='quick',
                       help='Type of data to use (quick or full)')
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum samples to use (for full dataset)')
    parser.add_argument('--use_grid_search', action='store_true',
                       help='Use grid search for hyperparameter tuning')
    parser.add_argument('--data_dir', type=str, default='data/processed',
                       help='Directory containing processed data')
    parser.add_argument('--model_dir', type=str, default='models_binary',
                       help='Directory to save trained model')
    
    args = parser.parse_args()
    
    # Initialize classifier
    classifier = BinaryMalwareClassifier(args.data_dir, args.model_dir)
    
    start_time = time.time()
    
    try:
        # Load data
        if args.data_type == 'quick':
            X, y_binary, y_families = classifier.load_quick_data()
        else:
            X, y_binary, y_families = classifier.load_full_data(args.max_samples)
        
        # Prepare data
        X_train, X_test, y_train, y_test = classifier.prepare_data(X, y_binary)
        
        # Train model
        classifier.train_model(X_train, y_train, args.use_grid_search)
        
        # Evaluate model
        evaluation_results = classifier.evaluate_model(X_test, y_test)
        
        # Save model
        classifier.save_model(evaluation_results)
        
        # Create plots
        classifier.plot_results(X_test, y_test)
        
        # Print summary
        duration = time.time() - start_time
        logger.info(f"\n=== TRAINING SUMMARY ===")
        logger.info(f"Data type: {args.data_type}")
        logger.info(f"Total samples: {len(X):,}")
        logger.info(f"Training samples: {len(X_train):,}")
        logger.info(f"Test samples: {len(X_test):,}")
        logger.info(f"Features: {X.shape[1]}")
        logger.info(f"AUC Score: {evaluation_results['auc_score']:.4f}")
        logger.info(f"Training time: {duration/60:.2f} minutes")
        logger.info(f"Model saved to: {args.model_dir}")
        
    except Exception as e:
        logger.error(f"Error during training: {e}")
        raise

if __name__ == "__main__":
    main()
