# train_multiclass_optimized.py
"""
Script tối ưu để train model đa lớp (multiclass) với accuracy cao (mục tiêu 85%+)
Sử dụng dữ liệu từ thư mục processed với cân bằng dữ liệu tối ưu
"""
import argparse
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
import pickle
import time
import lightgbm as lgb
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE, SVMSMOTE
from imblearn.under_sampling import RandomUnderSampler, EditedNearestNeighbours
from imblearn.combine import SMOTEENN, SMOTETomek
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class OptimizedMulticlassMalwareClassifier:
    """Optimized multiclass classifier với cân bằng dữ liệu tối ưu"""
    
    def __init__(self, data_dir: str = "data/processed", model_dir: str = "models_multiclass_optimized"):
        self.data_dir = Path(data_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        self.model = None
        self.scaler = RobustScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = []
        self.feature_selector = None
        
    def load_processed_data(self, min_family_samples=15, target_samples_per_class=100):
        """Load dữ liệu từ thư mục processed với cân bằng tối ưu"""
        logger.info("Loading processed dataset with optimal balancing...")
        
        # Load features_quick.npz
        features_file = self.data_dir / "features_quick.npz"
        if not features_file.exists():
            raise FileNotFoundError(f"Quick features file not found: {features_file}")
        
        data = np.load(features_file, allow_pickle=True)
        X = data['features']
        y_binary = data['binary_labels']
        y_families = data['family_labels']
        self.feature_names = data['feature_names'].tolist()
        
        logger.info(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
        
        # Filter only malware samples for multiclass
        malware_mask = y_binary == 1
        X_malware = X[malware_mask]
        y_families_malware = y_families[malware_mask]
        
        logger.info(f"Malware samples for multiclass: {len(X_malware)}")
        
        # Remove 'unknown' class
        logger.info("Removing 'unknown' class...")
        known_mask = y_families_malware != None
        X_malware = X_malware[known_mask]
        y_families_malware = y_families_malware[known_mask]
        
        # Count family distribution
        family_counts = Counter(y_families_malware)
        logger.info(f"Number of unique families: {len(family_counts)}")
        logger.info(f"Top 15 families: {dict(family_counts.most_common(15))}")
        
        # Filter families with minimum samples
        valid_families = [family for family, count in family_counts.items() 
                         if count >= min_family_samples]
        
        valid_mask = np.isin(y_families_malware, valid_families)
        X_malware = X_malware[valid_mask]
        y_families_malware = y_families_malware[valid_mask]
        
        logger.info(f"After filtering (min {min_family_samples} samples per family): {len(X_malware)} samples")
        logger.info(f"Number of valid families: {len(valid_families)}")
        
        # Optimal balancing strategy
        X_malware, y_families_malware = self._optimal_balancing(
            X_malware, y_families_malware, target_samples_per_class
        )
        
        # Final family distribution
        family_counts_final = Counter(y_families_malware)
        logger.info(f"Final family distribution: {dict(family_counts_final.most_common(10))}")
        logger.info(f"Total samples after balancing: {len(X_malware)}")
        
        return X_malware, y_families_malware
    
    def _optimal_balancing(self, X, y, target_samples_per_class):
        """Optimal balancing strategy với multiple techniques"""
        logger.info("Applying optimal balancing strategy...")
        
        family_counts = Counter(y)
        balanced_indices = []
        
        # Separate families into groups based on sample count
        large_families = []  # > target_samples_per_class
        medium_families = []  # 10-100 samples
        small_families = []  # < 10 samples
        
        for family, count in family_counts.items():
            if count > target_samples_per_class:
                large_families.append(family)
            elif count >= 10:
                medium_families.append(family)
            else:
                small_families.append(family)
        
        logger.info(f"Large families (>={target_samples_per_class}): {len(large_families)}")
        logger.info(f"Medium families (10-{target_samples_per_class-1}): {len(medium_families)}")
        logger.info(f"Small families (<10): {len(small_families)}")
        
        # Process each group differently
        for family, count in family_counts.items():
            family_indices = np.where(y == family)[0]
            
            if family in large_families:
                # Undersample large families
                logger.info(f"Undersampling family '{family}': {count} -> {target_samples_per_class}")
                np.random.seed(42)
                selected_indices = np.random.choice(
                    family_indices, target_samples_per_class, replace=False
                )
                balanced_indices.extend(selected_indices.tolist())
                
            elif family in medium_families:
                # Use SMOTE for medium families
                logger.info(f"SMOTE oversampling family '{family}': {count} -> {target_samples_per_class}")
                family_X = X[family_indices]
                
                if len(family_X) > 1:
                    try:
                        # Use SVMSMOTE for better quality synthetic samples
                        smote = SVMSMOTE(random_state=42, k_neighbors=min(3, len(family_X)-1))
                        family_X_resampled, _ = smote.fit_resample(family_X, np.zeros(len(family_X)))
                        
                        # Take only the additional samples needed
                        additional_needed = target_samples_per_class - count
                        if len(family_X_resampled) > target_samples_per_class:
                            np.random.seed(42)
                            selected_indices = np.random.choice(
                                len(family_X_resampled), target_samples_per_class, replace=False
                            )
                            family_X_resampled = family_X_resampled[selected_indices]
                        
                        # Add original samples
                        balanced_indices.extend(family_indices.tolist())
                        
                        # Add synthetic samples
                        synthetic_indices = list(range(len(X), len(X) + len(family_X_resampled) - count))
                        balanced_indices.extend(synthetic_indices)
                        
                        # Extend X and y with synthetic samples
                        X = np.vstack([X, family_X_resampled[count:]])
                        y = np.concatenate([y, [family] * (len(family_X_resampled) - count)])
                        
                    except Exception as e:
                        logger.warning(f"SVMSMOTE failed for family '{family}': {e}")
                        # Fallback to random oversampling
                        np.random.seed(42)
                        additional_indices = np.random.choice(
                            family_indices, target_samples_per_class - count, replace=True
                        )
                        balanced_indices.extend(family_indices.tolist())
                        balanced_indices.extend(additional_indices.tolist())
                else:
                    # If only 1 sample, just duplicate it
                    np.random.seed(42)
                    additional_indices = np.random.choice(
                        family_indices, target_samples_per_class - count, replace=True
                    )
                    balanced_indices.extend(family_indices.tolist())
                    balanced_indices.extend(additional_indices.tolist())
                    
            else:  # small families
                # Keep all samples for small families
                logger.info(f"Keeping all samples for small family '{family}': {count}")
                balanced_indices.extend(family_indices.tolist())
        
        balanced_indices = np.array(balanced_indices)
        return X[balanced_indices], y[balanced_indices]
    
    def feature_selection_optimized(self, X, y, method='mutual_info', k=400):
        """Optimized feature selection"""
        logger.info(f"Applying optimized feature selection: {method}, k={k}")
        
        # Ensure k doesn't exceed number of features
        k = min(k, X.shape[1])
        
        if method == 'mutual_info':
            self.feature_selector = SelectKBest(score_func=mutual_info_classif, k=k)
            X_selected = self.feature_selector.fit_transform(X, y)
        elif method == 'f_classif':
            self.feature_selector = SelectKBest(score_func=f_classif, k=k)
            X_selected = self.feature_selector.fit_transform(X, y)
        elif method == 'combined':
            # Use both methods and combine
            selector1 = SelectKBest(score_func=f_classif, k=k//2)
            selector2 = SelectKBest(score_func=mutual_info_classif, k=k//2)
            
            X1 = selector1.fit_transform(X, y)
            X2 = selector2.fit_transform(X, y)
            
            # Combine selected features
            features1 = selector1.get_support(indices=True)
            features2 = selector2.get_support(indices=True)
            combined_features = np.union1d(features1, features2)
            
            # Create a custom selector
            class CombinedSelector:
                def __init__(self, selected_features):
                    self.selected_features = selected_features
                
                def transform(self, X):
                    return X[:, self.selected_features]
                
                def get_support(self, indices=False):
                    if indices:
                        return self.selected_features
                    else:
                        support = np.zeros(X.shape[1], dtype=bool)
                        support[self.selected_features] = True
                        return support
            
            self.feature_selector = CombinedSelector(combined_features)
            X_selected = self.feature_selector.transform(X)
        else:
            # Default to mutual_info
            self.feature_selector = SelectKBest(score_func=mutual_info_classif, k=k)
            X_selected = self.feature_selector.fit_transform(X, y)
        
        # Update feature names safely
        if hasattr(self.feature_selector, 'get_support'):
            try:
                selected_features = self.feature_selector.get_support(indices=True)
                # Ensure indices are within bounds
                valid_indices = [i for i in selected_features if i < len(self.feature_names)]
                self.feature_names = [self.feature_names[i] for i in valid_indices]
            except:
                # If get_support fails, keep original feature names
                logger.warning("Could not get feature support, keeping original feature names")
        
        logger.info(f"Feature selection completed: {X.shape[1]} -> {X_selected.shape[1]} features")
        return X_selected
    
    def prepare_data_optimized(self, X, y_families, test_size=0.2, random_state=42):
        """Chuẩn bị dữ liệu với các kỹ thuật tối ưu"""
        logger.info("Preparing data with optimized techniques...")
        
        # Encode family labels
        y_encoded = self.label_encoder.fit_transform(y_families)
        
        logger.info(f"Number of classes: {len(self.label_encoder.classes_)}")
        logger.info(f"Class names: {self.label_encoder.classes_[:10]}...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
        )
        
        logger.info(f"Before scaling - Training set: {X_train.shape}")
        logger.info(f"Before scaling - Test set: {X_test.shape}")
        
        # Feature selection on training data
        X_train_selected = self.feature_selection_optimized(X_train, y_train, method='mutual_info')
        X_test_selected = self.feature_selector.transform(X_test)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train_selected)
        X_test_scaled = self.scaler.transform(X_test_selected)
        
        # Apply advanced SMOTE
        logger.info("Applying advanced SMOTE...")
        try:
            # Try BorderlineSMOTE first
            smote = BorderlineSMOTE(random_state=random_state, k_neighbors=min(3, min(np.bincount(y_train))-1))
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
            logger.info("BorderlineSMOTE applied successfully")
        except:
            try:
                # Try ADASYN
                smote = ADASYN(random_state=random_state, n_neighbors=min(3, min(np.bincount(y_train))-1))
                X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
                logger.info("ADASYN applied successfully")
            except:
                # Fallback to regular SMOTE
                smote = SMOTE(random_state=random_state, k_neighbors=min(3, min(np.bincount(y_train))-1))
                X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
                logger.info("Regular SMOTE applied successfully")
        
        logger.info(f"After balancing - Training set: {X_train_balanced.shape}")
        logger.info(f"After balancing - Class distribution: {np.bincount(y_train_balanced)}")
        
        return X_train_balanced, X_test_scaled, y_train_balanced, y_test
    
    def train_optimized_model(self, X_train, y_train, use_cv=True):
        """Train optimized ensemble model"""
        logger.info("Training optimized ensemble model...")
        
        # Optimized LightGBM parameters for higher accuracy
        lgb_params = {
            'objective': 'multiclass',
            'num_class': len(np.unique(y_train)),
            'metric': 'multi_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 100,  # Tăng để model phức tạp hơn
            'learning_rate': 0.02,  # Giảm learning rate
            'feature_fraction': 0.6,  # Giảm để tránh overfitting
            'bagging_fraction': 0.6,
            'bagging_freq': 5,
            'min_data_in_leaf': 10,  # Giảm để học chi tiết hơn
            'min_sum_hessian_in_leaf': 1e-4,
            'lambda_l1': 0.3,  # Tăng regularization
            'lambda_l2': 0.3,
            'max_depth': 25,  # Tăng độ sâu
            'verbose': -1,
            'random_state': 42,
            'n_jobs': -1,
            'force_col_wise': True,
            'min_gain_to_split': 0.01  # Thêm để tránh overfitting
        }
        
        # Optimized Random Forest parameters
        rf_params = {
            'n_estimators': 300,  # Tăng số trees
            'max_depth': 30,  # Tăng độ sâu
            'min_samples_split': 2,  # Giảm để học chi tiết hơn
            'min_samples_leaf': 1,  # Giảm để học chi tiết hơn
            'max_features': 'sqrt',
            'random_state': 42,
            'n_jobs': -1,
            'class_weight': 'balanced',
            'bootstrap': True,
            'oob_score': True
        }
        
        # Extra Trees parameters
        et_params = {
            'n_estimators': 200,
            'max_depth': 25,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'max_features': 'sqrt',
            'random_state': 42,
            'n_jobs': -1,
            'class_weight': 'balanced',
            'bootstrap': True
        }
        
        if use_cv:
            # Cross-validation for LightGBM
            logger.info("Performing cross-validation for LightGBM...")
            train_data = lgb.Dataset(X_train, label=y_train)
            
            cv_results = lgb.cv(
                lgb_params, train_data, num_boost_round=5000, 
                nfold=5, stratified=True, shuffle=True,
                return_cvbooster=True, seed=42,
                callbacks=[lgb.early_stopping(200)]
            )
            
            # Get best iteration from CV results
            if 'valid multi_logloss-mean' in cv_results:
                best_iteration = len(cv_results['valid multi_logloss-mean'])
            elif 'multi_logloss-mean' in cv_results:
                best_iteration = len(cv_results['multi_logloss-mean'])
            else:
                # Fallback: use the length of any available metric
                available_keys = list(cv_results.keys())
                if available_keys:
                    best_iteration = len(cv_results[available_keys[0]])
                    logger.warning(f"Using fallback iteration count from key: {available_keys[0]}")
                else:
                    best_iteration = 1000  # Default fallback
                    logger.warning("No CV results found, using default iteration count: 1000")
            
            logger.info(f"Best iteration from CV: {best_iteration}")
            
            # Train final models
            logger.info("Training LightGBM...")
            self.lgb_model = lgb.train(
                lgb_params, train_data, num_boost_round=best_iteration,
                valid_sets=[train_data], callbacks=[lgb.early_stopping(200), lgb.log_evaluation(100)]
            )
            
            logger.info("Training Random Forest...")
            self.rf_model = RandomForestClassifier(**rf_params)
            self.rf_model.fit(X_train, y_train)
            
            logger.info("Training Extra Trees...")
            self.et_model = ExtraTreesClassifier(**et_params)
            self.et_model.fit(X_train, y_train)
            
        else:
            # Train without CV
            train_data = lgb.Dataset(X_train, label=y_train)
            
            self.lgb_model = lgb.train(
                lgb_params, train_data, num_boost_round=3000,
                valid_sets=[train_data], callbacks=[lgb.early_stopping(200), lgb.log_evaluation(100)]
            )
            
            self.rf_model = RandomForestClassifier(**rf_params)
            self.rf_model.fit(X_train, y_train)
            
            self.et_model = ExtraTreesClassifier(**et_params)
            self.et_model.fit(X_train, y_train)
        
        logger.info("Optimized ensemble model training completed!")
    
    def predict_ensemble_optimized(self, X_test):
        """Predict using optimized ensemble model"""
        # Get predictions from all models
        lgb_pred_proba = self.lgb_model.predict(X_test)
        rf_pred_proba = self.rf_model.predict_proba(X_test)
        et_pred_proba = self.et_model.predict_proba(X_test)
        
        # Weighted average (LightGBM gets higher weight as it usually performs better)
        ensemble_pred_proba = (0.5 * lgb_pred_proba + 0.3 * rf_pred_proba + 0.2 * et_pred_proba)
        
        # Get final predictions
        ensemble_pred = np.argmax(ensemble_pred_proba, axis=1)
        
        return ensemble_pred, ensemble_pred_proba
    
    def evaluate_model(self, X_test, y_test):
        """Đánh giá hiệu suất model"""
        logger.info("Evaluating optimized multiclass model...")
        
        # Predictions
        y_pred, y_pred_proba = self.predict_ensemble_optimized(X_test)
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average='macro')
        f1_weighted = f1_score(y_test, y_pred, average='weighted')
        
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"F1-Score (Macro): {f1_macro:.4f}")
        logger.info(f"F1-Score (Weighted): {f1_weighted:.4f}")
        
        # Classification Report
        class_names = self.label_encoder.classes_
        class_names_clean = [str(name) if name is not None else 'unknown' for name in class_names]
        logger.info("\nClassification Report:")
        logger.info(classification_report(y_test, y_pred, target_names=class_names_clean))
        
        # Detailed F1-score per class
        logger.info("\nDetailed F1-Score per Class:")
        f1_per_class = f1_score(y_test, y_pred, average=None)
        for i, (class_name, f1) in enumerate(zip(class_names_clean, f1_per_class)):
            if not np.isnan(f1):
                logger.info(f"  {class_name}: {f1:.4f}")
        
        # Top 10 best performing classes
        valid_f1_indices = [i for i, f1 in enumerate(f1_per_class) if not np.isnan(f1)]
        if valid_f1_indices:
            top_f1_indices = sorted(valid_f1_indices, key=lambda i: f1_per_class[i], reverse=True)[:10]
            logger.info("\nTop 10 Best Performing Classes (by F1-Score):")
            for i, idx in enumerate(top_f1_indices):
                logger.info(f"  {i+1:2d}. {class_names_clean[idx]}: {f1_per_class[idx]:.4f}")
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        logger.info(f"\nConfusion Matrix shape: {cm.shape}")
        
        # Feature importance (from LightGBM)
        feature_importance = self.lgb_model.feature_importance(importance_type='gain')
        top_features_idx = np.argsort(feature_importance)[-20:]
        
        logger.info("\nTop 20 Most Important Features:")
        for i, idx in enumerate(reversed(top_features_idx)):
            if idx < len(self.feature_names):
                logger.info(f"{i+1:2d}. {self.feature_names[idx]}: {feature_importance[idx]:.4f}")
            else:
                logger.info(f"{i+1:2d}. feature_{idx}: {feature_importance[idx]:.4f}")
        
        return {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'classification_report': classification_report(y_test, y_pred, target_names=class_names_clean, output_dict=True),
            'confusion_matrix': cm.tolist(),
            'feature_importance': feature_importance.tolist(),
            'top_features': [(self.feature_names[idx] if idx < len(self.feature_names) else f"feature_{idx}", 
                            feature_importance[idx]) for idx in reversed(top_features_idx)]
        }
    
    def save_model(self, evaluation_results=None):
        """Lưu model và components"""
        logger.info("Saving optimized multiclass model and components...")
        
        # Save models
        lgb_file = self.model_dir / "optimized_lgb_model.pkl"
        joblib.dump(self.lgb_model, lgb_file)
        
        rf_file = self.model_dir / "optimized_rf_model.pkl"
        joblib.dump(self.rf_model, rf_file)
        
        et_file = self.model_dir / "optimized_et_model.pkl"
        joblib.dump(self.et_model, et_file)
        
        # Save scaler
        scaler_file = self.model_dir / "optimized_scaler.pkl"
        joblib.dump(self.scaler, scaler_file)
        
        # Save label encoder
        encoder_file = self.model_dir / "optimized_label_encoder.pkl"
        joblib.dump(self.label_encoder, encoder_file)
        
        # Save feature selector
        if self.feature_selector is not None:
            selector_file = self.model_dir / "optimized_feature_selector.pkl"
            joblib.dump(self.feature_selector, selector_file)
        
        # Save feature names
        features_file = self.model_dir / "optimized_feature_names.pkl"
        with open(features_file, 'wb') as f:
            pickle.dump(self.feature_names, f)
        
        # Save evaluation results
        if evaluation_results:
            results_file = self.model_dir / "optimized_evaluation_results.json"
            with open(results_file, 'w') as f:
                json.dump(evaluation_results, f)
        
        logger.info(f"Optimized multiclass model saved to {self.model_dir}")
    
    def plot_results(self, X_test, y_test, save_plots=True, max_classes_plot=20):
        """Vẽ biểu đồ kết quả"""
        logger.info("Creating optimized multiclass plots...")
        
        y_pred, y_pred_proba = self.predict_ensemble_optimized(X_test)
        
        # Get class names
        class_names = self.label_encoder.classes_
        class_names_clean = [str(name) if name is not None else 'unknown' for name in class_names]
        
        plt.figure(figsize=(20, 12))
        
        # Feature Importance
        plt.subplot(2, 3, 1)
        feature_importance = self.lgb_model.feature_importance(importance_type='gain')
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
        plt.title('Top 15 Feature Importance (LightGBM)')
        
        # Confusion Matrix (for top classes only)
        plt.subplot(2, 3, 2)
        cm = confusion_matrix(y_test, y_pred)
        
        # Get top classes by frequency
        class_counts = np.bincount(y_test)
        top_class_indices = np.argsort(class_counts)[-max_classes_plot:]
        
        # Filter confusion matrix for top classes
        cm_filtered = cm[np.ix_(top_class_indices, top_class_indices)]
        class_names_filtered = [class_names_clean[i] for i in top_class_indices]
        
        sns.heatmap(cm_filtered, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names_filtered, 
                   yticklabels=class_names_filtered)
        plt.title(f'Confusion Matrix (Top {max_classes_plot} Classes)')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        
        # Class Distribution
        plt.subplot(2, 3, 3)
        class_counts = np.bincount(y_test)
        top_class_indices = np.argsort(class_counts)[-15:]
        top_class_counts = class_counts[top_class_indices]
        top_class_names = [class_names_clean[i] for i in top_class_indices]
        
        plt.bar(range(len(top_class_names)), top_class_counts)
        plt.xticks(range(len(top_class_names)), top_class_names, rotation=45)
        plt.ylabel('Number of Samples')
        plt.title('Class Distribution (Top 15)')
        
        # Prediction Confidence Distribution
        plt.subplot(2, 3, 4)
        max_probs = np.max(y_pred_proba, axis=1)
        plt.hist(max_probs, bins=50, alpha=0.7, edgecolor='black')
        plt.xlabel('Max Prediction Probability')
        plt.ylabel('Frequency')
        plt.title('Prediction Confidence Distribution')
        
        # Accuracy by Class
        plt.subplot(2, 3, 5)
        class_accuracies = []
        for i in range(len(class_names_clean)):
            mask = y_test == i
            if np.sum(mask) > 0:
                class_acc = accuracy_score(y_test[mask], y_pred[mask])
                class_accuracies.append(class_acc)
            else:
                class_accuracies.append(0)
        
        # Plot top 15 classes by accuracy
        top_acc_indices = np.argsort(class_accuracies)[-15:]
        top_acc_values = [class_accuracies[i] for i in top_acc_indices]
        top_acc_names = [class_names_clean[i] for i in top_acc_indices]
        
        plt.bar(range(len(top_acc_names)), top_acc_values)
        plt.xticks(range(len(top_acc_names)), top_acc_names, rotation=45)
        plt.ylabel('Accuracy')
        plt.title('Accuracy by Class (Top 15)')
        plt.ylim(0, 1)
        
        # Error Analysis
        plt.subplot(2, 3, 6)
        errors = (y_test != y_pred).astype(int)
        error_rate = np.mean(errors)
        correct_rate = 1 - error_rate
        
        plt.pie([correct_rate, error_rate], labels=['Correct', 'Error'], 
               autopct='%1.1f%%', startangle=90)
        plt.title(f'Overall Accuracy: {correct_rate:.3f}')
        
        plt.tight_layout()
        
        if save_plots:
            plot_file = self.model_dir / "optimized_multiclass_results.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            logger.info(f"Plots saved to {plot_file}")
        
        plt.show()

def main():
    parser = argparse.ArgumentParser(description='Train optimized multiclass malware classifier')
    parser.add_argument('--min_family_samples', type=int, default=15,
                       help='Minimum samples per family to include')
    parser.add_argument('--target_samples_per_class', type=int, default=100,
                       help='Target samples per class for balancing')
    parser.add_argument('--use_cv', action='store_true', default=True,
                       help='Use cross-validation for training')
    parser.add_argument('--data_dir', type=str, default='data/processed',
                       help='Directory containing processed data')
    parser.add_argument('--model_dir', type=str, default='models_multiclass_optimized',
                       help='Directory to save trained model')
    
    args = parser.parse_args()
    
    # Initialize optimized classifier
    classifier = OptimizedMulticlassMalwareClassifier(args.data_dir, args.model_dir)
    
    start_time = time.time()
    
    try:
        # Load and balance data
        X, y_families = classifier.load_processed_data(
            args.min_family_samples, 
            args.target_samples_per_class
        )
        
        # Prepare data
        X_train, X_test, y_train, y_test = classifier.prepare_data_optimized(X, y_families)
        
        # Train optimized model
        classifier.train_optimized_model(X_train, y_train, args.use_cv)
        
        # Evaluate model
        evaluation_results = classifier.evaluate_model(X_test, y_test)
        
        # Save model
        classifier.save_model(evaluation_results)
        
        # Create plots
        classifier.plot_results(X_test, y_test)
        
        # Print summary
        duration = time.time() - start_time
        logger.info(f"\n=== OPTIMIZED MULTICLASS TRAINING SUMMARY ===")
        logger.info(f"Total malware samples: {len(X):,}")
        logger.info(f"Training samples: {len(X_train):,}")
        logger.info(f"Test samples: {len(X_test):,}")
        logger.info(f"Number of classes: {len(classifier.label_encoder.classes_)}")
        logger.info(f"Features after selection: {X_train.shape[1]}")
        logger.info(f"Accuracy: {evaluation_results['accuracy']:.4f}")
        logger.info(f"F1-Score (Macro): {evaluation_results['f1_macro']:.4f}")
        logger.info(f"F1-Score (Weighted): {evaluation_results['f1_weighted']:.4f}")
        logger.info(f"Training time: {duration/60:.2f} minutes")
        logger.info(f"Model saved to: {args.model_dir}")
        
        # Check if target accuracy achieved
        if evaluation_results['accuracy'] >= 0.85:
            logger.info("🎉 TARGET ACCURACY OF 85% ACHIEVED! 🎉")
        else:
            logger.info(f"Target accuracy not yet achieved. Current: {evaluation_results['accuracy']:.4f}")
            logger.info("Consider adjusting parameters or using more data.")
        
    except Exception as e:
        logger.error(f"Error during training: {e}")
        raise

if __name__ == "__main__":
    main()
