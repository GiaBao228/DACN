# train_models.py
"""
Script chính để train các models phát hiện malware
"""
import argparse
import logging
import os
from pathlib import Path
import numpy as np

from data_processor import EMBERDataProcessor
from malware_detector import MalwareDetector

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description='Train malware detection models')
    parser.add_argument('--data_dir', type=str, default='data/EMBER2024',
                       help='Directory containing EMBER2024 data')
    parser.add_argument('--max_files', type=int, default=None,
                       help='Maximum number of files to process (for testing)')
    parser.add_argument('--max_samples_per_file', type=int, default=None,
                       help='Maximum samples per file (for testing)')
    parser.add_argument('--test_size', type=float, default=0.2,
                       help='Test set size ratio')
    parser.add_argument('--random_state', type=int, default=42,
                       help='Random state for reproducibility')
    parser.add_argument('--output_dir', type=str, default='outputs',
                       help='Output directory for models and reports')
    
    args = parser.parse_args()
    
    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(f"{args.output_dir}/reports", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("models/binary", exist_ok=True)
    os.makedirs("models/multiclass", exist_ok=True)
    
    logger.info("Starting malware detection model training...")
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Max files: {args.max_files}")
    logger.info(f"Max samples per file: {args.max_samples_per_file}")
    
    try:
        # Step 1: Load and process data
        logger.info("Step 1: Loading and processing data...")
        processor = EMBERDataProcessor(data_dir=args.data_dir)
        
        X, y_binary, y_families = processor.load_data(
            max_files=args.max_files,
            max_samples_per_file=args.max_samples_per_file
        )
        
        logger.info(f"Data loaded successfully:")
        logger.info(f"  - Features shape: {X.shape}")
        logger.info(f"  - Binary labels shape: {y_binary.shape}")
        logger.info(f"  - Family labels shape: {y_families.shape}")
        logger.info(f"  - Binary class distribution: {np.bincount(y_binary)}")
        # Filter out None values for family count
        valid_families = [f for f in y_families if f is not None]
        logger.info(f"  - Number of unique families: {len(np.unique(valid_families))}")
        
        # Step 2: Prepare data for training
        logger.info("Step 2: Preparing data for training...")
        data = processor.prepare_data(
            X, y_binary, y_families,
            test_size=args.test_size,
            random_state=args.random_state
        )
        
        logger.info(f"Data prepared:")
        logger.info(f"  - Training set shape: {data['X_train'].shape}")
        logger.info(f"  - Test set shape: {data['X_test'].shape}")
        logger.info(f"  - Number of features: {len(data['feature_names'])}")
        
        # Step 3: Train models
        logger.info("Step 3: Training models...")
        detector = MalwareDetector()
        
        # Train binary classifier
        logger.info("Training binary classifier...")
        binary_results = detector.train_binary_classifier(
            data['X_train'], data['y_binary_train'],
            data['X_test'], data['y_binary_test']
        )
        
        # Train multiclass classifier
        logger.info("Training multiclass classifier...")
        multiclass_results = detector.train_multiclass_classifier(
            data['X_train'], data['y_families_train'],
            data['X_test'], data['y_families_test'],
            data['family_names']
        )
        
        # Step 4: Evaluate models
        logger.info("Step 4: Evaluating models...")
        evaluation_results = detector.evaluate_models(
            data['X_test'], data['y_binary_test'],
            data['y_families_test'], data['family_names']
        )
        
        # Step 5: Save results
        logger.info("Step 5: Saving models and results...")
        
        # Save processor
        processor.save_processor("models/data_processor.pkl")
        
        # Save models
        detector.save_models()
        
        # Save evaluation results
        import pickle
        with open(f"{args.output_dir}/evaluation_results.pkl", 'wb') as f:
            pickle.dump(evaluation_results, f)
        
        # Step 6: Generate reports
        logger.info("Step 6: Generating reports...")
        
        # Print summary results
        print("\n" + "="*60)
        print("MALWARE DETECTION MODEL TRAINING RESULTS")
        print("="*60)
        
        print("\n=== BINARY CLASSIFICATION RESULTS ===")
        if 'binary' in evaluation_results:
            binary_results = evaluation_results['binary']
            print(f"Accuracy: {binary_results['accuracy']:.4f}")
            print(f"AUC Score: {binary_results['auc_score']:.4f}")
            print("\nClassification Report:")
            print(binary_results['classification_report'])
        
        print("\n=== MULTICLASS CLASSIFICATION RESULTS ===")
        if 'multiclass' in evaluation_results:
            multiclass_results = evaluation_results['multiclass']
            print(f"Accuracy: {multiclass_results['accuracy']:.4f}")
            print("\nClassification Report:")
            print(multiclass_results['classification_report'])
        
        # Generate plots
        detector.plot_results(
            data['y_binary_test'], 
            data['y_families_test'], 
            data['family_names'],
            save_path=f"{args.output_dir}/reports"
        )
        
        # Save feature importance (if available)
        if hasattr(detector.best_binary_model, 'feature_importances_'):
            import pandas as pd
            feature_importance = detector.best_binary_model.feature_importances_
            feature_names = data['feature_names']
            
            # Create feature importance DataFrame
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': feature_importance
            }).sort_values('importance', ascending=False)
            
            # Save top features
            importance_df.head(50).to_csv(
                f"{args.output_dir}/top_50_features.csv", 
                index=False
            )
            
            logger.info("Top 50 features saved to outputs/top_50_features.csv")
        
        logger.info("Training completed successfully!")
        logger.info(f"Models saved to: models/")
        logger.info(f"Reports saved to: {args.output_dir}/reports/")
        
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        raise

if __name__ == "__main__":
    main()
