# predict.py
"""
Script để dự đoán malware từ file mới
"""
import argparse
import json
import logging
import pickle
import numpy as np
from pathlib import Path
import joblib

from data_processor import EMBERDataProcessor
from malware_detector import MalwareDetector

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MalwarePredictor:
    """Class để dự đoán malware từ dữ liệu mới"""
    
    def __init__(self, model_path: str = "models/"):
        self.model_path = Path(model_path)
        self.processor = EMBERDataProcessor()
        self.detector = MalwareDetector()
        
        # Load trained models
        self.load_models()
    
    def load_models(self):
        """Load trained models và processor"""
        try:
            # Load processor
            processor_file = self.model_path / "data_processor.pkl"
            if processor_file.exists():
                self.processor.load_processor(str(processor_file))
                logger.info("Data processor loaded successfully")
            else:
                logger.warning("Data processor not found. Using default processor.")
            
            # Load detector models
            self.detector.load_models(str(self.model_path))
            logger.info("Models loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise
    
    def predict_from_jsonl(self, jsonl_file: str) -> dict:
        """Dự đoán từ file JSONL"""
        results = []
        
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f):
                try:
                    sample = json.loads(line.strip())
                    
                    # Extract features
                    features = self.processor.extract_features(sample)
                    features = features.reshape(1, -1)
                    
                    # Scale features
                    features_scaled = self.processor.scaler.transform(features)
                    
                    # Predict
                    binary_pred, binary_proba, multiclass_pred, multiclass_proba = self.detector.predict(features_scaled)
                    
                    # Get family name if multiclass prediction available
                    family_name = "unknown"
                    if multiclass_pred is not None and hasattr(self.processor.label_encoder, 'classes_'):
                        family_name = self.processor.label_encoder.classes_[multiclass_pred[0]]
                    
                    result = {
                        'line_number': line_num + 1,
                        'sha256': sample.get('sha256', 'unknown'),
                        'file_type': sample.get('file_type', 'unknown'),
                        'true_label': sample.get('label', 'unknown'),
                        'predicted_binary': int(binary_pred[0]),
                        'binary_confidence': float(binary_proba[0]),
                        'predicted_family': family_name,
                        'is_malware': binary_pred[0] == 1
                    }
                    
                    results.append(result)
                    
                except json.JSONDecodeError:
                    logger.warning(f"JSON decode error at line {line_num + 1}")
                    continue
                except Exception as e:
                    logger.warning(f"Error processing line {line_num + 1}: {e}")
                    continue
        
        return {
            'total_samples': len(results),
            'malware_detected': sum(1 for r in results if r['is_malware']),
            'benign_detected': sum(1 for r in results if not r['is_malware']),
            'results': results
        }
    
    def predict_from_features(self, features: np.ndarray) -> dict:
        """Dự đoán từ features array"""
        # Ensure features is 2D
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        # Scale features
        features_scaled = self.processor.scaler.transform(features)
        
        # Predict
        binary_pred, binary_proba, multiclass_pred, multiclass_proba = self.detector.predict(features_scaled)
        
        # Get family name if multiclass prediction available
        family_name = "unknown"
        if multiclass_pred is not None and hasattr(self.processor.label_encoder, 'classes_'):
            family_name = self.processor.label_encoder.classes_[multiclass_pred[0]]
        
        return {
            'predicted_binary': int(binary_pred[0]),
            'binary_confidence': float(binary_proba[0]),
            'predicted_family': family_name,
            'is_malware': binary_pred[0] == 1
        }
    
    def batch_predict(self, input_file: str, output_file: str = None):
        """Dự đoán hàng loạt và lưu kết quả"""
        logger.info(f"Processing file: {input_file}")
        
        results = self.predict_from_jsonl(input_file)
        
        # Print summary
        print(f"\n=== PREDICTION RESULTS ===")
        print(f"Total samples: {results['total_samples']}")
        print(f"Malware detected: {results['malware_detected']}")
        print(f"Benign detected: {results['benign_detected']}")
        print(f"Malware rate: {results['malware_detected']/results['total_samples']*100:.2f}%")
        
        # Save detailed results
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            logger.info(f"Results saved to: {output_file}")
        
        return results

def main():
    parser = argparse.ArgumentParser(description='Predict malware from EMBER data')
    parser.add_argument('--input', type=str, required=True,
                       help='Input JSONL file to predict')
    parser.add_argument('--output', type=str, default=None,
                       help='Output file to save results (JSON format)')
    parser.add_argument('--model_path', type=str, default='models/',
                       help='Path to trained models')
    parser.add_argument('--verbose', action='store_true',
                       help='Show detailed results')
    
    args = parser.parse_args()
    
    try:
        # Initialize predictor
        predictor = MalwarePredictor(model_path=args.model_path)
        
        # Make predictions
        results = predictor.batch_predict(args.input, args.output)
        
        # Show detailed results if verbose
        if args.verbose:
            print(f"\n=== DETAILED RESULTS ===")
            for result in results['results'][:10]:  # Show first 10 results
                print(f"Line {result['line_number']}: {result['sha256'][:16]}... "
                      f"Type: {result['file_type']} "
                      f"Predicted: {'MALWARE' if result['is_malware'] else 'BENIGN'} "
                      f"(Confidence: {result['binary_confidence']:.3f}) "
                      f"Family: {result['predicted_family']}")
            
            if len(results['results']) > 10:
                print(f"... and {len(results['results']) - 10} more results")
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise

if __name__ == "__main__":
    main()
