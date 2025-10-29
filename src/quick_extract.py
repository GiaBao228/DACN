# quick_extract.py
"""
Script nhanh để trích xuất features với quy mô nhỏ hơn
"""
import argparse
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
import time
from tqdm import tqdm

from data_processor import EMBERDataProcessor

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def quick_extract_features(data_dir: str = "data/EMBER2024", 
                          output_file: str = "data/processed/features_quick.npz",
                          max_files: int = 10,
                          max_samples_per_file: int = 5000):
    """Trích xuất features nhanh với quy mô nhỏ"""
    
    logger.info(f"Quick feature extraction: max {max_files} files, {max_samples_per_file} samples each")
    
    # Initialize processor
    processor = EMBERDataProcessor(data_dir)
    
    # Get files
    jsonl_files = list(Path(data_dir).glob("*.jsonl"))[:max_files]
    logger.info(f"Processing {len(jsonl_files)} files...")
    
    # Storage
    all_features = []
    all_binary_labels = []
    all_family_labels = []
    all_metadata = []
    
    start_time = time.time()
    total_samples = 0
    
    for file_idx, file_path in enumerate(jsonl_files):
        logger.info(f"Processing {file_idx + 1}/{len(jsonl_files)}: {file_path.name}")
        
        file_samples = 0
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(tqdm(f, desc=file_path.name)):
                if file_samples >= max_samples_per_file:
                    break
                    
                try:
                    sample = json.loads(line.strip())
                    
                    if 'label' not in sample:
                        continue
                    
                    # Extract features
                    features = processor.extract_features(sample)
                    
                    # Store
                    all_features.append(features)
                    all_binary_labels.append(sample['label'])
                    all_family_labels.append(sample.get('family', 'unknown'))
                    
                    # Metadata
                    metadata = {
                        'sha256': sample.get('sha256', ''),
                        'file_type': sample.get('file_type', ''),
                        'file_name': file_path.name
                    }
                    all_metadata.append(metadata)
                    
                    file_samples += 1
                    total_samples += 1
                    
                except Exception as e:
                    continue
        
        logger.info(f"Processed {file_samples} samples from {file_path.name}")
    
    # Convert to arrays
    logger.info("Converting to arrays...")
    features_array = np.array(all_features, dtype=np.float32)
    binary_labels_array = np.array(all_binary_labels, dtype=np.int32)
    family_labels_array = np.array(all_family_labels, dtype=object)
    
    # Create output directory
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    
    # Save as NPZ (compressed)
    logger.info(f"Saving to {output_file}...")
    np.savez_compressed(
        output_file,
        features=features_array,
        binary_labels=binary_labels_array,
        family_labels=family_labels_array,
        feature_names=processor.feature_names
    )
    
    # Save metadata as CSV
    metadata_df = pd.DataFrame(all_metadata)
    metadata_file = output_file.replace('.npz', '_metadata.csv')
    metadata_df.to_csv(metadata_file, index=False)
    
    # Save summary
    duration = time.time() - start_time
    summary = {
        'total_samples': total_samples,
        'num_files_processed': len(jsonl_files),
        'extraction_time_seconds': duration,
        'extraction_time_minutes': duration / 60,
        'samples_per_second': total_samples / duration,
        'feature_dimensions': len(processor.feature_names),
        'binary_class_distribution': np.bincount(binary_labels_array).tolist(),
        'unique_families': len(np.unique([f for f in family_labels_array if f is not None]))
    }
    
    summary_file = output_file.replace('.npz', '_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Quick extraction completed!")
    logger.info(f"Total samples: {total_samples}")
    logger.info(f"Time: {duration/60:.2f} minutes")
    logger.info(f"Speed: {total_samples/duration:.0f} samples/second")
    logger.info(f"Files saved:")
    logger.info(f"  - Features: {output_file}")
    logger.info(f"  - Metadata: {metadata_file}")
    logger.info(f"  - Summary: {summary_file}")
    
    return summary

def main():
    parser = argparse.ArgumentParser(description='Quick feature extraction')
    parser.add_argument('--data_dir', type=str, default='data/EMBER2024',
                       help='Directory containing EMBER2024 data')
    parser.add_argument('--output_file', type=str, default='data/processed/features_quick.npz',
                       help='Output file for features')
    parser.add_argument('--max_files', type=int, default=10,
                       help='Maximum number of files to process')
    parser.add_argument('--max_samples_per_file', type=int, default=5000,
                       help='Maximum samples per file')
    
    args = parser.parse_args()
    
    summary = quick_extract_features(
        args.data_dir, 
        args.output_file,
        args.max_files,
        args.max_samples_per_file
    )
    
    print(f"\n=== EXTRACTION SUMMARY ===")
    print(f"Total samples: {summary['total_samples']}")
    print(f"Files processed: {summary['num_files_processed']}")
    print(f"Time: {summary['extraction_time_minutes']:.2f} minutes")
    print(f"Speed: {summary['samples_per_second']:.0f} samples/second")
    print(f"Features: {summary['feature_dimensions']}")
    print(f"Binary classes: {summary['binary_class_distribution']}")
    print(f"Unique families: {summary['unique_families']}")

if __name__ == "__main__":
    main()
