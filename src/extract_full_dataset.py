# extract_full_dataset.py
"""
Script tối ưu để trích xuất toàn bộ features từ dataset EMBER2024
"""
import argparse
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
import pickle
import time
from tqdm import tqdm
import os
import gc
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

from data_processor import EMBERDataProcessor

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def process_single_file(args):
    """Xử lý một file JSONL"""
    file_path, max_samples, processor = args
    
    try:
        features = []
        binary_labels = []
        family_labels = []
        metadata = []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f):
                if max_samples and len(features) >= max_samples:
                    break
                    
                try:
                    sample = json.loads(line.strip())
                    
                    if 'label' not in sample:
                        continue
                    
                    # Extract features
                    feature_vector = processor.extract_features(sample)
                    
                    features.append(feature_vector)
                    binary_labels.append(sample['label'])
                    family_labels.append(sample.get('family', 'unknown'))
                    
                    # Metadata
                    metadata.append({
                        'sha256': sample.get('sha256', ''),
                        'file_type': sample.get('file_type', ''),
                        'file_name': file_path.name,
                        'line_number': line_num + 1
                    })
                    
                except Exception as e:
                    continue
        
        return {
            'file_name': file_path.name,
            'features': np.array(features, dtype=np.float32),
            'binary_labels': np.array(binary_labels, dtype=np.int32),
            'family_labels': np.array(family_labels, dtype=object),
            'metadata': metadata,
            'samples_count': len(features)
        }
        
    except Exception as e:
        logger.error(f"Error processing {file_path}: {e}")
        return None

class FullDatasetExtractor:
    """Trích xuất toàn bộ dataset EMBER2024"""
    
    def __init__(self, data_dir: str = "data/EMBER2024", output_dir: str = "data/processed_full"):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.processor = EMBERDataProcessor(data_dir)
        
        # Create output directories
        self.output_dir.mkdir(exist_ok=True)
        (self.output_dir / "batches").mkdir(exist_ok=True)
        
    def extract_full_dataset(self, max_samples_per_file: int = None, 
                           batch_size: int = 100000, 
                           num_workers: int = None,
                           save_interval: int = 50000):
        """Trích xuất toàn bộ dataset"""
        
        if num_workers is None:
            num_workers = min(mp.cpu_count(), 8)  # Limit to 8 workers max
        
        logger.info(f"Starting full dataset extraction...")
        logger.info(f"Data directory: {self.data_dir}")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Max samples per file: {max_samples_per_file}")
        logger.info(f"Batch size: {batch_size}")
        logger.info(f"Number of workers: {num_workers}")
        
        # Get all JSONL files
        jsonl_files = list(self.data_dir.glob("*.jsonl"))
        logger.info(f"Found {len(jsonl_files)} JSONL files")
        
        # Estimate total samples
        total_estimated = len(jsonl_files) * (max_samples_per_file or 100000)
        logger.info(f"Estimated total samples: {total_estimated:,}")
        
        # Prepare arguments for multiprocessing
        process_args = [(file_path, max_samples_per_file, self.processor) for file_path in jsonl_files]
        
        # Storage for results
        all_features = []
        all_binary_labels = []
        all_family_labels = []
        all_metadata = []
        
        total_samples = 0
        batch_count = 0
        start_time = time.time()
        
        # Process files in parallel
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            # Submit all jobs
            future_to_file = {executor.submit(process_single_file, args): args[0] for args in process_args}
            
            # Process completed jobs
            for future in tqdm(as_completed(future_to_file), total=len(jsonl_files), desc="Processing files"):
                file_path = future_to_file[future]
                
                try:
                    result = future.result()
                    
                    if result is None:
                        continue
                    
                    logger.info(f"Completed {result['file_name']}: {result['samples_count']} samples")
                    
                    # Add to storage
                    all_features.append(result['features'])
                    all_binary_labels.append(result['binary_labels'])
                    all_family_labels.append(result['family_labels'])
                    all_metadata.extend(result['metadata'])
                    
                    total_samples += result['samples_count']
                    
                    # Save batch if needed
                    if total_samples >= save_interval:
                        self._save_batch(
                            all_features, all_binary_labels, 
                            all_family_labels, all_metadata, 
                            batch_count, total_samples
                        )
                        
                        # Clear memory
                        all_features = []
                        all_binary_labels = []
                        all_family_labels = []
                        all_metadata = []
                        batch_count += 1
                        
                        # Force garbage collection
                        gc.collect()
                        
                        logger.info(f"Saved batch {batch_count}, total samples so far: {total_samples:,}")
                
                except Exception as e:
                    logger.error(f"Error processing {file_path}: {e}")
                    continue
        
        # Save remaining data
        if all_features:
            self._save_batch(
                all_features, all_binary_labels, 
                all_family_labels, all_metadata, 
                batch_count, total_samples
            )
            batch_count += 1
        
        # Save final summary
        self._save_summary(total_samples, batch_count, start_time)
        
        logger.info(f"Full dataset extraction completed!")
        logger.info(f"Total samples: {total_samples:,}")
        logger.info(f"Total batches: {batch_count}")
        logger.info(f"Time: {(time.time() - start_time)/3600:.2f} hours")
        
        return total_samples, batch_count
    
    def _save_batch(self, features_list, binary_labels_list, family_labels_list, metadata_list, batch_num, total_samples):
        """Lưu batch dữ liệu"""
        logger.info(f"Saving batch {batch_num} with {sum(len(f) for f in features_list)} samples...")
        
        # Combine all arrays
        features_array = np.vstack(features_list)
        binary_labels_array = np.concatenate(binary_labels_list)
        family_labels_array = np.concatenate(family_labels_list)
        
        # Save as compressed NPZ
        batch_file = self.output_dir / "batches" / f"batch_{batch_num:03d}.npz"
        np.savez_compressed(
            batch_file,
            features=features_array,
            binary_labels=binary_labels_array,
            family_labels=family_labels_array
        )
        
        # Save metadata
        metadata_df = pd.DataFrame(metadata_list)
        metadata_file = self.output_dir / "batches" / f"metadata_{batch_num:03d}.csv"
        metadata_df.to_csv(metadata_file, index=False)
        
        logger.info(f"Batch {batch_num} saved: {batch_file}")
    
    def _save_summary(self, total_samples, num_batches, start_time):
        """Lưu thông tin tổng kết"""
        end_time = time.time()
        duration = end_time - start_time
        
        summary = {
            'total_samples': total_samples,
            'num_batches': num_batches,
            'extraction_time_seconds': duration,
            'extraction_time_hours': duration / 3600,
            'samples_per_second': total_samples / duration,
            'feature_dimensions': len(self.processor.feature_names),
            'feature_names': self.processor.feature_names,
            'output_directory': str(self.output_dir)
        }
        
        # Save summary
        with open(self.output_dir / "extraction_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        # Save processor
        self.processor.save_processor(str(self.output_dir / "data_processor.pkl"))
        
        logger.info(f"Summary saved to {self.output_dir / 'extraction_summary.json'}")
    
    def combine_all_batches(self):
        """Kết hợp tất cả batches thành file lớn (tùy chọn)"""
        logger.info("Combining all batches...")
        
        batch_files = sorted((self.output_dir / "batches").glob("batch_*.npz"))
        
        if not batch_files:
            logger.error("No batch files found!")
            return
        
        logger.info(f"Found {len(batch_files)} batches to combine")
        
        # Load and combine batches
        all_features = []
        all_binary_labels = []
        all_family_labels = []
        
        for i, batch_file in enumerate(tqdm(batch_files, desc="Loading batches")):
            data = np.load(batch_file, allow_pickle=True)
            
            all_features.append(data['features'])
            all_binary_labels.append(data['binary_labels'])
            all_family_labels.append(data['family_labels'])
            
            # Clear memory periodically
            if i % 10 == 0:
                gc.collect()
        
        # Combine arrays
        logger.info("Combining arrays...")
        combined_features = np.vstack(all_features)
        combined_binary_labels = np.concatenate(all_binary_labels)
        combined_family_labels = np.concatenate(all_family_labels)
        
        # Save combined data
        logger.info("Saving combined data...")
        np.savez_compressed(
            self.output_dir / "features_full.npz",
            features=combined_features,
            binary_labels=combined_binary_labels,
            family_labels=combined_family_labels,
            feature_names=self.processor.feature_names
        )
        
        logger.info(f"Combined data saved:")
        logger.info(f"  - Features shape: {combined_features.shape}")
        logger.info(f"  - Binary labels shape: {combined_binary_labels.shape}")
        logger.info(f"  - Family labels shape: {combined_family_labels.shape}")
        logger.info(f"  - File size: {(self.output_dir / 'features_full.npz').stat().st_size / (1024**3):.2f} GB")

def main():
    parser = argparse.ArgumentParser(description='Extract features from full EMBER2024 dataset')
    parser.add_argument('--data_dir', type=str, default='data/EMBER2024',
                       help='Directory containing EMBER2024 data')
    parser.add_argument('--output_dir', type=str, default='data/processed_full',
                       help='Output directory for extracted features')
    parser.add_argument('--max_samples_per_file', type=int, default=None,
                       help='Maximum samples per file (None for all)')
    parser.add_argument('--batch_size', type=int, default=100000,
                       help='Batch size for processing')
    parser.add_argument('--num_workers', type=int, default=None,
                       help='Number of parallel workers')
    parser.add_argument('--save_interval', type=int, default=50000,
                       help='Save interval (number of samples)')
    parser.add_argument('--combine_only', action='store_true',
                       help='Only combine existing batches')
    
    args = parser.parse_args()
    
    # Initialize extractor
    extractor = FullDatasetExtractor(args.data_dir, args.output_dir)
    
    if args.combine_only:
        # Only combine existing batches
        extractor.combine_all_batches()
    else:
        # Extract features
        total_samples, num_batches = extractor.extract_full_dataset(
            args.max_samples_per_file,
            args.batch_size,
            args.num_workers,
            args.save_interval
        )
        
        # Ask if user wants to combine
        response = input(f"\nExtraction completed! {total_samples:,} samples in {num_batches} batches.")
        response = input("Do you want to combine all batches into single files? (y/n): ")
        if response.lower() == 'y':
            extractor.combine_all_batches()

if __name__ == "__main__":
    main()
