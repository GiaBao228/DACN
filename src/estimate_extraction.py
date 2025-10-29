# estimate_extraction.py
"""
Script để ước tính thời gian và tài nguyên cần thiết cho việc trích xuất toàn bộ dataset
"""
import argparse
import json
import logging
import time
from pathlib import Path
import psutil
import os

from data_processor import EMBERDataProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def estimate_extraction_time(data_dir: str = "data/EMBER2024", 
                           sample_files: int = 3, 
                           sample_size: int = 1000):
    """Ước tính thời gian trích xuất dựa trên sample nhỏ"""
    
    logger.info(f"Estimating extraction time...")
    logger.info(f"Testing with {sample_files} files, {sample_size} samples each")
    
    # Initialize processor
    processor = EMBERDataProcessor(data_dir)
    
    # Get sample files
    jsonl_files = list(Path(data_dir).glob("*.jsonl"))[:sample_files]
    total_files = len(list(Path(data_dir).glob("*.jsonl")))
    
    logger.info(f"Total files in dataset: {total_files}")
    logger.info(f"Sample files: {[f.name for f in jsonl_files]}")
    
    # Test extraction speed
    start_time = time.time()
    total_samples = 0
    
    for file_path in jsonl_files:
        logger.info(f"Testing {file_path.name}...")
        
        file_samples = 0
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f):
                if file_samples >= sample_size:
                    break
                    
                try:
                    sample = json.loads(line.strip())
                    if 'label' not in sample:
                        continue
                    
                    # Extract features (this is the time-consuming part)
                    features = processor.extract_features(sample)
                    file_samples += 1
                    total_samples += 1
                    
                except Exception:
                    continue
    
    end_time = time.time()
    duration = end_time - start_time
    
    # Calculate estimates
    samples_per_second = total_samples / duration
    seconds_per_sample = duration / total_samples
    
    # Estimate for full dataset
    estimated_total_samples = total_files * (sample_size * 2)  # Rough estimate
    estimated_time_seconds = estimated_total_samples * seconds_per_sample
    estimated_time_hours = estimated_time_seconds / 3600
    estimated_time_days = estimated_time_hours / 24
    
    # Memory estimation
    feature_size_bytes = len(processor.extract_features({'label': 0})) * 4  # float32 = 4 bytes
    estimated_memory_gb = (estimated_total_samples * feature_size_bytes) / (1024**3)
    
    # Disk space estimation
    estimated_disk_gb = estimated_memory_gb * 1.5  # With compression and metadata
    
    # System info
    system_info = {
        'cpu_count': os.cpu_count(),
        'memory_gb': psutil.virtual_memory().total / (1024**3),
        'available_memory_gb': psutil.virtual_memory().available / (1024**3),
        'disk_free_gb': psutil.disk_usage('.').free / (1024**3)
    }
    
    # Results
    results = {
        'test_results': {
            'sample_files': sample_files,
            'sample_size_per_file': sample_size,
            'total_test_samples': total_samples,
            'test_duration_seconds': duration,
            'samples_per_second': samples_per_second,
            'seconds_per_sample': seconds_per_sample
        },
        'estimates': {
            'total_files': total_files,
            'estimated_total_samples': estimated_total_samples,
            'estimated_time_seconds': estimated_time_seconds,
            'estimated_time_hours': estimated_time_hours,
            'estimated_time_days': estimated_time_days,
            'estimated_memory_gb': estimated_memory_gb,
            'estimated_disk_gb': estimated_disk_gb
        },
        'system_info': system_info,
        'recommendations': []
    }
    
    # Generate recommendations
    if estimated_time_hours > 24:
        results['recommendations'].append("⚠️ Extraction will take more than 24 hours. Consider using a powerful machine or cloud computing.")
    
    if estimated_memory_gb > system_info['available_memory_gb']:
        results['recommendations'].append("⚠️ Estimated memory usage exceeds available RAM. Consider using batch processing.")
    
    if estimated_disk_gb > system_info['disk_free_gb']:
        results['recommendations'].append("⚠️ Estimated disk usage exceeds available space. Free up disk space or use external storage.")
    
    if estimated_time_hours > 12:
        results['recommendations'].append("💡 Consider running extraction overnight or during off-hours.")
    
    if system_info['cpu_count'] < 4:
        results['recommendations'].append("💡 Consider using a machine with more CPU cores for faster processing.")
    
    results['recommendations'].append("✅ Use multiprocessing to speed up extraction.")
    results['recommendations'].append("✅ Save batches periodically to avoid data loss.")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Estimate extraction time and resources')
    parser.add_argument('--data_dir', type=str, default='data/EMBER2024',
                       help='Directory containing EMBER2024 data')
    parser.add_argument('--sample_files', type=int, default=3,
                       help='Number of files to test with')
    parser.add_argument('--sample_size', type=int, default=1000,
                       help='Number of samples per file to test')
    parser.add_argument('--output_file', type=str, default='extraction_estimate.json',
                       help='Output file for estimates')
    
    args = parser.parse_args()
    
    # Run estimation
    results = estimate_extraction_time(args.data_dir, args.sample_files, args.sample_size)
    
    # Print results
    print("\n" + "="*60)
    print("EXTRACTION TIME AND RESOURCE ESTIMATION")
    print("="*60)
    
    print(f"\n📊 TEST RESULTS:")
    print(f"  Sample files tested: {results['test_results']['sample_files']}")
    print(f"  Sample size per file: {results['test_results']['sample_size_per_file']:,}")
    print(f"  Total test samples: {results['test_results']['total_test_samples']:,}")
    print(f"  Test duration: {results['test_results']['test_duration_seconds']:.2f} seconds")
    print(f"  Processing speed: {results['test_results']['samples_per_second']:.0f} samples/second")
    
    print(f"\n🔮 ESTIMATES FOR FULL DATASET:")
    print(f"  Total files: {results['estimates']['total_files']:,}")
    print(f"  Estimated total samples: {results['estimates']['estimated_total_samples']:,}")
    print(f"  Estimated time: {results['estimates']['estimated_time_hours']:.2f} hours ({results['estimates']['estimated_time_days']:.2f} days)")
    print(f"  Estimated memory usage: {results['estimates']['estimated_memory_gb']:.2f} GB")
    print(f"  Estimated disk usage: {results['estimates']['estimated_disk_gb']:.2f} GB")
    
    print(f"\n💻 SYSTEM INFO:")
    print(f"  CPU cores: {results['system_info']['cpu_count']}")
    print(f"  Total memory: {results['system_info']['memory_gb']:.2f} GB")
    print(f"  Available memory: {results['system_info']['available_memory_gb']:.2f} GB")
    print(f"  Available disk space: {results['system_info']['disk_free_gb']:.2f} GB")
    
    print(f"\n💡 RECOMMENDATIONS:")
    for i, rec in enumerate(results['recommendations'], 1):
        print(f"  {i}. {rec}")
    
    # Save results
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n📄 Detailed results saved to: {args.output_file}")
    
    # Ask user if they want to proceed
    print(f"\n❓ Do you want to proceed with full extraction?")
    print(f"   This will take approximately {results['estimates']['estimated_time_hours']:.1f} hours")
    
    response = input("   Type 'yes' to continue, or 'no' to cancel: ")
    
    if response.lower() == 'yes':
        print(f"\n🚀 Starting full extraction...")
        print(f"   Use: python src/extract_full_dataset.py")
    else:
        print(f"\n✅ Extraction cancelled. You can run it later when ready.")

if __name__ == "__main__":
    main()
