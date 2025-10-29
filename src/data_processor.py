import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import pickle

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EMBERDataProcessor:
    """Xử lý dữ liệu EMBER2024 cho machine learning"""
    
    def __init__(self, data_dir: str = "data/EMBER2024"):
        self.data_dir = Path(data_dir)
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = []
        
    def extract_features(self, sample: Dict) -> np.ndarray:
        """Trích xuất features từ một sample EMBER"""
        features = []
        
        # 1. Byte histogram (256 features)
        histogram = sample.get('histogram', [0] * 256)
        if len(histogram) < 256:
            histogram.extend([0] * (256 - len(histogram)))
        features.extend(histogram[:256])
        
        # 2. Byte entropy (256 features)
        byteentropy = sample.get('byteentropy', [0] * 256)
        if len(byteentropy) < 256:
            byteentropy.extend([0] * (256 - len(byteentropy)))
        features.extend(byteentropy[:256])
        
        # 3. String features
        strings = sample.get('strings', {})
        features.extend([
            strings.get('numstrings', 0),
            strings.get('avlength', 0),
            strings.get('printables', 0),
            strings.get('entropy', 0)
        ])
        
        # 4. General features
        general = sample.get('general', {})
        features.extend([
            general.get('size', 0),
            general.get('entropy', 0),
            general.get('is_pe', 0)
        ])
        
        # 5. Header features
        header = sample.get('header', {})
        coff = header.get('coff', {})
        optional = header.get('optional', {})
        
        features.extend([
            coff.get('number_of_sections', 0),
            coff.get('number_of_symbols', 0),
            optional.get('sizeof_code', 0),
            optional.get('sizeof_initialized_data', 0),
            optional.get('sizeof_uninitialized_data', 0),
            optional.get('address_of_entrypoint', 0),
            optional.get('base_of_code', 0),
            optional.get('image_base', 0),
            optional.get('section_alignment', 0),
            optional.get('file_alignment', 0),
            optional.get('major_operating_system_version', 0),
            optional.get('minor_operating_system_version', 0),
            optional.get('major_image_version', 0),
            optional.get('minor_image_version', 0),
            optional.get('major_subsystem_version', 0),
            optional.get('minor_subsystem_version', 0),
            optional.get('sizeof_headers', 0),
            optional.get('checksum', 0),
            optional.get('number_of_rvas_and_sizes', 0)
        ])
        
        # 6. Section features
        section = sample.get('section', {})
        sections = section.get('sections', [])
        
        num_sections = len(sections)
        total_section_size = sum(s.get('size', 0) for s in sections)
        total_section_entropy = sum(s.get('entropy', 0) for s in sections)
        avg_section_entropy = total_section_entropy / max(num_sections, 1)
        
        features.extend([
            num_sections,
            total_section_size,
            avg_section_entropy
        ])
        
        # 7. Import/Export features
        imports = sample.get('imports', {})
        exports = sample.get('exports', [])
        features.extend([
            len(imports),
            len(exports),
            sum(len(funcs) for funcs in imports.values())
        ])
        
        # 8. String counts features
        string_counts = strings.get('string_counts', {})
        suspicious_strings = [
            'password', 'keyboard', 'clipboard', 'crypt', 'encode', 'decode',
            'connect', 'download', 'upload', 'http://', 'https://', 'ftp',
            'process', 'thread', 'mutex', 'service', 'registry', 'file',
            'directory', 'delete', 'create', 'write', 'read', 'execute'
        ]
        for s in suspicious_strings:
            features.append(string_counts.get(s, 0))
        
        # 9. File type encoding
        file_type = sample.get('file_type', '')
        file_type_encoded = 1 if file_type == 'Dot_Net' else 0
        features.append(file_type_encoded)
        
        return np.array(features, dtype=np.float32)
    
    def load_data(self, max_files: Optional[int] = None, max_samples_per_file: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load và xử lý dữ liệu từ các file JSONL"""
        all_features = []
        all_labels = []
        all_families = []
        
        jsonl_files = list(self.data_dir.glob("*.jsonl"))
        if max_files:
            jsonl_files = jsonl_files[:max_files]
        
        logger.info(f"Processing {len(jsonl_files)} files...")
        
        for i, file_path in enumerate(jsonl_files):
            logger.info(f"Processing file {i+1}/{len(jsonl_files)}: {file_path.name}")
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    samples_processed = 0
                    for line_num, line in enumerate(f):
                        if max_samples_per_file and samples_processed >= max_samples_per_file:
                            break
                        try:
                            sample = json.loads(line.strip())
                            if 'label' not in sample:
                                continue
                            features = self.extract_features(sample)
                            all_features.append(features)
                            all_labels.append(sample['label'])
                            all_families.append(sample.get('family', 'unknown'))
                            samples_processed += 1
                        except json.JSONDecodeError:
                            logger.warning(f"JSON decode error in {file_path.name} at line {line_num}")
                            continue
                        except Exception as e:
                            logger.warning(f"Error processing sample in {file_path.name} at line {line_num}: {e}")
                            continue
            except Exception as e:
                logger.error(f"Error reading file {file_path}: {e}")
                continue
        
        logger.info(f"Total samples processed: {len(all_features)}")
        
        X = np.array(all_features)
        y_binary = np.array(all_labels)
        y_families = np.array(all_families)
        
        self.feature_names = self._generate_feature_names()
        return X, y_binary, y_families
    
    def _generate_feature_names(self) -> List[str]:
        """Tạo tên cho các features"""
        names = []
        names.extend([f"histogram_{i}" for i in range(256)])
        names.extend([f"byteentropy_{i}" for i in range(256)])
        names.extend(["numstrings", "avlength", "printables", "string_entropy"])
        names.extend(["size", "entropy", "is_pe"])
        names.extend([
            "number_of_sections", "number_of_symbols", "sizeof_code",
            "sizeof_initialized_data", "sizeof_uninitialized_data",
            "address_of_entrypoint", "base_of_code", "image_base",
            "section_alignment", "file_alignment", "major_os_version",
            "minor_os_version", "major_image_version", "minor_image_version",
            "major_subsystem_version", "minor_subsystem_version",
            "sizeof_headers", "checksum", "number_of_rvas_and_sizes"
        ])
        names.extend(["num_sections", "total_section_size", "avg_section_entropy"])
        names.extend(["num_imports", "num_exports", "total_import_functions"])
        suspicious_strings = [
            'password', 'keyboard', 'clipboard', 'crypt', 'encode', 'decode',
            'connect', 'download', 'upload', 'http://', 'https://', 'ftp',
            'process', 'thread', 'mutex', 'service', 'registry', 'file',
            'directory', 'delete', 'create', 'write', 'read', 'execute'
        ]
        names.extend([f"string_count_{s}" for s in suspicious_strings])
        names.append("is_dotnet")
        return names
    
    def load_binary_dataset(self, max_files: Optional[int] = None, max_samples_per_file: Optional[int] = None):
        """Tải dữ liệu huấn luyện nhị phân (benign vs malware)"""
        logger.info("Loading binary dataset (malware vs benign)...")
        X, y_binary, _ = self.load_data(max_files=max_files, max_samples_per_file=max_samples_per_file)
        if not isinstance(y_binary, np.ndarray):
            y_binary = np.array(y_binary)
        unique_labels = np.unique(y_binary)
        if len(unique_labels) != 2:
            logger.warning(f"Cảnh báo: y_binary có {len(unique_labels)} lớp (dự kiến 2: benign/malware)")
        logger.info(f"✅ Loaded binary dataset: {X.shape[0]} samples, {X.shape[1]} features")
        return X, y_binary

    def prepare_data(self, X: np.ndarray, y_binary: np.ndarray, y_families: np.ndarray, 
                    test_size: float = 0.2, random_state: int = 42) -> Dict:
        """Chuẩn bị dữ liệu cho training"""
        X_train, X_test, y_binary_train, y_binary_test, y_families_train, y_families_test = train_test_split(
            X, y_binary, y_families, test_size=test_size, random_state=random_state, stratify=y_binary
        )
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        y_families_train_clean = [f if f is not None else 'unknown' for f in y_families_train]
        y_families_test_clean = [f if f is not None else 'unknown' for f in y_families_test]
        all_families = list(set(y_families_train_clean + y_families_test_clean))
        self.label_encoder.fit(all_families)
        y_families_train_encoded = self.label_encoder.transform(y_families_train_clean)
        y_families_test_encoded = self.label_encoder.transform(y_families_test_clean)
        return {
            'X_train': X_train_scaled,
            'X_test': X_test_scaled,
            'y_binary_train': y_binary_train,
            'y_binary_test': y_binary_test,
            'y_families_train': y_families_train_encoded,
            'y_families_test': y_families_test_encoded,
            'family_names': self.label_encoder.classes_,
            'feature_names': self.feature_names
        }
    
    def save_processor(self, filepath: str):
        """Lưu processor để sử dụng sau"""
        processor_data = {
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names
        }
        with open(filepath, 'wb') as f:
            pickle.dump(processor_data, f)
        logger.info(f"Processor saved to {filepath}")
    
    def load_processor(self, filepath: str):
        """Load processor đã lưu"""
        with open(filepath, 'rb') as f:
            processor_data = pickle.load(f)
        self.scaler = processor_data['scaler']
        self.label_encoder = processor_data['label_encoder']
        self.feature_names = processor_data['feature_names']
        logger.info(f"Processor loaded from {filepath}")

def main():
    """Test nhanh"""
    processor = EMBERDataProcessor()
    X, y_binary, y_families = processor.load_data(max_files=1, max_samples_per_file=200)
    print(f"Data shape: {X.shape}")
    print(f"Binary labels shape: {y_binary.shape}")
    print(f"Binary class distribution: {np.bincount(y_binary)}")

if __name__ == "__main__":
    main()
