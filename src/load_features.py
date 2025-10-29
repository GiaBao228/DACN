"""
Script để load và sử dụng toàn bộ features đã trích xuất (.npz hoặc nhiều batch .npy)
"""
import numpy as np
import pandas as pd
import json
from pathlib import Path
import logging
from tqdm import tqdm

from data_processor import EMBERDataProcessor
from malware_detector import MalwareDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureLoader:
    """Load và sử dụng features đã trích xuất"""

    def __init__(self, features_file: str):
        self.features_file = Path(features_file)
        self.data = None
        self.processor = EMBERDataProcessor()

    def load_features(self):
        """Load features từ file NPZ hoặc từ nhiều batch .npy"""
        logger.info(f"Loading features from {self.features_file}")

        if self.features_file.exists() and self.features_file.suffix == ".npz":
            # ✅ Trường hợp có file .npz
            data = np.load(self.features_file, allow_pickle=True)
            self.data = {
                "features": data["features"],
                "binary_labels": data["binary_labels"],
                "family_labels": data["family_labels"],
                "feature_names": data["feature_names"].tolist()
                if "feature_names" in data
                else None,
            }
            logger.info(f"✅ Loaded NPZ with {self.data['features'].shape[0]} samples")

        else:
            # ⚠️ Nếu không có file .npz, load từ folder chứa nhiều batch
            folder = (
                self.features_file.parent
                if self.features_file.is_file()
                else self.features_file
            )
            folder = Path(folder) / "features"
            logger.info(f"⚠️ NPZ file not found — loading all batches from {folder}")

            feature_files = sorted(folder.glob("features_batch_*.npy"))
            label_files = sorted(folder.glob("binary_labels_batch_*.npy"))
            family_files = sorted(folder.glob("family_labels_batch_*.npy"))

            if not feature_files:
                raise FileNotFoundError(
                    f"❌ Không tìm thấy file features_batch_*.npy trong {folder}"
                )

            features_list, binary_list, family_list = [], [], []

            for f_feat, f_bin, f_fam in tqdm(
                zip(feature_files, label_files, family_files),
                total=len(feature_files),
                desc="📂 Đang load batches",
            ):
                features_list.append(np.load(f_feat))
                binary_list.append(np.load(f_bin))
                family_list.append(np.load(f_fam, allow_pickle=True))

            X = np.vstack(features_list)
            y_binary = np.concatenate(binary_list)
            y_family = np.concatenate(family_list)

            self.data = {
                "features": X,
                "binary_labels": y_binary,
                "family_labels": y_family,
                "feature_names": None,
            }
            logger.info(f"✅ Loaded {X.shape[0]} samples from {len(feature_files)} batches")

        return self.data

    def prepare_for_training(self, test_size: float = 0.2, random_state: int = 42):
        """Chuẩn bị dữ liệu cho training"""
        if self.data is None:
            self.load_features()

        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler, LabelEncoder

        X = self.data["features"]
        y_binary = self.data["binary_labels"]
        y_families = self.data["family_labels"]

        # Làm sạch nhãn family
        y_families_clean = [f if f is not None else "unknown" for f in y_families]

        X_train, X_test, y_bin_train, y_bin_test, y_fam_train, y_fam_test = train_test_split(
            X,
            y_binary,
            y_families_clean,
            test_size=test_size,
            random_state=random_state,
            stratify=y_binary,
        )

        # Chuẩn hóa
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Encode nhãn family
        label_encoder = LabelEncoder()
        label_encoder.fit(y_fam_train + y_fam_test)
        y_fam_train_enc = label_encoder.transform(y_fam_train)
        y_fam_test_enc = label_encoder.transform(y_fam_test)

        self.processor.scaler = scaler
        self.processor.label_encoder = label_encoder
        self.processor.feature_names = self.data["feature_names"]

        return {
            "X_train": X_train_scaled,
            "X_test": X_test_scaled,
            "y_binary_train": y_bin_train,
            "y_binary_test": y_bin_test,
            "y_families_train": y_fam_train_enc,
            "y_families_test": y_fam_test_enc,
            "family_names": label_encoder.classes_,
            "feature_names": self.data["feature_names"],
        }

    def train_models(self, data: dict, save_models: bool = True):
        """Huấn luyện mô hình"""
        logger.info("🚀 Training models...")
        detector = MalwareDetector()

        logger.info("🔹 Binary classifier...")
        binary_results = detector.train_binary_classifier(
            data["X_train"], data["y_binary_train"], data["X_test"], data["y_binary_test"]
        )

        logger.info("🔹 Multiclass classifier...")
        multiclass_results = detector.train_multiclass_classifier(
            data["X_train"],
            data["y_families_train"],
            data["X_test"],
            data["y_families_test"],
            data["family_names"],
        )

        evaluation = detector.evaluate_models(
            data["X_test"], data["y_binary_test"], data["y_families_test"], data["family_names"]
        )

        if save_models:
            detector.save_models()
            self.processor.save_processor("models/data_processor.pkl")

        return detector, evaluation

    def get_data_info(self):
        """Lấy thông tin tổng quan dữ liệu"""
        if self.data is None:
            self.load_features()

        info = {
            "total_samples": self.data["features"].shape[0],
            "num_features": self.data["features"].shape[1],
            "binary_class_distribution": np.bincount(self.data["binary_labels"]).tolist(),
            "unique_families": len(np.unique(self.data["family_labels"])),
        }
        return info


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Load and use extracted features")
    parser.add_argument(
        "--features_file",
        type=str,
        default="data/processed/features_quick.npz",
        help="Path tới file .npz hoặc folder chứa các batch",
    )
    parser.add_argument("--train", action="store_true", help="Huấn luyện model sau khi load")
    parser.add_argument("--info_only", action="store_true", help="Chỉ hiển thị thông tin dữ liệu")

    args = parser.parse_args()
    loader = FeatureLoader(args.features_file)

    if args.info_only:
        info = loader.get_data_info()
        print("\n=== DATA INFORMATION ===")
        for k, v in info.items():
            print(f"{k}: {v}")
    else:
        data = loader.prepare_for_training()
        print("\n=== DATA PREPARED ===")
        print(f"Train: {data['X_train'].shape}, Test: {data['X_test'].shape}")

        if args.train:
            detector, results = loader.train_models(data)
            print("\n=== TRAINING RESULTS ===")
            print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
