"""
Script để trích xuất toàn bộ features từ dataset EMBER2024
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

# ===============================
# Cấu hình logging
# ===============================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Trích xuất features từ toàn bộ dataset EMBER2024"""

    def __init__(self, data_dir: str = "data/EMBER2024", output_dir: str = "data/processed"):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.processor = EMBERDataProcessor(data_dir)

        # ✅ Đảm bảo feature_names được khởi tạo ngay lập tức
        if not getattr(self.processor, "feature_names", None):
            try:
                self.processor.feature_names = self.processor._generate_feature_names()
                logger.info(f"Generated {len(self.processor.feature_names)} feature names successfully.")
            except Exception as e:
                logger.error(f"Failed to generate feature names: {e}")
                raise

        # Tạo thư mục đầu ra
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "features").mkdir(exist_ok=True)
        (self.output_dir / "labels").mkdir(exist_ok=True)
        (self.output_dir / "metadata").mkdir(exist_ok=True)

    # ===============================
    # Hàm chính: Trích xuất toàn bộ features
    # ===============================
    def extract_all_features(self, batch_size: int = 10000, save_interval: int = 50000):
        logger.info("🚀 Bắt đầu trích xuất đặc trưng từ toàn bộ dataset EMBER2024...")

        jsonl_files = list(self.data_dir.glob("*.jsonl"))
        if not jsonl_files:
            logger.error(f"❌ Không tìm thấy file .jsonl trong thư mục {self.data_dir}")
            return

        logger.info(f"📂 Tìm thấy {len(jsonl_files)} file JSONL")

        all_features, all_binary_labels, all_family_labels, all_metadata = [], [], [], []
        total_samples, batch_count = 0, 0
        start_time = time.time()

        for file_idx, file_path in enumerate(jsonl_files):
            logger.info(f"🔹 Đang xử lý file {file_idx + 1}/{len(jsonl_files)}: {file_path.name}")

            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    for line_num, line in enumerate(tqdm(f, desc=f"Processing {file_path.name}")):
                        try:
                            sample = json.loads(line.strip())
                            if "label" not in sample:
                                continue

                            features = self.processor.extract_features(sample)
                            if features is None or len(features) == 0:
                                continue

                            all_features.append(features)
                            all_binary_labels.append(sample["label"])
                            all_family_labels.append(sample.get("family", "unknown"))

                            metadata = {
                                "sha256": sample.get("sha256", ""),
                                "file_name": file_path.name,
                                "line_number": line_num + 1,
                                "file_type": sample.get("file_type", ""),
                            }
                            all_metadata.append(metadata)
                            total_samples += 1

                            # ✅ Lưu batch định kỳ
                            if total_samples % save_interval == 0:
                                self._save_batch(
                                    all_features, all_binary_labels, all_family_labels, all_metadata, batch_count, total_samples
                                )
                                all_features, all_binary_labels, all_family_labels, all_metadata = [], [], [], []
                                batch_count += 1

                        except json.JSONDecodeError:
                            logger.warning(f"⚠️ Lỗi JSON tại dòng {line_num} trong {file_path.name}")
                            continue
                        except Exception as e:
                            logger.warning(f"⚠️ Lỗi xử lý sample tại {file_path.name}:{line_num}: {e}")
                            continue

            except Exception as e:
                logger.error(f"❌ Lỗi đọc file {file_path}: {e}")
                continue

        # ✅ Lưu phần còn lại
        if all_features:
            self._save_batch(
                all_features, all_binary_labels, all_family_labels, all_metadata, batch_count, total_samples
            )

        # ✅ Ghi summary
        self._save_summary(total_samples, batch_count + 1, start_time)

        logger.info(f"✅ Hoàn tất trích xuất! Tổng số mẫu: {total_samples}")

    # ===============================
    # Lưu batch
    # ===============================
    def _save_batch(self, features, binary_labels, family_labels, metadata, batch_num, total_samples):
        logger.info(f"💾 Lưu batch {batch_num} ({len(features)} mẫu)...")

        features_array = np.array(features, dtype=np.float32)
        np.save(self.output_dir / "features" / f"features_batch_{batch_num:03d}.npy", features_array)

        np.save(self.output_dir / "labels" / f"binary_labels_batch_{batch_num:03d}.npy", np.array(binary_labels, dtype=np.int32))
        np.save(self.output_dir / "labels" / f"family_labels_batch_{batch_num:03d}.npy", np.array(family_labels, dtype=object))

        pd.DataFrame(metadata).to_csv(
            self.output_dir / "metadata" / f"metadata_batch_{batch_num:03d}.csv", index=False
        )

        logger.info(f"✅ Batch {batch_num} lưu thành công (tổng {total_samples} mẫu)")

    # ===============================
    # Ghi summary
    # ===============================
    def _save_summary(self, total_samples, num_batches, start_time):
        duration = time.time() - start_time
        summary = {
            "total_samples": total_samples,
            "num_batches": num_batches,
            "extraction_time_seconds": duration,
            "extraction_time_minutes": duration / 60,
            "samples_per_second": round(total_samples / duration, 2),
            "feature_dimensions": len(self.processor.feature_names),
            "feature_names": self.processor.feature_names,
        }

        with open(self.output_dir / "extraction_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        logger.info(f"🕒 Tổng thời gian: {duration/60:.2f} phút, tốc độ: {summary['samples_per_second']} mẫu/s")

    # ===============================
    # Combine batches (nếu cần)
    # ===============================
    def combine_batches(self):
        logger.info("🔄 Đang gộp các batch...")

        feature_files = sorted((self.output_dir / "features").glob("features_batch_*.npy"))
        binary_files = sorted((self.output_dir / "labels").glob("binary_labels_batch_*.npy"))
        family_files = sorted((self.output_dir / "labels").glob("family_labels_batch_*.npy"))

        if not feature_files:
            logger.error("❌ Không tìm thấy file batch để gộp.")
            return

        all_features, all_binary, all_family = [], [], []
        for i, (f_feat, f_bin, f_fam) in enumerate(zip(feature_files, binary_files, family_files)):
            logger.info(f"🧩 Đang gộp batch {i + 1}/{len(feature_files)}...")
            all_features.append(np.load(f_feat))
            all_binary.append(np.load(f_bin))
            all_family.append(np.load(f_fam))

        X = np.vstack(all_features)
        y_bin = np.concatenate(all_binary)
        y_fam = np.concatenate(all_family)

        np.save(self.output_dir / "features_combined.npy", X)
        np.save(self.output_dir / "binary_labels_combined.npy", y_bin)
        np.save(self.output_dir / "family_labels_combined.npy", y_fam)

        logger.info(f"✅ Gộp hoàn tất! Shape: {X.shape}, Labels: {y_bin.shape}")


# ===============================
# Entry point
# ===============================
def main():
    parser = argparse.ArgumentParser(description="Extract features from EMBER2024 dataset")
    parser.add_argument("--data_dir", type=str, default="data/EMBER2024", help="Thư mục chứa dataset EMBER2024")
    parser.add_argument("--output_dir", type=str, default="data/processed", help="Thư mục xuất dữ liệu")
    parser.add_argument("--batch_size", type=int, default=10000)
    parser.add_argument("--save_interval", type=int, default=50000)
    parser.add_argument("--combine_only", action="store_true", help="Chỉ gộp dữ liệu đã có")

    args = parser.parse_args()

    extractor = FeatureExtractor(args.data_dir, args.output_dir)

    if args.combine_only:
        extractor.combine_batches()
    else:
        extractor.extract_all_features(args.batch_size, args.save_interval)
        response = input("\n👉 Bạn có muốn gộp tất cả batch thành file duy nhất không? (y/n): ")
        if response.lower() == "y":
            extractor.combine_batches()


if __name__ == "__main__":
    main()
