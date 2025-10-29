# Hệ thống phát hiện Malware bằng Machine Learning

Hệ thống phát hiện malware sử dụng dataset EMBER2024 với các thuật toán machine learning để phân loại binary (malware vs benign) và multiclass (các loại malware).

## Cấu trúc dự án

```
DACN/
├── data/
│   ├── EMBER2024/           # Dữ liệu JSONL gốc
│   └── EMBER2024_CSV/       # Dữ liệu CSV đã chuyển đổi
├── models/                  # Models đã train
│   ├── binary/             # Binary classification models
│   └── multiclass/         # Multiclass classification models
├── models_binary/          # Models binary cũ
├── outputs/                # Kết quả và báo cáo
│   └── reports/           # Biểu đồ và báo cáo
├── src/                    # Source code
│   ├── data_processor.py   # Xử lý dữ liệu
│   ├── malware_detector.py # Training và evaluation
│   ├── train_models.py     # Script training chính
│   ├── predict.py          # Script dự đoán
│   ├── utils.py            # Utilities
│   └── count_lines.py      # Đếm dòng
└── requirements.txt        # Dependencies
```

## Cài đặt

1. Cài đặt dependencies:
```bash
pip install -r requirements.txt
```

2. Đảm bảo có dữ liệu EMBER2024 trong thư mục `data/EMBER2024/`

## Sử dụng

### 1. Training Models

Train models với toàn bộ dataset:
```bash
python src/train_models.py
```

Train với dữ liệu nhỏ (để test):
```bash
python src/train_models.py --max_files 5 --max_samples_per_file 1000
```

Các tham số:
- `--data_dir`: Thư mục chứa dữ liệu EMBER2024
- `--max_files`: Số file tối đa để xử lý (cho testing)
- `--max_samples_per_file`: Số samples tối đa mỗi file (cho testing)
- `--test_size`: Tỷ lệ test set (mặc định 0.2)
- `--output_dir`: Thư mục lưu kết quả

### 2. Dự đoán

Dự đoán từ file JSONL:
```bash
python src/predict.py --input data/EMBER2024/2023-09-24_2023-09-30_Dot_Net_train.jsonl --output results.json
```

Dự đoán với verbose output:
```bash
python src/predict.py --input data/EMBER2024/2023-09-24_2023-09-30_Dot_Net_train.jsonl --verbose
```

### 3. Sử dụng trong code

```python
from src.data_processor import EMBERDataProcessor
from src.malware_detector import MalwareDetector

# Load và xử lý dữ liệu
processor = EMBERDataProcessor()
X, y_binary, y_families = processor.load_data(max_files=5, max_samples_per_file=1000)
data = processor.prepare_data(X, y_binary, y_families)

# Train models
detector = MalwareDetector()
detector.train_binary_classifier(data['X_train'], data['y_binary_train'], 
                                data['X_test'], data['y_binary_test'])

# Dự đoán
predictions = detector.predict(data['X_test'])
```

## Features được sử dụng

Hệ thống trích xuất các features sau từ dữ liệu EMBER2024:

1. **Byte Histogram** (256 features): Phân bố tần suất các byte
2. **Byte Entropy** (256 features): Entropy của các byte
3. **String Features** (4 features): Số lượng strings, độ dài trung bình, entropy
4. **General Features** (3 features): Kích thước file, entropy, is_pe
5. **Header Features** (19 features): Thông tin PE header
6. **Section Features** (3 features): Thống kê về sections
7. **Import/Export Features** (3 features): Số lượng imports, exports
8. **String Counts** (25 features): Số lượng các strings đáng ngờ
9. **File Type** (1 feature): Loại file (Dot_Net vs Win64)

**Tổng cộng: 574 features**

## Models được sử dụng

### Binary Classification (Malware vs Benign)
- Random Forest
- Gradient Boosting
- SVM
- Logistic Regression

### Multiclass Classification (Malware Families)
- Random Forest
- Gradient Boosting
- SVM

## Kết quả

Sau khi training, hệ thống sẽ tạo ra:

1. **Models**: Lưu trong thư mục `models/`
2. **Reports**: Biểu đồ và báo cáo trong `outputs/reports/`
   - ROC Curve cho binary classification
   - Confusion Matrix cho binary và multiclass
   - Top 50 features quan trọng nhất
3. **Evaluation Results**: Kết quả đánh giá chi tiết

## Cấu trúc dữ liệu EMBER2024

Mỗi sample trong dataset chứa:
- `label`: 0 = benign, 1 = malware
- `file_type`: "Dot_Net" hoặc "Win64"
- `family`: Tên họ malware (cho multiclass)
- `histogram`: Byte histogram (256 values)
- `byteentropy`: Byte entropy (256 values)
- `strings`: Thông tin về strings
- `general`: Thông tin chung về file
- `header`: Thông tin PE header
- `section`: Thông tin các section
- `imports`, `exports`: Danh sách import/export

## Lưu ý

- Dataset EMBER2024 rất lớn (>100GB), nên sử dụng `max_files` và `max_samples_per_file` khi test
- Hệ thống tự động scale features và encode labels
- Models được lưu dưới dạng pickle để sử dụng sau
- Có thể load models đã train để dự đoán mà không cần train lại
