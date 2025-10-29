import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os

# ==============================
# ⚙️ CẤU HÌNH
# ==============================
BASE_DIR = r"D:\DACN\data\processed"
FEATURE_DIR = os.path.join(BASE_DIR, "features")
LABEL_DIR = os.path.join(BASE_DIR, "labels")
MODEL_DIR = r"D:\DACN\models\multiclass"

NUM_CLASSES = 3  # Số lớp phân loại
MALWARE_NAMES = ["Trojan", "Worm", "Adware"]  # 🔹 Tên thật các class

os.makedirs(MODEL_DIR, exist_ok=True)

# ==============================
# 📦 LẤY DANH SÁCH FILE
# ==============================
feature_files = sorted([f for f in os.listdir(FEATURE_DIR) if f.endswith(".npy")])
label_files = sorted([f for f in os.listdir(LABEL_DIR) if f.endswith(".npy")])

print(f"✅ Found {len(feature_files)} feature batches.")
print(f"✅ Found {len(label_files)} label batches.\n")

# ==============================
# 🔢 ĐẾM TỔNG DỮ LIỆU
# ==============================
total_samples = 0
for f_label in label_files:
    y = np.load(os.path.join(LABEL_DIR, f_label), allow_pickle=True)
    total_samples += len(y)
print(f"📊 Tổng số mẫu dữ liệu huấn luyện: {total_samples:,}\n")

# ==============================
# 📊 HÀM TIỀN XỬ LÝ
# ==============================
def preprocess_batch(X_batch):
    """Chuẩn hóa dữ liệu để tránh lệch thang đo"""
    scaler = StandardScaler()
    return scaler.fit_transform(X_batch)

# ==============================
# 🧠 TRAIN XGBOOST
# ==============================
print("🚀 Training XGBoost model theo batch...\n")
xgb_model = None
xgb_accs = []
xgb_conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)

for i, (f_feat, f_label) in enumerate(zip(feature_files, label_files)):
    X_batch = np.load(os.path.join(FEATURE_DIR, f_feat))
    y_batch = np.load(os.path.join(LABEL_DIR, f_label), allow_pickle=True)
    X_batch = preprocess_batch(X_batch)

    dtrain = xgb.DMatrix(X_batch, label=y_batch)

    params = {
        'objective': 'multi:softprob',
        'num_class': NUM_CLASSES,
        'eval_metric': 'mlogloss'
    }

    if xgb_model is None:
        xgb_model = xgb.train(params, dtrain, num_boost_round=50)
    else:
        xgb_model = xgb.train(params, dtrain, num_boost_round=50, xgb_model=xgb_model)

    preds = np.argmax(xgb_model.predict(dtrain), axis=1)
    acc = accuracy_score(y_batch, preds)
    xgb_accs.append(acc)
    xgb_conf += confusion_matrix(y_batch, preds, labels=range(NUM_CLASSES))

    print(f"✅ XGBoost batch {i+1}/{len(feature_files)} done - Accuracy: {acc:.4f}")

xgb_model.save_model(os.path.join(MODEL_DIR, "xgboost_multiclass.pkl"))
print(f"🎯 Saved XGBoost model! Average Accuracy: {np.mean(xgb_accs):.4f}\n")

# ==============================
# 🌿 TRAIN LIGHTGBM
# ==============================
print("🚀 Training LightGBM model theo batch...\n")
lgb_model = None
lgb_accs = []
lgb_conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)

for i, (f_feat, f_label) in enumerate(zip(feature_files, label_files)):
    X_batch = np.load(os.path.join(FEATURE_DIR, f_feat))
    y_batch = np.load(os.path.join(LABEL_DIR, f_label), allow_pickle=True)
    X_batch = preprocess_batch(X_batch)

    dtrain = lgb.Dataset(X_batch, label=y_batch, free_raw_data=False)

    params = {
        'objective': 'multiclass',
        'num_class': NUM_CLASSES,
        'metric': 'multi_logloss'
    }

    if lgb_model is None:
        lgb_model = lgb.train(params, dtrain, num_boost_round=100)
    else:
        lgb_model = lgb.train(params, dtrain, num_boost_round=100, init_model=lgb_model)

    preds = np.argmax(lgb_model.predict(X_batch), axis=1)
    acc = accuracy_score(y_batch, preds)
    lgb_accs.append(acc)
    lgb_conf += confusion_matrix(y_batch, preds, labels=range(NUM_CLASSES))

    print(f"✅ LightGBM batch {i+1}/{len(feature_files)} done - Accuracy: {acc:.4f}")

lgb_model.save_model(os.path.join(MODEL_DIR, "lightgbm_multiclass.pkl"))
print(f"🎯 Saved LightGBM model! Average Accuracy: {np.mean(lgb_accs):.4f}\n")

# ==============================
# 🌲 TRAIN RANDOM FOREST
# ==============================
print("🚀 Training Random Forest theo batch...\n")
rf_models = []
rf_accs = []
rf_conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)

for i, (f_feat, f_label) in enumerate(zip(feature_files, label_files)):
    X_batch = np.load(os.path.join(FEATURE_DIR, f_feat))
    y_batch = np.load(os.path.join(LABEL_DIR, f_label), allow_pickle=True)
    X_batch = preprocess_batch(X_batch)

    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=5,
        n_jobs=-1,
        class_weight='balanced',
        random_state=42
    )
    rf.fit(X_batch, y_batch)
    preds = rf.predict(X_batch)
    acc = accuracy_score(y_batch, preds)
    rf_accs.append(acc)
    rf_conf += confusion_matrix(y_batch, preds, labels=range(NUM_CLASSES))
    rf_models.append(rf)

    print(f"✅ RandomForest batch {i+1}/{len(feature_files)} done - Accuracy: {acc:.4f}")

with open(os.path.join(MODEL_DIR, "randomforest_multiclass.pkl"), "wb") as f:
    pickle.dump(rf_models, f)

print(f"🎯 Saved RandomForest (ensemble) models! Average Accuracy: {np.mean(rf_accs):.4f}\n")

# ==============================
# 📊 PHÂN TÍCH THEO CLASS
# ==============================
def plot_class_strength(conf_matrix, model_name):
    """Vẽ biểu đồ thể hiện tỷ lệ dự đoán đúng từng class"""
    correct = np.diag(conf_matrix)
    total = conf_matrix.sum(axis=1)
    acc_per_class = correct / total

    plt.figure(figsize=(7, 5))
    plt.bar(MALWARE_NAMES, acc_per_class, color='#1f77b4')
    plt.ylim(0, 1.05)
    plt.title(f"Độ chính xác từng loại malware - {model_name}")
    plt.ylabel("Accuracy per Class")

    for i, v in enumerate(acc_per_class):
        plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontsize=10)

    out_path = os.path.join(MODEL_DIR, f"{model_name.lower()}_class_accuracy.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"📊 Đã lưu biểu đồ độ chính xác từng class cho {model_name}: {out_path}")

plot_class_strength(xgb_conf, "XGBoost")
plot_class_strength(lgb_conf, "LightGBM")
plot_class_strength(rf_conf, "RandomForest")

# ==============================
# 📈 VẼ BIỂU ĐỒ SO SÁNH TỔNG
# ==============================
models = ['XGBoost', 'LightGBM', 'RandomForest']
accuracies = [np.mean(xgb_accs), np.mean(lgb_accs), np.mean(rf_accs)]

plt.figure(figsize=(7, 5))
bars = plt.bar(models, accuracies, color=['#1f77b4', '#2ca02c', '#ff7f0e'])
plt.ylim(0, 1.05)
plt.title("So sánh Accuracy giữa các mô hình")
plt.ylabel("Accuracy")

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f"{yval:.4f}", ha='center', fontsize=10)

plot_path = os.path.join(MODEL_DIR, "accuracy_comparison.png")
plt.savefig(plot_path, bbox_inches="tight")
plt.close()

print(f"\n📈 Đã lưu biểu đồ so sánh accuracy tại: {plot_path}")
print("\n📊 Tổng kết Accuracy:")
print(f"   - XGBoost:     {accuracies[0]:.4f}")
print(f"   - LightGBM:    {accuracies[1]:.4f}")
print(f"   - RandomForest:{accuracies[2]:.4f}")
print(f"\n📊 Tổng số mẫu dữ liệu đã train: {total_samples:,}")
print("\n✅ Hoàn thành toàn bộ quá trình train và đánh giá mô hình.")
