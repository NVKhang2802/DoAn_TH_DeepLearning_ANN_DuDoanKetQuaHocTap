"""
=============================================================================
HUẤN LUYỆN MÔ HÌNH MẠNG THẦN KINH NHÂN TẠO (ANN)
=============================================================================
Sử dụng Keras/TensorFlow để xây dựng mạng nơ-ron nhân tạo cho bài toán Hồi quy
=============================================================================
"""

import pandas as pd
import numpy as np
import os
import json
import warnings
warnings.filterwarnings('ignore')

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

print("=" * 60)
print("HUẤN LUYỆN MÔ HÌNH ANN DỰ ĐOÁN ĐIỂM SỐ")
print("=" * 60)

# 1. Nạp dữ liệu
print("1. Nạp dữ liệu Train và Validation...")
train_path = os.path.join(PROCESSED_DIR, 'train_data.csv')
val_path = os.path.join(PROCESSED_DIR, 'validation_data.csv')

df_train = pd.read_csv(train_path)
df_val = pd.read_csv(val_path)

# 2. Xác định input/output
features = ['midterm_score', 'absences', 'homework_score', 'participation_level']
target = 'overall_score'

X_train = df_train[features].values
y_train = df_train[target].values
X_val = df_val[features].values
y_val = df_val[target].values

print(f"   Kích thước X_train: {X_train.shape}")
print(f"   Kích thước X_val:   {X_val.shape}")

# 3. Xây dựng mô hình ANN
print("\n2. Khởi tạo kiến trúc mạng ANN...")
model = Sequential()
# Lớp ẩn thứ 1
model.add(Dense(32, input_dim=X_train.shape[1], activation='relu'))
# Lớp ẩn thứ 2
model.add(Dense(16, activation='relu'))
# Lớp ẩn thứ 3
model.add(Dense(8, activation='relu'))
# Lớp đầu ra (Hồi quy - tuyến tính)
model.add(Dense(1, activation='linear'))

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.summary()

# 4. Cấu hình Early Stopping và huấn luyện
print("\n3. Bắt đầu huấn luyện...")
early_stop = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, verbose=1)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=150,
    batch_size=64,
    callbacks=[early_stop],
    verbose=1
)

# 5. Đánh giá mô hình
print("\n4. Đánh giá mô hình trên tập Validation...")
y_pred = model.predict(X_val).flatten()

mse = mean_squared_error(y_val, y_pred)
mae = mean_absolute_error(y_val, y_pred)
r2 = r2_score(y_val, y_pred)

print(f"   MSE: {mse:.4f}")
print(f"   MAE: {mae:.4f}")
print(f"   R²:  {r2:.4f}")

# 6. Lưu mô hình
print("\n5. Lưu mô hình và báo cáo...")
model_path = os.path.join(MODELS_DIR, 'ann_model.keras')
model.save(model_path)
print(f"   Đã lưu mô hình tại: {model_path}")

# Lưu metrics để hiển thị ở Backend
comparison = {
    'ann': {
        'mse': float(mse),
        'mae': float(mae),
        'r2': float(r2)
    },
    'best_model': 'ann'
}

comparison_path = os.path.join(MODELS_DIR, 'model_comparison.json')
with open(comparison_path, 'w', encoding='utf-8') as f:
    json.dump(comparison, f, ensure_ascii=False, indent=2)

print("\n[HOÀN TẤT] Huấn luyện và lưu mô hình thành công.")
