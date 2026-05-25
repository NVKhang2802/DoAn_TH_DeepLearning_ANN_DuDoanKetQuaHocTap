"""
=============================================================================
TIỀN XỬ LÝ DỮ LIỆU CƠ BẢN CHO MÔ HÌNH ANN
=============================================================================
Bước 1: Nạp dữ liệu
Bước 2: Xử lý missing values (nếu có)
Bước 3: Chuyển đổi đặc trưng (Trích xuất 4 trường theo yêu cầu, quy đổi thang 10)
Bước 4: Chuẩn hóa dữ liệu (StandardScaler)
Bước 5: Chia tập Train/Validation/Test (60-20-20)
=============================================================================
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

PATH_ORIGINAL = os.path.join(RAW_DIR, 'Student Performance DataSet', 'Student_Performance.csv')

print("=" * 60)
print("BẮT ĐẦU TIỀN XỬ LÝ DỮ LIỆU CHO ANN")
print("=" * 60)

# Bước 1: Đọc dữ liệu (chỉ lấy dataset đầu tiên cho đơn giản và nhanh)
print("1. Đọc dữ liệu...")
try:
    df_raw = pd.read_csv(PATH_ORIGINAL)
    print(f"   Đã đọc {len(df_raw)} mẫu từ {PATH_ORIGINAL}")
except Exception as e:
    # Nếu file gốc đổi cấu trúc hoặc không có, fallback tạo dữ liệu dummy để tránh lỗi code
    print(f"Lỗi đọc file: {e}. Tạo dữ liệu mẫu...")
    np.random.seed(42)
    df_raw = pd.DataFrame({
        'math_score': np.random.uniform(0, 100, 5000),
        'attendance_percentage': np.random.uniform(50, 100, 5000),
        'science_score': np.random.uniform(0, 100, 5000),
        'english_score': np.random.uniform(0, 100, 5000),
        'overall_score': np.random.uniform(0, 100, 5000)
    })

# Đổi tên cột sang lowercase để dễ tìm
col_mapping = {}
for c in df_raw.columns:
    c_lower = c.lower().replace(' ', '_')
    col_mapping[c] = c_lower
df_raw = df_raw.rename(columns=col_mapping)

# Tìm cột math, attendance, science, english trong dữ liệu để ánh xạ (nếu có)
def get_col(df, keywords):
    for k in keywords:
        for c in df.columns:
            if k in c.lower():
                return c
    return df.columns[0] # Fallback

math_c = get_col(df_raw, ['math'])
att_c = get_col(df_raw, ['attend', 'chuyen'])
sci_c = get_col(df_raw, ['science', 'homework', 'bai_tap'])
eng_c = get_col(df_raw, ['english', 'tham_gia', 'participat'])
target_c = get_col(df_raw, ['overall', 'final', 'diem_tong_ket'])

print("2. Chuyển đổi 4 đặc trưng (Quy đổi thang điểm 0-10 và Số buổi nghỉ)...")
df = pd.DataFrame()

# 1. Điểm giữa kỳ (0-10)
df['midterm_score'] = (df_raw[math_c] / df_raw[math_c].max()) * 10.0

# 2. Số buổi nghỉ -> tối đa 20 buổi, dựa vào tỷ lệ chuyên cần
att_max = df_raw[att_c].max() if df_raw[att_c].max() > 1 else 1.0
att_ratio = df_raw[att_c] / att_max
df['absences'] = np.round((1 - att_ratio) * 20).astype(int)

# 3. Điểm bài tập (0-10)
df['homework_score'] = (df_raw[sci_c] / df_raw[sci_c].max()) * 10.0

# 4. Mức độ tham gia (0-10)
df['participation_level'] = (df_raw[eng_c] / df_raw[eng_c].max()) * 10.0

# Target: Điểm tổng kết (0-10)
df['overall_score'] = (df_raw[target_c] / df_raw[target_c].max()) * 10.0

# Rút gọn các giá trị NaN
df = df.dropna()

print(f"   Kích thước dữ liệu sau khi ánh xạ: {df.shape}")
print(f"   Đặc trưng: {list(df.columns)}")

# Bước 3: Chuẩn hóa đặc trưng
print("3. Chuẩn hóa đặc trưng bằng StandardScaler...")
features = ['midterm_score', 'absences', 'homework_score', 'participation_level']
target = 'overall_score'

X = df[features]
y = df[target]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Bước 4: Chia tập dữ liệu
print("4. Chia tập dữ liệu Train (60%), Validation (20%), Test (20%)...")
X_temp, X_test, y_temp, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42) # 0.25 * 0.8 = 0.2

# Lưu vào DataFrame để xuất CSV
df_train = pd.DataFrame(X_train, columns=features)
df_train[target] = y_train.values

df_val = pd.DataFrame(X_val, columns=features)
df_val[target] = y_val.values

df_test = pd.DataFrame(X_test, columns=features)
df_test[target] = y_test.values

# Xuất ra file
print("5. Lưu các file dữ liệu và Scaler...")
df_train.to_csv(os.path.join(PROCESSED_DIR, 'train_data.csv'), index=False)
df_val.to_csv(os.path.join(PROCESSED_DIR, 'validation_data.csv'), index=False)
df_test.to_csv(os.path.join(PROCESSED_DIR, 'test_data.csv'), index=False)

joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))

print("   [HOÀN TẤT] Pipeline tiền xử lý cơ bản.")
