"""
=============================================================================
FLASK WEB APPLICATION — HỆ THỐNG DỰ ĐOÁN ĐIỂM SỐ HỌC SINH (ANN)
=============================================================================
Phân quyền: Giáo viên (Teacher) / Học sinh (Student)
Tích hợp: TensorFlow/Keras ANN
=============================================================================
"""

from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash
from functools import wraps
import joblib
import numpy as np
import pandas as pd
import json
import os
import re
from datetime import datetime
from tensorflow.keras.models import load_model

app = Flask(__name__)
app.secret_key = 'kpdl_du_doan_diem_so_2026_secret_ann'

# ================================================================
# CẤU HÌNH ĐƯỜNG DẪN & NẠP MÔ HÌNH AI
# ================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR = os.path.join(BASE_DIR, 'data')
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed')
HISTORY_DIR = os.path.join(DATA_DIR, 'history')

os.makedirs(HISTORY_DIR, exist_ok=True)

# Nạp mô hình AI
ann_model = load_model(os.path.join(MODEL_DIR, 'ann_model.keras'))
scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))

with open(os.path.join(MODEL_DIR, 'feature_columns.json'), 'r', encoding='utf-8') as f:
    feature_info = json.load(f)

FEATURE_COLS = feature_info['feature_columns']
TARGET_COL = feature_info['target_col']

with open(os.path.join(MODEL_DIR, 'model_comparison.json'), 'r', encoding='utf-8') as f:
    model_comparison_raw = json.load(f)

model_comparison = {
    'ann': {k: round(v, 4) if isinstance(v, float) else v for k, v in model_comparison_raw['ann'].items()},
    'best_model': model_comparison_raw['best_model']
}

# ================================================================
# HỆ THỐNG TÀI KHOẢN (Demo - Hardcode)
# ================================================================
USERS = {
    'teacher': {'password': 'teacher123', 'role': 'teacher', 'name': 'Giảng viên'},
    'giaovien': {'password': 'teacher123', 'role': 'teacher', 'name': 'Giảng viên'},
    'admin': {'password': 'admin123', 'role': 'teacher', 'name': 'Quản trị viên'},
}
DEFAULT_STUDENT_PASSWORD = 'student123'

# ================================================================
# DECORATOR PHÂN QUYỀN
# ================================================================
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login_page'))
        return f(*args, **kwargs)
    return decorated

def require_role(role):
    def decorator(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            if 'user_id' not in session:
                return redirect(url_for('login_page'))
            if session.get('role') != role:
                flash('Ban khong co quyen truy cap trang nay.', 'error')
                return redirect(url_for('login_page'))
            return f(*args, **kwargs)
        return decorated
    return decorator

# ================================================================
# HÀM TIỆN ÍCH
# ================================================================
def sanitize_filename(name):
    return re.sub(r'[^a-zA-Z0-9_-]', '', name)

def get_history_path(user_id):
    safe_id = sanitize_filename(user_id)
    return os.path.join(HISTORY_DIR, f'{safe_id}.json')

def save_history(user_id, entry):
    path = get_history_path(user_id)
    history = []
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            history = json.load(f)
    history.insert(0, entry)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

def get_history(user_id):
    path = get_history_path(user_id)
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []

def predict_score(midterm_score, absences, homework_score, participation_level):
    """Dự đoán điểm tổng kết từ raw input."""
    # Chuẩn bị input vector
    input_raw = np.array([[midterm_score, absences, homework_score, participation_level]])
    input_scaled = scaler.transform(input_raw)
    
    # Predict
    predicted_raw = ann_model.predict(input_scaled)[0][0]
    predicted_score = float(np.clip(predicted_raw, 0, 10))
    
    return predicted_score

def get_academic_result(score):
    if score >= 8.5:
        return 'Giỏi (A)', 'Đậu'
    elif score >= 7.0:
        return 'Khá (B)', 'Đậu'
    elif score >= 5.5:
        return 'Trung bình (C)', 'Đậu'
    elif score >= 4.0:
        return 'Yếu (D)', 'Đậu'
    else:
        return 'Kém (F)', 'Rớt'

# ================================================================
# ROUTES: AUTHENTICATION
# ================================================================
@app.route('/')
def login_page():
    if 'user_id' in session:
        if session.get('role') == 'teacher':
            return redirect(url_for('teacher_dashboard'))
        return redirect(url_for('student_dashboard'))
    return render_template('login.html')

@app.route('/login', methods=['POST'])
def login():
    user_id = request.form.get('user_id', '').strip()
    password = request.form.get('password', '').strip()
    role_select = request.form.get('role', 'student')

    if not user_id or not password:
        flash('Vui long nhap day du thong tin.', 'error')
        return redirect(url_for('login_page'))

    if role_select == 'teacher':
        user = USERS.get(user_id.lower())
        if user and user['password'] == password and user['role'] == 'teacher':
            session['user_id'] = user_id
            session['role'] = 'teacher'
            session['name'] = user['name']
            return redirect(url_for('teacher_dashboard'))
        flash('Sai tai khoan hoac mat khau giao vien.', 'error')
        return redirect(url_for('login_page'))

    if password == DEFAULT_STUDENT_PASSWORD:
        session['user_id'] = user_id
        session['role'] = 'student'
        session['name'] = f'Sinh vien {user_id}'
        return redirect(url_for('student_dashboard'))
    
    flash('Mat khau sinh vien khong dung.', 'error')
    return redirect(url_for('login_page'))

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login_page'))

# ================================================================
# ROUTES: TEACHER MODE
# ================================================================
@app.route('/teacher/dashboard')
@require_role('teacher')
def teacher_dashboard():
    test_path = os.path.join(PROCESSED_DIR, 'test_data.csv')
    train_path = os.path.join(PROCESSED_DIR, 'train_data.csv')
    val_path = os.path.join(PROCESSED_DIR, 'validation_data.csv')
    
    stats = {
        'train_count': len(pd.read_csv(train_path)),
        'val_count': len(pd.read_csv(val_path)),
        'test_count': len(pd.read_csv(test_path)),
    }
    stats['total_count'] = stats['train_count'] + stats['val_count'] + stats['test_count']
    
    return render_template('teacher_dashboard.html', 
                         stats=stats, 
                         comparison=model_comparison)

@app.route('/teacher/students')
@require_role('teacher')
def teacher_students():
    train_path = os.path.join(PROCESSED_DIR, 'train_data.csv')
    df = pd.read_csv(train_path)
    
    page = request.args.get('page', 1, type=int)
    per_page = 20
    total = len(df)
    total_pages = (total + per_page - 1) // per_page
    
    start = (page - 1) * per_page
    end = start + per_page
    df_page = df.iloc[start:end]
    
    X_page = scaler.transform(df_page[FEATURE_COLS])
    y_pred = ann_model.predict(X_page).flatten()
    y_pred = np.clip(y_pred, 0, 10)
    
    students = df_page.to_dict('records')
    for i, s in enumerate(students):
        s['index'] = start + i + 1
        s['predicted'] = round(float(y_pred[i]), 1)
        s['error'] = round(abs(float(s[TARGET_COL]) - float(y_pred[i])), 1)
        
        s['midterm_score'] = round(s['midterm_score'], 1)
        s['absences'] = int(s['absences'])
        s['homework_score'] = round(s['homework_score'], 1)
        s['participation_level'] = round(s['participation_level'], 1)
        s['overall_score'] = round(s['overall_score'], 1)
        
        perf, status = get_academic_result(s['predicted'])
        s['performance'] = perf
        s['pass_status'] = status
    
    return render_template('teacher_students.html',
                         students=students,
                         page=page,
                         total_pages=total_pages,
                         total=total)

@app.route('/teacher/batch-predict', methods=['POST'])
@require_role('teacher')
def teacher_batch_predict():
    test_path = os.path.join(PROCESSED_DIR, 'test_data.csv')
    
    if not os.path.exists(test_path):
        return jsonify({'error': 'test_data.csv not found'}), 404
    
    df_test = pd.read_csv(test_path)
    X_test = scaler.transform(df_test[FEATURE_COLS])
    y_actual = df_test[TARGET_COL].values
    
    y_pred_ann = ann_model.predict(X_test).flatten()
    y_pred_ann = np.clip(y_pred_ann, 0, 10)
    
    from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
    mse_ann = mean_squared_error(y_actual, y_pred_ann)
    rmse_ann = np.sqrt(mse_ann)
    r2_ann = r2_score(y_actual, y_pred_ann)
    mae_ann = mean_absolute_error(y_actual, y_pred_ann)
    
    results = []
    for i in range(min(50, len(df_test))):
        pred_ann = round(float(y_pred_ann[i]), 1)
        perf, status = get_academic_result(pred_ann)
        results.append({
            'index': i + 1,
            'midterm_score': round(float(df_test.iloc[i]['midterm_score']), 1),
            'absences': int(df_test.iloc[i]['absences']),
            'homework_score': round(float(df_test.iloc[i]['homework_score']), 1),
            'participation_level': round(float(df_test.iloc[i]['participation_level']), 1),
            'actual': round(float(y_actual[i]), 1),
            'pred_ann': pred_ann,
            'error_ann': round(abs(float(y_actual[i] - y_pred_ann[i])), 2),
            'performance': perf,
            'pass_status': status
        })
    
    sample_idx = np.random.RandomState(42).choice(len(y_actual), min(200, len(y_actual)), replace=False)
    scatter_data = {
        'actual': [round(float(y_actual[i]), 1) for i in sample_idx],
        'pred_ann': [round(float(y_pred_ann[i]), 1) for i in sample_idx],
    }
    
    batch_result = {
        'total_samples': len(df_test),
        'metrics_ann': {'mse': round(mse_ann, 4), 'rmse': round(rmse_ann, 4), 'r2': round(r2_ann, 4), 'mae': round(mae_ann, 4)},
        'results': results,
        'scatter': scatter_data,
    }
    
    batch_path = os.path.join(DATA_DIR, 'batch_result.json')
    with open(batch_path, 'w', encoding='utf-8') as f:
        json.dump(batch_result, f, ensure_ascii=False)
    session['has_batch'] = True
    return redirect(url_for('teacher_batch_results'))

@app.route('/teacher/batch-results')
@require_role('teacher')
def teacher_batch_results():
    batch_path = os.path.join(DATA_DIR, 'batch_result.json')
    batch_result = None
    if os.path.exists(batch_path):
        with open(batch_path, 'r', encoding='utf-8') as f:
            batch_result = json.load(f)
    if not batch_result:
        return redirect(url_for('teacher_dashboard'))
    
    train_count = len(pd.read_csv(os.path.join(PROCESSED_DIR, 'train_data.csv')))
    val_count = len(pd.read_csv(os.path.join(PROCESSED_DIR, 'validation_data.csv')))
    test_count = batch_result['total_samples']
    stats = {
        'train_count': train_count,
        'val_count': val_count,
        'test_count': test_count,
        'total_count': train_count + val_count + test_count,
    }
    
    return render_template('teacher_dashboard.html',
                         batch_result=batch_result,
                         stats=stats,
                         comparison=model_comparison,
                         show_batch=True)

# ================================================================
# ROUTES: STUDENT MODE
# ================================================================
@app.route('/student/dashboard')
@require_role('student')
def student_dashboard():
    history = get_history(session['user_id'])
    return render_template('student_dashboard.html', history=history[:5])

@app.route('/student/predict', methods=['POST'])
@require_role('student')
def student_predict():
    try:
        midterm_score = float(request.form.get('midterm_score', 5))
        absences = int(request.form.get('absences', 0))
        homework_score = float(request.form.get('homework_score', 5))
        participation_level = float(request.form.get('participation_level', 5))
    except (ValueError, TypeError):
        flash('Du lieu nhap khong hop le.', 'error')
        return redirect(url_for('student_dashboard'))

    midterm_score = float(np.clip(midterm_score, 0, 10))
    absences = int(np.clip(absences, 0, 20))
    homework_score = float(np.clip(homework_score, 0, 10))
    participation_level = float(np.clip(participation_level, 0, 10))

    predicted_score = predict_score(midterm_score, absences, homework_score, participation_level)
    predicted_score = round(predicted_score, 1)

    performance, pass_status = get_academic_result(predicted_score)

    scores_map = {
        'Diem Giua ky': midterm_score,
        'Diem Bai tap': homework_score,
        'Muc do Tham gia': participation_level
    }
    weaknesses = [subj for subj, sc in scores_map.items() if sc < 5.0]
    if absences > 5:
        weaknesses.append('So buoi nghi cao')

    if not weaknesses:
        min_score = min(scores_map.values())
        if min_score >= 8.0 and absences <= 2:
            weaknesses = ["Hoan hao (Duy tri phong do)"]
        else:
            lowest = min(scores_map, key=scores_map.get)
            weaknesses = [f"{lowest} (Can nang cao)"]

    result = {
        'predicted_score': predicted_score,
        'weak_subjects': weaknesses,
        'input': {
            'midterm_score': midterm_score,
            'absences': absences,
            'homework_score': homework_score,
            'participation_level': participation_level,
        },
        'performance': performance,
        'pass_status': pass_status
    }
    session['last_result'] = result

    history_entry = {
        'timestamp': datetime.now().strftime('%d/%m/%Y %H:%M:%S'),
        'midterm_score': midterm_score,
        'absences': absences,
        'homework_score': homework_score,
        'participation_level': participation_level,
        'predicted_score': predicted_score,
        'weak_subjects': weaknesses,
        'performance': performance,
        'pass_status': pass_status
    }
    save_history(session['user_id'], history_entry)

    return redirect(url_for('student_result'))

@app.route('/student/result')
@require_role('student')
def student_result():
    result = session.get('last_result', None)
    if not result:
        return redirect(url_for('student_dashboard'))
    return render_template('student_result.html', result=result)

@app.route('/student/history')
@require_role('student')
def student_history():
    history = get_history(session['user_id'])
    return render_template('student_dashboard.html', history=history, show_history=True)

@app.route('/student/history/clear', methods=['POST'])
@require_role('student')
def clear_history():
    path = get_history_path(session['user_id'])
    if os.path.exists(path):
        os.remove(path)
    return redirect(url_for('student_dashboard'))

# ================================================================
# API: MODEL INFO
# ================================================================
@app.route('/api/model-info')
@login_required
def model_info():
    return jsonify({
        'features': FEATURE_COLS,
        'comparison': model_comparison,
    })

# ================================================================
# MAIN
# ================================================================
if __name__ == '__main__':
    print("=" * 60)
    print("  HE THONG DU DOAN DIEM SO HOC SINH (ANN MODEL)")
    print("=" * 60)
    print(f"  ANN: MSE = {model_comparison['ann']['mse']}")
    print(f"  ANN: R2 = {model_comparison['ann']['r2']}")
    print(f"  Features: {len(FEATURE_COLS)} columns")
    print("=" * 60)
    print("  Tai khoan demo:")
    print("    Giao vien: teacher / teacher123")
    print("    Hoc sinh:  <bat ky MSSV> / student123")
    print("=" * 60)
    print("  Truy cap: http://127.0.0.1:5000")
    print("=" * 60)
    app.run(debug=True, port=5000)