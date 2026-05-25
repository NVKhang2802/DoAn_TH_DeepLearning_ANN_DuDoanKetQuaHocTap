# 🎓 Ứng Dụng Dự Đoán Điểm Số Học Sinh Bằng Deep Learning (ANN)

Dự án phát triển ứng dụng web dựa trên Trí Tuệ Nhân Tạo (AI) nhằm hỗ trợ dự đoán điểm tổng kết và kết quả học tập của sinh viên. Hệ thống được tích hợp mô hình Mạng thần kinh nhân tạo (Artificial Neural Network - ANN) để tính toán, đồng thời đưa ra các cảnh báo, tư vấn cải thiện điểm số.

## 📂 Cây Thư Mục & Chức Năng

```text
e:\TH DeepLearning\DoAn_DeepLearning_BT1_DT1\UngDungDuDoanDiemSo/
├── app/                        # Thư mục chứa mã nguồn ứng dụng web Flask
│   ├── main.py                 # File chính xử lý routing, logic API, nạp mô hình ANN và phân quyền
│   ├── static/
│   │   └── style.css           # CSS quy định giao diện (Glassmorphism design, responsive, animations)
│   └── templates/              # Thư mục chứa các giao diện HTML (Jinja2)
│       ├── base.html           # Layout giao diện chung (sidebar, topbar) dùng cho mọi trang
│       ├── login.html          # Trang đăng nhập cho Giáo viên và Học sinh
│       ├── student_dashboard.html # Bảng điều khiển Học sinh: Nơi nhập liệu dự đoán (What-if analysis)
│       ├── student_result.html # Trang hiển thị kết quả: Điểm dự đoán, Xếp loại, Tư vấn cải thiện
│       ├── teacher_dashboard.html # Bảng điều khiển Giáo viên: Thống kê tổng quan & upload dự đoán hàng loạt (Batch)
│       └── teacher_students.html  # Trang hiển thị danh sách toàn bộ học sinh và cảnh báo điểm thấp
├── data/                       # Thư mục lưu trữ dữ liệu
│   ├── raw/                    # Dữ liệu thô gốc từ các nguồn thu thập
│   ├── processed/              # Dữ liệu đã qua tiền xử lý, làm sạch và chia tách (Train/Val/Test)
│   └── batch_result.json       # Lưu trữ tạm thời kết quả dự đoán hàng loạt
├── docs/                       # Chứa các tài liệu, báo cáo, và slide thuyết trình của đồ án
├── models/                     # Thư mục lưu trữ các mô hình Machine Learning/Deep Learning
│   ├── ann_model.keras         # Mô hình Deep Learning ANN chính thức dùng để dự đoán điểm
│   ├── feature_columns.json    # Danh sách thứ tự các biến độc lập đầu vào
│   ├── model_comparison.json   # Thống kê so sánh hiệu năng các mô hình
│   └── scaler.pkl              # Bộ StandardScaler dùng để chuẩn hóa dữ liệu trước khi đưa vào mạng
├── notebooks/                  # Các file Jupyter Notebook (Khám phá dữ liệu, thử nghiệm ý tưởng)
├── scripts/                    # Thư mục chứa các script độc lập để chạy ngầm
│   ├── preprocess_data.py      # Mã nguồn làm sạch dữ liệu, xử lý Outlier/Missing, tách dữ liệu
│   └── train_model.py          # Mã nguồn định nghĩa kiến trúc ANN, huấn luyện (Train) và lưu mô hình
├── Implementation_Plan.md      # Tài liệu kế hoạch phát triển hệ thống ban đầu
├── Refactoring_Report_ANN.md   # Báo cáo các bước tái cấu trúc từ ML truyền thống sang Deep Learning
├── README.md                   # File giới thiệu và hướng dẫn tổng quan về dự án (File bạn đang đọc)
└── requirements.txt            # Danh sách các thư viện Python (Dependencies) cần cài đặt
```

## 📥 Input & 📤 Output của Bài Toán

### Input (Đầu vào)
Mô hình yêu cầu 4 tham số chính (features) liên quan mật thiết đến quá trình học tập thực tế của sinh viên:
1. **Điểm giữa kỳ** (`midterm_score`): Thang điểm từ 0 - 10.
2. **Số buổi nghỉ** (`absences`): Số lượng từ 0 - 20 buổi.
3. **Điểm bài tập** (`homework_score`): Thang điểm từ 0 - 10.
4. **Mức độ tham gia** (`participation_level`): Đánh giá thái độ trên lớp, thang điểm từ 0 - 10.

### Output (Đầu ra)
Từ các đầu vào trên, hệ thống trả về:
1. **Điểm tổng kết dự đoán**: Một giá trị hồi quy liên tục, được chuẩn hóa ở thang từ `0 - 10`.
2. **Xếp loại Học lực & Trạng thái**: Phân loại Đậu / Rớt và học lực (Giỏi, Khá, Trung Bình, Yếu, Kém) dựa trên mức điểm tổng kết dự đoán.
3. **Phân tích môn yếu & Lộ trình**: Tự động phát hiện điểm thành phần < 5.0 hoặc vắng mặt > 5 buổi để cảnh báo người học.

## 🔄 Những Thay Đổi & Tái Cấu Trúc (Refactoring) Từ Khi Bắt Đầu
Từ phiên bản đầu tiên của đồ án đến nay, dự án đã trải qua các đợt nâng cấp quan trọng sau:

1. **Chuyển đổi Mô hình AI:** Nâng cấp từ các thuật toán Machine Learning cổ điển (Multiple Linear Regression, LightGBM) lên sử dụng kiến trúc mạng nơ-ron nhân tạo **Deep Learning (ANN)** bằng thư viện TensorFlow/Keras.
2. **Chuẩn hóa Features:** Lược bỏ các biến rườm rà (boolean feature engineering do Apriori tạo ra) và tập trung nghiêm ngặt vào 4 đặc trưng liên tục, sát thực tế với các trường đại học tại Việt Nam (thang điểm 10).
3. **Nâng cấp Backend Logic:** Backend Flask được viết lại để thêm chức năng giới hạn (clip) dữ liệu đầu vào chống số âm và giá trị ngoại lai, bảo vệ luồng dữ liệu trước khi đưa vào mạng ANN. Thêm tính năng suy diễn logic ánh xạ từ điểm hồi quy ra phân loại Đậu/Rớt.
4. **Hệ Thống Phân Quyền Mới:** Áp dụng hệ thống phân quyền 2 lớp rõ rệt: **Giáo viên** (Có quyền xem toàn bộ sinh viên, theo dõi cảnh báo học tập, chạy dự đoán Batch) và **Học sinh** (Có quyền nhập liệu cá nhân hóa, xem kết quả dự đoán và tư vấn lộ trình học).
5. **Thiết kế Giao diện UI/UX:** Cập nhật lại giao diện, thay các thanh trượt bằng ô nhập liệu chính xác. Chuyển đổi giao diện sang hệ sinh thái Glassmorphism tối màu chuyên nghiệp. Các trang của giáo viên được tích hợp các biểu đồ đánh giá và bảng tính rõ ràng.

## 🧠 Chi Tiết Kỹ Thuật (Dành cho Báo Cáo)
Để hỗ trợ việc sinh báo cáo Word bằng AI chi tiết nhất, dưới đây là các thông số kỹ thuật cốt lõi của dự án:

1. **Công Nghệ Tích Hợp (Tech Stack):**
   - **Môi trường:** Python 3.9+
   - **Frontend:** HTML5, CSS3 (Vanilla với kiến trúc Glassmorphism), Jinja2 Templating.
   - **Backend:** Flask Framework (Python).
   - **AI/Machine Learning:** `tensorflow`/`keras` cho Deep Learning, `scikit-learn` cho tiền xử lý, `pandas` & `numpy` cho xử lý dữ liệu.

2. **Quy Trình Tiền Xử Lý Dữ Liệu (`preprocess_data.py`):**
   - **Xử lý Missing Values:** Sử dụng `KNNImputer` (K-Nearest Neighbors).
   - **Phát hiện Outlier:** Gom cụm `K-Means` và loại bỏ bằng khoảng cách.
   - **Chuẩn hóa (Scaling):** `StandardScaler` đưa dữ liệu về phân phối chuẩn để hội tụ tối ưu.
   - **Chia tách tập dữ liệu:** Tỷ lệ 60% Train, 20% Validation, và 20% Test.

3. **Kiến Trúc Mạng Nơ-ron Nhân Tạo - ANN (`train_model.py`):**
   - **Lớp Input:** 4 node tương ứng 4 đặc trưng liên tục.
   - **Các Lớp Ẩn (Hidden Layers):** 3 lớp `Dense` theo thứ tự kích thước giảm dần (32 -> 16 -> 8 nodes). Hàm kích hoạt (Activation) là `ReLU` (Rectified Linear Unit).
   - **Lớp Output:** 1 node duy nhất, dùng hàm kích hoạt `Linear` (cho bài toán Hồi quy - Regression).
   - **Tối ưu Huấn luyện:**
     - Optimizer: `Adam`.
     - Loss Function: `Mean Squared Error` (MSE).
     - Metrics: `MAE` và `R-squared` (R²).
     - Cơ chế phòng ngừa overfitting: `EarlyStopping` (theo dõi val_loss).

## 🚀 Hướng Dẫn Cài Đặt & Chạy Ứng Dụng (Demo)

### Yêu Cầu Hệ Thống
Đảm bảo máy tính đã được cài đặt Python (từ phiên bản 3.9 trở lên).

### Bước 1: Cài Đặt Thư Viện
Mở Terminal/Command Prompt, trỏ đường dẫn tới thư mục gốc của dự án `UngDungDuDoanDiemSo` và chạy lệnh sau để cài đặt tất cả các dependencies:
```bash
pip install -r requirements.txt
```

### Bước 2: Chạy Ứng Dụng Flask
Tiếp tục trong môi trường Terminal, khởi động ứng dụng web bằng câu lệnh:
```bash
python app/main.py
```
Sau đó, mở trình duyệt web và truy cập vào: **`http://127.0.0.1:5000`**

### Thông Tin Đăng Nhập (Demo Hardcode)
Hệ thống sử dụng các tài khoản hardcode thuận tiện cho việc trình bày đồ án:
- **Tài khoản Giáo viên:** `teacher` (hoặc `giaovien` / `admin`) | Mật khẩu: `teacher123`
- **Tài khoản Học sinh:** `<nhập_mã_số_sinh_viên_bất_kỳ>` | Mật khẩu: `student123`