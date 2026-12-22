<div align="center">

# 📊 DS111 – Dự đoán mức độ ưa thích trong lĩnh vực nhà hàng F&B

### Thu thập dữ liệu F&B, phân tích và dự đoán mức độ ưa thích của khách hàng đối với quán ăn

**Môn học:** Phân tích dữ liệu (DS111)

**Giảng viên hướng dẫn:** Th.S. Phạm Thế Sơn

| Thành viên            | MSSV     |
| --------------------- | -------- |
| **Nguyễn Quang Minh** | 24521075 |
| **Trần Quang Minh**   | 24521087 |

</div>

---

## 📖 Tổng quan

Dự án thu thập thông tin quán ăn và bình luận từ **Foody** và **ShopeeFood** tại 6 tỉnh/thành phía Nam (TP.HCM, Bình Dương, Đồng Nai, Cần Thơ, Vũng Tàu, An Giang), sau đó:

- Xây dựng nhãn **mức độ ưa thích** (`low` / `moderate` / `high`) từ điểm đánh giá và cảm xúc bình luận;
- Tìm hiểu yếu tố nào liên quan đến mức ưa thích (EDA và kiểm định giả thuyết);
- Huấn luyện 4 mô hình dự đoán mức ưa thích từ thông tin bên ngoài của quán (vị trí, giá, loại hình, thực đơn, tiện ích, giờ mở cửa), kèm giải thích từng dự đoán bằng SHAP.

---

## 🔄 Pipeline

```text
 Foody + ShopeeFood
        │  1. Thu thập
        ▼
 File D (quán) + File C (bình luận)
        │  2. Gộp nguồn, chấm điểm bình luận, gán nhãn
        ▼
 Train 80% / Test 20%
        │  3. Làm sạch, điền khuyết, tạo đặc trưng (học trên train)
        ▼
 Dữ liệu sẵn sàng cho mô hình
        ├──► 4. EDA (train) ──► 6. Kiểm định giả thuyết (test)
        └──► 5. Mô hình hóa ──► giải thích SHAP ──► 7. Web demo
```

### 1. Thu thập dữ liệu · `notebooks/n1_data_collection/`

Cào danh sách quán theo khu vực và từ khóa, sau đó cào thông tin chi tiết và bình luận của từng quán. Mỗi lần cào tạo hai file cùng số hiệu:

- **`D{n}.csv`**: thông tin quán (tên, tọa độ, địa chỉ, loại hình, món, phong cách, giờ mở cửa, tiện ích, giá, điểm đánh giá).
- **`C{n}.csv`**: bình luận (người dùng, thời gian, điểm, nội dung).

Tổng cộng thu được **18,988 bản ghi quán** và **105,310 bình luận**.

### 2. Gộp nguồn và gán nhãn · `notebooks/n2_data_cleaning_and_imputation/`

- Chấm điểm cảm xúc từng bình luận bằng **PhoBERT**, kết hợp với điểm người dùng thành điểm của quán.
- Gộp dữ liệu Foody và ShopeeFood, bỏ quán trùng giữa hai nguồn và quán không có đánh giá. Còn **16,426 quán**.
- Chia train/test **80/20** (`random_state=42`).
- Gán nhãn theo **tam phân vị điểm của tập train**: low ≤ 3.5 < moderate ≤ 4.4 < high.

### 3. Làm sạch và tạo đặc trưng · `notebooks/n2_data_cleaning_and_imputation/`

Mọi tham số được **học trên train rồi áp dụng cho test**, nên test không làm rò rỉ thông tin vào bước tiền xử lý.

| Bước | Nội dung |
|---|---|
| Làm sạch | Chuẩn hóa chữ; tách địa chỉ thành tỉnh / quận / phường; bỏ loại hình ngoài F&B; lọc quán trùng; kẹp ngoại lai giá theo IQR từng quận |
| Điền khuyết | `Cuisines`, `Style`, `Type`, giá, giờ mở cửa, phường (dựa trên món, khu vực và tọa độ) |
| Tạo đặc trưng | Giá, giờ hoạt động, cơ cấu thực đơn, multi-hot loại hình / phong cách, mã hóa địa chỉ |
| Scaling | RobustScaler cho cột lệch, MinMaxScaler cho tọa độ, StandardScaler cho phần còn lại |

Kết quả: **9,768 quán train** và **2,827 quán test**, mỗi quán có **122 đặc trưng**.

| File | Dùng cho |
|---|---|
| `*_unscaled.csv` | EDA, kiểm định giả thuyết (giá trị thật) |
| `*_scaled.csv` | Tham khảo |
| `*_reduced.csv` | Huấn luyện mô hình (đã scale, bỏ `Avg_Price`, nhãn dạng số) |

### 4. Phân tích khám phá (EDA) · `notebooks/n3_exploratory_data_analysis/`

- `EDA_raw.ipynb`: chất lượng dữ liệu thô (file rỗng, dữ liệu thiếu, trùng lặp, bình luận ngắn).
- `EDA_preprocessed.ipynb`: phân phối đặc trưng, liên hệ với nhãn (Kruskal–Wallis, Chi-square, Cramér's V), tương quan, phân tích không gian. Phần cuối đề xuất các giả thuyết cho bước 6.

### 5. Mô hình hóa · `notebooks/n4_modeling/`

Bốn mô hình, mỗi mô hình được tối ưu siêu tham số bằng `RandomizedSearchCV` (Stratified 5-fold, macro-F1) trên train:

| Mô hình | Macro-F1 (test) |
|---|---|
| 🥇 Random Forest | **0.567** |
| XGBoost | 0.559 |
| SVM | 0.522 |
| Logistic Regression | 0.495 |

Mỗi mô hình kèm một **SHAP explainer** (cùng thang xác suất), dùng để tính tầm quan trọng theo 15 nhóm đặc trưng và vẽ biểu đồ waterfall giải thích từng quán. `error_analysis.md` phân tích các lỗi chung của bốn mô hình.

### 6. Kiểm định giả thuyết · `notebooks/n5_hypothesis_testing/`

Kiểm định các giả thuyết rút ra từ EDA trên **tập test**, có kiểm soát biến gây nhiễu (partial Spearman, Cochran–Mantel–Haenszel, hồi quy logistic thứ bậc) và hiệu chỉnh Holm:

| Mã | Giả thuyết | File |
|---|---|---|
| H1 | Mật độ quán cao đi kèm mức ưa thích thấp | `h1_density_test.py` |
| H2 | Quán chuyên món được ưa thích hơn quán đa dạng | `h2_specialization_test.py` |
| H4 | Giá khởi điểm thấp đi kèm mức ưa thích cao | `h4-h6.ipynb` |
| H5 | Hồ sơ thiếu thông tin bị đánh giá thấp hơn | `h4-h6.ipynb` |
| H6 | Quán bình dân châu Á / trà sữa được ưa thích hơn nhà hàng | `h4-h6.ipynb` |

### 7. Web demo · `demo/`

Ứng dụng **Gradio**: nhập thông tin quán (form, dòng CSV hoặc file CSV/Excel), chọn mô hình, xem xác suất ba mức ưa thích và biểu đồ waterfall cho từng quán.

---

## 🚀 Tái tạo kết quả

### 1. Cài đặt môi trường

Yêu cầu Python 3.12 trở lên (dự án dùng 3.13).

```bash
git clone https://github.com/MinhVietNamtech/DS111_FnB_PrefAna.git
cd DS111_FnB_PrefAna

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

> **Mọi lệnh bên dưới chạy từ thư mục `notebooks/`**, trừ web demo.

```bash
cd notebooks
```

Repo đã có sẵn dữ liệu thô đã gộp (`FnB/data_raw/sp_fd_csv/`) và dữ liệu đã xử lý (`FnB/data_processed/`). Muốn dùng lại dữ liệu này, bỏ qua bước 2 và 3.

### 2. (Tùy chọn) Thu thập dữ liệu mới

Cần Google Chrome. Foody yêu cầu tài khoản, khai báo qua biến môi trường:

```bash
export FOODY_EMAIL="..."         # Windows PowerShell: $env:FOODY_EMAIL="..."
export FOODY_PASS="..."

python n1_data_collection/crawl_foody.py  --foody_url "<link tìm kiếm Foody>"       --limit 300
python n1_data_collection/crawl_shopee.py --shopee_url "<link tìm kiếm ShopeeFood>" --limit 300 --output_index 233
```

Chọn `--output_index` chưa dùng (từ 233 trở lên) để không ghi đè dữ liệu gốc. Xem thêm `n1_data_collection/README.md`.

### 3. Xử lý dữ liệu

**a. Gộp nguồn và chấm điểm bình luận** (chỉ cần khi có dữ liệu mới cào; chạy chậm vì dùng PhoBERT):

```bash
python n2_data_cleaning_and_imputation/preprocess_pipeline.py combine --ids 233
```

**b. Tạo tập train/test** (chia, gán nhãn, làm sạch, điền khuyết, tạo đặc trưng, scaling):

```bash
python n2_data_cleaning_and_imputation/preprocess_pipeline.py build
```

Kết quả nằm trong `FnB/data_raw/{train,test}/`, `FnB/data_processed/{train,test}/` và `FnB/artifacts/preprocessor.joblib`.

> ⚠️ `build` **ghi đè** dữ liệu đã xử lý. Sau khi build lại, cần huấn luyện lại cả 4 mô hình. Nếu đã chạy `combine` với file mới, tập train/test cũng thay đổi.

Các lệnh khác của pipeline:

| Lệnh | Việc thực hiện |
|---|---|
| `test --ids 233` | Tạo tập test mới từ dữ liệu vừa cào, bỏ quán đã có trong train/test cũ |
| `demo` | Nhập tay thông tin quán qua terminal và tiền xử lý để dự đoán |

### 4. EDA

Mở và chạy lần lượt trong Jupyter / VS Code:

- `n3_exploratory_data_analysis/EDA_raw.ipynb`
- `n3_exploratory_data_analysis/EDA_preprocessed.ipynb`

### 5. Huấn luyện mô hình

```bash
python n4_modeling/train_logistic_regression.py
python n4_modeling/train_random_forest.py
python n4_modeling/train_xgboost.py
python n4_modeling/train_svm.py
```

| Tham số chung | Mặc định | Ý nghĩa |
|---|---|---|
| `--n_iter` | 30 | Số tổ hợp siêu tham số thử |
| `--shap_sample` | 1000 (SVM: 200) | Số quán test dùng tính SHAP; 0 = toàn bộ |
| `--n_background` | 100 | Số quán train làm nền cho SHAP explainer |
| `--out_dir` | `notebooks/data/modeling/<mô hình>/` | Thư mục kết quả |

Mỗi thư mục kết quả gồm mô hình, `explainer.joblib`, siêu tham số tốt nhất, chỉ số đánh giá, dự đoán trên test, tầm quan trọng đặc trưng và biểu đồ tổng hợp.

> ⏱️ SVM chậm nhất: bước SHAP mất khoảng 1 giờ với mặc định. Giảm `--shap_sample` hoặc `--n_background` để chạy nhanh hơn.

### 6. Kiểm định giả thuyết

```bash
python n5_hypothesis_testing/h1_density_test.py
python n5_hypothesis_testing/h2_specialization_test.py
```

Kết quả H1 và H2 được lưu trong `notebooks/data/hypothesis/`. H4–H6: mở và chạy `n5_hypothesis_testing/h4-h6.ipynb`.

### 7. Chạy web demo 🌐

Demo dùng mô hình và explainer với biểu đồ thác đổ (waterfall plot) để giải thích ảnh hưởng của nhóm đặc trưng đến kết quả dự đoán.
Truy cập trang web: [F&B Rating](https://huggingface.co/spaces/Shreacker/Restaurants-Rating)

---

## 📂 Cấu trúc thư mục

```text
.
├── FnB/
│   ├── data_raw/            # Dữ liệu thô: foody_csv/, shopee_csv/, sp_fd_csv/ (đã gộp), train/, test/
│   ├── data_processed/      # train/, test/: *_unscaled, *_scaled, *_reduced
│   └── artifacts/           # preprocessor.joblib
├── notebooks/
│   ├── n1_data_collection/            # Cào Foody, ShopeeFood
│   ├── n2_data_cleaning_and_imputation/  # Pipeline tiền xử lý
│   ├── n3_exploratory_data_analysis/  # EDA
│   ├── n4_modeling/                   # 4 mô hình, SHAP, phân tích lỗi
│   ├── n5_hypothesis_testing/         # Kiểm định giả thuyết
│   └── data/                          # Kết quả: modeling/, hypothesis/, analysis/
├── demo/                    # Web demo (Gradio)
└── requirements.txt
```

---

## 📜 License

Dự án phục vụ mục đích học tập trong môn DS111 – Trường Đại học Công nghệ Thông tin (UIT – VNUHCM).
