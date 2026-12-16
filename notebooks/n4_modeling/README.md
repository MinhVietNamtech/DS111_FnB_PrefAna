# n4_modeling – Mô hình

Hai mô hình dự đoán `preference_level` (low / moderate / high) trên cùng dữ liệu và cùng quy trình:

| Script | Mô hình | Vai trò |
|---|---|---|
| `train_logistic_regression.py` | Logistic Regression đa lớp (Elastic-net) | Mô hình truyền thống, dễ diễn giải (hệ số), làm mốc so sánh |
| `train_xgboost.py` | XGBoost | Mô hình hộp đen, độ chính xác cao hơn |
| `modeling_utils.py` | — | Phần dùng chung: đường dẫn mặc định, `FEATURE_GROUPS`, đọc dữ liệu, đánh giá, tầm quan trọng theo nhóm, biểu đồ, lưu kết quả |

Quy trình của mỗi script:

1. Tối ưu siêu tham số bằng `RandomizedSearchCV` (Stratified 5-fold, chỉ số macro-F1) trên tập train.
2. Dự đoán và đánh giá trên tập test: accuracy, precision, recall, F1, ma trận nhầm lẫn.
3. Tính mức đóng góp của từng đặc trưng (mean |SHAP| trên tập test) và cộng theo **15 nhóm đặc trưng**.

## Cài đặt và chạy (từ thư mục `notebooks/`)

```bash
pip install xgboost        # chưa có trong requirements.txt
python n4_modeling/train_logistic_regression.py
python n4_modeling/train_xgboost.py
# tùy chọn chung: --train <file.csv> --test <file.csv> --n_iter 40 --out_dir <thư mục>
# riêng logistic regression: --keep_all (không bỏ các cột trùng thông tin)
```

| Tham số | Mặc định |
|---|---|
| `--train`, `--test` | `FnB/data_processed/{train,test}/*_reduced.csv` (đã scale) |
| `--n_iter` | 30 tổ hợp siêu tham số (mỗi script khoảng 4–5 phút) |
| `--out_dir` | `notebooks/data/modeling/logistic_regression` hoặc `.../xgboost` |

## Logistic Regression

* Siêu tham số: `C` (log-uniform 0.001–100), `l1_ratio` (0 = L2, 1 = L1, giữa = Elastic-net), `class_weight` (None / balanced); solver `saga`.
* Mặc định bỏ các cột trùng thông tin hoàn toàn (`LINEAR_DROP`): `Price_range` (= `Max_Price` − `Min_Price`) và các cột `City_*` (lồng trong `District_*`, mỗi quận thuộc đúng một tỉnh). Nếu giữ, hệ số bị chia cho các cột trùng và khó diễn giải.
* Tầm quan trọng là SHAP tuyến tính: `w_kj × (x_j − trung bình train của x_j)` trên thang log-odds của lớp k, cùng đơn vị với SHAP của XGBoost nên so sánh được giữa hai mô hình. `feature_importance.csv` có thêm hệ số của từng lớp (`coef_low`, `coef_moderate`, `coef_high`) và cột `zero_coef` (đặc trưng bị L1 loại).
* Hệ số của mô hình softmax chỉ có ý nghĩa tương đối giữa các lớp: hệ số dương ở `coef_high` nghĩa là đặc trưng tăng thì khả năng thuộc lớp high tăng so với hai lớp còn lại.

## Kết quả (mỗi thư mục output)

| File | Nội dung |
|---|---|
| `model.joblib` (LR) / `model.json` (XGBoost) | Mô hình đã huấn luyện |
| `best_params.json` | Siêu tham số tốt nhất |
| `metrics.json` | F1 trên cross-validation, train và test; báo cáo từng lớp; ma trận nhầm lẫn |
| `test_predictions.csv` | Nhãn thật, nhãn dự đoán và xác suất từng lớp |
| `feature_groups.csv` | Đặc trưng → nhóm (tên tiếng Anh và tiếng Việt, kiểu dữ liệu) |
| `feature_importance.csv`, `group_importance.csv` | Mean \|SHAP\| theo từng đặc trưng và theo từng nhóm |
| `logistic_regression_summary.png` / `xgboost_summary.png` | Biểu đồ tầm quan trọng theo nhóm và ma trận nhầm lẫn |

## Nhóm đặc trưng

Location · Administrative area · Pricing · Operating hours · Menu composition · Dietary focus · Services & amenities · Vietnamese cuisine · Asian cuisines · Western cuisines · International / other styles · Casual & street dining · Full-service dining · Café & bakery · Online / other type.

Danh sách cột của từng nhóm nằm trong `FEATURE_GROUPS` ở `modeling_utils.py` (dùng chung cho cả hai mô hình). Tên kết thúc bằng `*` là tiền tố: nhóm **Administrative area** gồm mọi cột `City_*`, `District_*` (số cột phụ thuộc dữ liệu train) cùng `Ward_freq`, `Has_ward`; nhóm **Location** chỉ có tọa độ `Latitude`, `Longitude`. Nếu thêm cột mới vào dữ liệu, cần xếp cột đó vào một nhóm, nếu không script sẽ báo lỗi.
