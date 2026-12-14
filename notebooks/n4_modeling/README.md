# n4_modeling – Mô hình

## `train_xgboost.py`

Huấn luyện **XGBoost** dự đoán `preference_level` (low / moderate / high):

1. Tối ưu siêu tham số bằng `RandomizedSearchCV` (Stratified 5-fold, chỉ số macro-F1) trên tập train.
2. Dự đoán và đánh giá trên tập test: accuracy, precision, recall, F1, ma trận nhầm lẫn.
3. Tính mức đóng góp của từng đặc trưng (SHAP có sẵn trong XGBoost) và cộng theo **15 nhóm đặc trưng**.

### Cài đặt và chạy (từ thư mục `notebooks/`)

```bash
pip install xgboost        # chưa có trong requirements.txt
python n4_modeling/train_xgboost.py
python n4_modeling/train_xgboost.py --train <file.csv> --test <file.csv> --n_iter 40 --out_dir <thư mục>
```

| Tham số | Mặc định |
|---|---|
| `--train`, `--test` | `FnB/data_processed/{train,test}/*_reduced.csv` |
| `--n_iter` | 30 tổ hợp siêu tham số (khoảng 5 phút) |
| `--out_dir` | `notebooks/data/modeling/xgboost` |

### Kết quả

| File | Nội dung |
|---|---|
| `model.json`, `best_params.json` | Mô hình đã huấn luyện và siêu tham số tốt nhất |
| `metrics.json` | F1 trên cross-validation, train và test; báo cáo từng lớp; ma trận nhầm lẫn |
| `test_predictions.csv` | Nhãn thật, nhãn dự đoán và xác suất từng lớp |
| `feature_groups.csv` | Đặc trưng → nhóm (tên tiếng Anh và tiếng Việt, kiểu dữ liệu) |
| `feature_importance.csv`, `group_importance.csv` | Mean \|SHAP\| theo từng đặc trưng và theo từng nhóm |
| `xgboost_summary.png` | Biểu đồ tầm quan trọng theo nhóm và ma trận nhầm lẫn |

### Nhóm đặc trưng

Location · Administrative area · Pricing · Operating hours · Menu composition · Dietary focus · Services & amenities · Vietnamese cuisine · Asian cuisines · Western cuisines · International / other styles · Casual & street dining · Full-service dining · Café & bakery · Online / other type.

Danh sách cột của từng nhóm nằm trong `FEATURE_GROUPS` ở đầu file. Tên kết thúc bằng `*` là tiền tố: nhóm **Administrative area** gồm mọi cột `City_*`, `District_*` (số cột phụ thuộc dữ liệu train) cùng `Ward_freq`, `Has_ward`; nhóm **Location** chỉ còn tọa độ `Latitude`, `Longitude`. Nếu thêm cột mới vào dữ liệu, cần xếp cột đó vào một nhóm, nếu không script sẽ báo lỗi.
