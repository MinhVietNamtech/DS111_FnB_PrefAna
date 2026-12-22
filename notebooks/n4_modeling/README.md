# n4_modeling – Mô hình

Bốn mô hình dự đoán `preference_level` (low / moderate / high) trên cùng dữ liệu và cùng quy trình:

| Script | Mô hình | Vai trò |
|---|---|---|
| `train_logistic_regression.py` | Logistic Regression đa lớp (Elastic-net) | Mô hình truyền thống, dễ diễn giải (hệ số), làm mốc so sánh |
| `train_svm.py` | SVM (kernel RBF / đa thức) | Ranh giới phi tuyến dựa trên khoảng cách, đứng giữa mô hình tuyến tính và mô hình cây |
| `train_random_forest.py` | Random Forest | Mô hình hộp đen dạng bagging, so sánh với boosting |
| `train_xgboost.py` | XGBoost | Mô hình hộp đen dạng boosting |
| `modeling_utils.py` | — | Phần dùng chung: đường dẫn mặc định, `FEATURE_GROUPS`, đọc dữ liệu, đánh giá, tầm quan trọng theo nhóm, biểu đồ, lưu kết quả |

Quy trình của mỗi script:

1. Tối ưu siêu tham số bằng `RandomizedSearchCV` (Stratified 5-fold, chỉ số macro-F1) trên tập train.
2. Dự đoán và đánh giá trên tập test: accuracy, precision, recall, F1, ma trận nhầm lẫn.
3. Tính mức đóng góp của từng đặc trưng (mean |SHAP| trên tập test) và theo **15 nhóm đặc trưng**. Tầm quan trọng của nhóm tính giống biểu đồ waterfall: với mỗi quán, cộng SHAP có dấu của các đặc trưng trong nhóm, rồi lấy trung bình trị tuyệt đối trên các quán. Cách này không thổi phồng nhóm có nhiều cột one-hot (`City_*`, `District_*`); kết quả cách cũ (cộng mean |SHAP| của từng đặc trưng) giữ ở cột `sum_abs_shap_total` để đối chiếu.

## Cài đặt và chạy (từ thư mục `notebooks/`)

```bash
pip install xgboost shap   # chưa có trong requirements.txt (shap dùng cho Random Forest)
python n4_modeling/train_logistic_regression.py
python n4_modeling/train_svm.py
python n4_modeling/train_random_forest.py
python n4_modeling/train_xgboost.py
# tùy chọn chung: --train <file.csv> --test <file.csv> --n_iter 40 --out_dir <thư mục>
# riêng logistic regression: --keep_all (không bỏ các cột trùng thông tin)
# riêng svm: --shap_sample 200 (số quán test dùng tính SHAP; 0 = toàn bộ), --n_background 100 (số quán train làm nền SHAP)
# riêng random forest: --shap_sample 1000 (số quán test dùng tính SHAP; 0 = toàn bộ)
```

| Tham số | Mặc định |
|---|---|
| `--train`, `--test` | `FnB/data_processed/{train,test}/*_reduced.csv` (đã scale) |
| `--n_iter` | 30 tổ hợp siêu tham số (khoảng 4–5 phút; Random Forest khoảng 10 phút) |
| `--out_dir` | `notebooks/data/modeling/logistic_regression`, `.../svm`, `.../random_forest` hoặc `.../xgboost` |

## Logistic Regression

* Siêu tham số: `C` (log-uniform 0.001–100), `l1_ratio` (0 = L2, 1 = L1, giữa = Elastic-net), `class_weight` (None / balanced); solver `saga`.
* Mặc định bỏ các cột trùng thông tin hoàn toàn (`LINEAR_DROP`): `Price_range` (= `Max_Price` − `Min_Price`) và các cột `City_*` (lồng trong `District_*`, mỗi quận thuộc đúng một tỉnh). Nếu giữ, hệ số bị chia cho các cột trùng và khó diễn giải.
* Tầm quan trọng là SHAP tuyến tính: `w_kj × (x_j − trung bình train của x_j)` trên thang log-odds của lớp k, cùng đơn vị với SHAP của XGBoost nên so sánh được giữa hai mô hình. `feature_importance.csv` có thêm hệ số của từng lớp (`coef_low`, `coef_moderate`, `coef_high`) và cột `zero_coef` (đặc trưng bị L1 loại).
* Hệ số của mô hình softmax chỉ có ý nghĩa tương đối giữa các lớp: hệ số dương ở `coef_high` nghĩa là đặc trưng tăng thì khả năng thuộc lớp high tăng so với hai lớp còn lại.

## SVM

* Siêu tham số: `C` (6 mức log từ 0.001 đến 100), `kernel` (`rbf` / `poly`), `degree` (3–5, chỉ có tác dụng với `poly`), `shrinking`. Bước tìm kiếm dùng `SVC` không bật xác suất cho nhanh (`refit=False`); sau đó mô hình được huấn luyện lại một lần với bộ tham số tốt nhất và `probability=True` (Platt scaling, có kiểm định chéo nội bộ) để có `predict_proba` cho đánh giá và SHAP.
* Bộ tham số tốt nhất hiện tại (`best_params.json`): kernel RBF, `C` = 1.
* Dùng đủ 121 đặc trưng, không bỏ cột như Logistic Regression.
* Tầm quan trọng: permutation SHAP trên `predict_proba` (**thang xác suất**, giống Random Forest), nền là 100 quán train, tính trên mẫu phân tầng 200 quán test (`--shap_sample`) vì permutation explainer với SVM chạy chậm (khoảng 10 giây cho mỗi quán khi vẽ waterfall).

## Random Forest

* Siêu tham số: `n_estimators`, `criterion`, `max_depth` (8–20), `min_samples_leaf`, `max_features`, `max_samples`, `class_weight`. `max_depth` bị giới hạn vì cây mọc hết cỡ làm TreeSHAP chậm hàng chục lần (khoảng 6 phút cho 300 quán so với vài giây ở độ sâu 12) và dễ overfit.
* Tầm quan trọng: TreeSHAP (thư viện `shap`) trên mẫu phân tầng 1,000 quán của tập test. Random Forest của sklearn cho ra xác suất nên SHAP ở **thang xác suất**, khác thang log-odds của Logistic Regression và XGBoost: so sánh thứ hạng và tỷ lệ theo nhóm, không so sánh giá trị tuyệt đối. `feature_importance.csv` có thêm cột `mdi` (độ quan trọng giảm impurity có sẵn của sklearn, thiên vị biến liên tục) để đối chiếu.
* `model.joblib` khá lớn (khoảng 15 MB) nên không nên đưa lên git.

## Kết quả (mỗi thư mục output)

| File | Nội dung |
|---|---|
| `model.joblib` (LR, SVM, Random Forest) / `model.json` (XGBoost) | Mô hình đã huấn luyện |
| `best_params.json` | Siêu tham số tốt nhất |
| `metrics.json` | F1 trên cross-validation, train và test; báo cáo từng lớp; ma trận nhầm lẫn |
| `test_predictions.csv` | Nhãn thật, nhãn dự đoán và xác suất từng lớp |
| `feature_groups.csv` | Đặc trưng → nhóm (tên tiếng Anh và tiếng Việt, kiểu dữ liệu) |
| `feature_importance.csv`, `group_importance.csv` | Mean \|SHAP\| theo từng đặc trưng; theo từng nhóm là mean \|tổng SHAP của nhóm\| (cột `sum_abs_shap_total`: cách cũ) |
| `logistic_regression_summary.png` / `svm_summary.png` / `random_forest_summary.png` / `xgboost_summary.png` | Biểu đồ tầm quan trọng theo nhóm và ma trận nhầm lẫn |

## Nhóm đặc trưng

Location · Administrative area · Pricing · Operating hours · Menu composition · Dietary focus · Services & amenities · Vietnamese cuisine · Asian cuisines · Western cuisines · International / other styles · Casual & street dining · Full-service dining · Café & bakery · Online / other type.

Danh sách cột của từng nhóm nằm trong `FEATURE_GROUPS` ở `modeling_utils.py` (dùng chung cho cả bốn mô hình). Tên kết thúc bằng `*` là tiền tố: nhóm **Administrative area** gồm mọi cột `City_*`, `District_*` (số cột phụ thuộc dữ liệu train) cùng `Ward_freq`, `Has_ward`; nhóm **Location** chỉ có tọa độ `Latitude`, `Longitude`. Nếu thêm cột mới vào dữ liệu, cần xếp cột đó vào một nhóm, nếu không script sẽ báo lỗi.
