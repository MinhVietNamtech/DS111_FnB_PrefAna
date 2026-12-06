# n2_data_cleaning_and_imputation – Làm sạch & tiền xử lý

Biến file `D`/`C` đã cào thành tập train/test sẵn sàng cho mô hình. Thư mục này cũng tạo tập test mới từ dữ liệu cào thêm và chuẩn bị dữ liệu demo.

## Các file

| File | Vai trò |
|---|---|
| `cleaning.py` | Chuẩn hóa chữ, loại loại hình ngoài F&B, lọc quán trùng (4 lớp), xử lý ngoại lai giá bằng IQR (kẹp về ngưỡng) |
| `imputation.py` | Điền khuyết Cuisines, Style, Type, giá, giờ mở cửa; gồm `LocationModeImputer` và `HierarchicalModeImputer` (học trên train) |
| `feature_engineering.py` | Chấm điểm bình luận bằng PhoBERT; tách địa chỉ; tạo đặc trưng giá và giờ; mã hóa Style, Type, Cuisines |
| `utils.py` | Gộp Shopee + Foody (`combine_shopee_foody`), gán nhãn (`LabelProcessor`), các hàm phụ trợ |
| `preprocess_pipeline.py` | **Script chạy toàn bộ quy trình** (4 lệnh bên dưới) |

## Các lệnh (chạy từ thư mục `notebooks/`)

```bash
python n2_data_cleaning_and_imputation/preprocess_pipeline.py <lệnh> [tham số]
```

| Lệnh | Việc thực hiện | Kết quả (trong `FnB/`) |
|---|---|---|
| `combine --ids 233 234` (hoặc `--all`) | Gộp file Foody và Shopee cùng số hiệu, chấm điểm bình luận bằng PhoBERT | `data_raw/sp_fd_csv/D{n}.csv` |
| `build` | Đọc mọi file `sp_fd` → chia train/test 80/20 (`random_state=42`) → tính ngưỡng q1, q2 trên train và gán nhãn low / moderate / high → làm sạch → điền khuyết → tạo đặc trưng → scaling | `data_raw/{train,test}/*_raw.csv`, `*_cleaned.csv`; `data_processed/{train,test}/*_{unscaled,scaled,reduced}.csv`; `artifacts/preprocessor.joblib` |
| `test --ids 233` | Tạo tập test mới từ file vừa cào: gộp, gán nhãn bằng q1/q2 của train, **bỏ quán đã có trong train/test**, xử lý bằng tham số đã học | `data_raw/test_new/`, `data_processed/test_new/test_new_*.csv` |
| `demo` | Nhập tay thông tin quán qua terminal (hoặc `--input_csv <file>`) → dữ liệu sẵn sàng để phân loại | `data_processed/demo/demo_*.csv` |

Dùng trong notebook:

```python
from n2_data_cleaning_and_imputation.preprocess_pipeline import preprocess_samples
res = preprocess_samples([{"Restaurant Name": "...", "Address": "..., Quận 1, TP. HCM", ...}])
res["reduced"]   # đầu vào cho mô hình
```

## Ba phiên bản dữ liệu đã xử lý

| File | Nội dung | Dùng cho |
|---|---|---|
| `*_unscaled.csv` | Giá trị thật (VND, giờ, tọa độ), nhãn dạng chữ | EDA, kiểm định thống kê |
| `*_scaled.csv` | RobustScaler cho cột lệch, MinMaxScaler cho tọa độ, nhãn dạng chữ | Tham khảo |
| `*_reduced.csv` | Bản scaled bỏ cột `Avg_Price`, nhãn dạng số (0 = low, 1 = moderate, 2 = high) | Huấn luyện mô hình |

## Lưu ý

- Chạy `build` trước `test`/`demo`. Nếu chưa có `artifacts/preprocessor.joblib`, hai lệnh này sẽ tự chạy `build`.
- `combine` dùng PhoBERT nên chạy chậm. Lệnh này **ghi đè** file `sp_fd` cùng số hiệu, và `build` sẽ đưa mọi file `sp_fd` vào dữ liệu, làm **thay đổi tập train/test**.
