# n1_data_collection – Thu thập dữ liệu

Cào **thông tin quán** (file `D`) và **bình luận** (file `C`) từ Foody và ShopeeFood.

## Các file

| File | Vai trò |
|---|---|
| `crawl_foody.py` | Script cào Foody: lấy link quán từ trang tìm kiếm, sau đó cào song song |
| `foody_opt_v14.py` | Thư viện dùng cho `crawl_foody.py`: đăng nhập, lưu cookie, pool trình duyệt, checkpoint |
| `crawl_shopee.py` | Script cào ShopeeFood: lấy link qua các trang kết quả, sau đó cào từng quán |
| `shopee_tools.py` | Các hàm cào ShopeeFood (`get_data`, ghi/đọc file link, giả lập thao tác người dùng) |

## Yêu cầu

- Google Chrome và `selenium`.
- Foody cần tài khoản: đặt biến môi trường `FOODY_EMAIL` và `FOODY_PASS`.

## Cách chạy (từ thư mục `notebooks/`)

```bash
python n1_data_collection/crawl_foody.py --foody_url "<link tìm kiếm Foody>" --limit 300
python n1_data_collection/crawl_shopee.py --shopee_url "<link tìm kiếm ShopeeFood>" --limit 300 --output_index 233
```

| Tham số | Ý nghĩa |
|---|---|
| `--limit` | Số quán tối đa cần cào |
| `--output_index` | Số hiệu file đầu ra `D{n}.csv` / `C{n}.csv`. Foody: mặc định là số kế tiếp chưa dùng. Shopee: bắt buộc |
| `--overwrite` | Cho phép ghi đè file `D{n}`/`C{n}` đã tồn tại |
| `--max_workers` (Foody) | Số luồng cào song song (mặc định 6) |
| `--skip_links` (Shopee) | Bỏ bước lấy link, dùng lại `link_shopee.txt` có sẵn |

## Kết quả

| Nguồn | Thư mục |
|---|---|
| Foody | `FnB/data_raw/foody_csv/D/D{n}.csv`, `C/C{n}.csv` (kèm checkpoint và cookie) |
| ShopeeFood | `FnB/data_raw/shopee_csv/D/D{n}.csv`, `C/C{n}.csv` (kèm file tạm `Dtmp.csv`, `Ctmp.csv`) |
| Danh sách link | `FnB/data_raw/txt/link_food_hcm.txt`, `link_shopee.txt` |

## Lưu ý

- Hai script báo lỗi và dừng nếu `D{n}` đã tồn tại. **Notebook không ghi đè**, nên hãy đặt số hiệu chưa dùng (từ 233 trở lên) và tránh các số đã có trong `FnB/data_raw/sp_fd_csv` (ví dụ 1000).
- Bước tiếp theo: n2, với lệnh `combine` hoặc `test`.
