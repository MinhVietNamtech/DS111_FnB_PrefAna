"""
Pipeline xây dựng bộ dữ liệu F&B - phiên bản Python của instruction_list.ipynb, Phần II
(không gồm các ô EDA/thống kê và phần Modeling).

Các lệnh (chạy từ thư mục notebooks/):

    # I. Gộp dữ liệu Shopee + Foody theo số hiệu file và chấm điểm bình luận bằng PhoBERT
    #    (chỉ cần khi có file thô mới; FnB/data_raw/sp_fd_csv đã có sẵn kết quả cũ)
    python n2_data_cleaning_and_imputation/preprocess_pipeline.py combine --ids 1000 1001
    python n2_data_cleaning_and_imputation/preprocess_pipeline.py combine --all

    # I -> V. Gộp tất cả file sp_fd, chia train/test, tính ngưỡng q1/q2, gán nhãn,
    #         làm sạch, điền khuyết, tạo đặc trưng, scaling -> lưu dữ liệu + trạng thái pipeline
    python n2_data_cleaning_and_imputation/preprocess_pipeline.py build

    # Tạo tập test mới từ dữ liệu vừa cào (notebooks/data/data_raw/foody_csv & shopee_csv)
    python n2_data_cleaning_and_imputation/preprocess_pipeline.py test [--ids 71 1000]

    # Demo: nhập tay thông tin quán -> dữ liệu sẵn sàng để phân loại
    python n2_data_cleaning_and_imputation/preprocess_pipeline.py demo

Dữ liệu đầu vào lấy từ FnB/ (bộ dữ liệu gốc của đồ án); mọi kết quả ghi vào notebooks/data/.

Khác biệt có chủ đích so với notebook:
  * Avg_Price = (Min + Max) / 2 và Price_range = Max - Min (các file đã lưu trước đây dùng nhầm
    Min + Max/2 và Max - Min/2).
  * Mode theo khu vực để điền Style, Type, giờ mở/đóng cửa được học từ tập train rồi áp dụng cho
    tập test (notebook tính mode trên chính tập test).
  * Tập test mới (lệnh test) bỏ các quán đã có trong train/test cũ để tránh rò rỉ dữ liệu.
"""
import re
import sys
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from tqdm import tqdm

# Cho phép chạy trực tiếp file này: thêm thư mục notebooks/ vào sys.path
NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent
if str(NOTEBOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS_DIR))

from n2_data_cleaning_and_imputation.cleaning import (
    normalize_categorical_columns, remove_excluded_types, drop_duplicates_location, PriceOutlierHandler,
)
from n2_data_cleaning_and_imputation.imputation import (
    impute_cuisines_from_name, impute_missing_styles_overlap, impute_missing_cuisines,
    impute_missing_type, PriceImputer, LocationModeImputer, HierarchicalModeImputer,
)
from n2_data_cleaning_and_imputation.feature_engineering import (
    parse_address, create_price_features, extract_style_dish_map, encode_style,
    extract_cuisine_features, extract_type_price_map, encode_type, create_opening_hour_features,
    encode_binary_columns, modify_Type, DAY_COLS, BINARY_COLS,
)
from n2_data_cleaning_and_imputation.utils import (
    drop_selected_columns, label_annotating, LabelProcessor, combine_shopee_foody,
)

warnings.filterwarnings("ignore")

# ─── Đường dẫn mặc định ───────────────────────────────────────────────────────
REPO_DIR = NOTEBOOKS_DIR.parent                                   # DS108.Q21/
SOURCE_RAW = REPO_DIR / "FnB" / "data_raw"                        # dữ liệu gốc của đồ án (chỉ đọc)
OUT_DIR = NOTEBOOKS_DIR / "data"                                  # nơi ghi mọi kết quả
OUT_RAW = OUT_DIR / "data_raw"
OUT_PROCESSED = OUT_DIR / "data_processed"
ARTIFACT_PATH = OUT_DIR / "artifacts" / "preprocessor.joblib"

SOURCE_FOODY = SOURCE_RAW / "foody_csv"
SOURCE_SHOPEE = SOURCE_RAW / "shopee_csv"
SOURCE_SPFD = SOURCE_RAW / "sp_fd_csv"                            # kết quả gộp đã có
OUT_SPFD = OUT_RAW / "sp_fd_csv"                                  # kết quả gộp mới (lệnh combine)
NEW_FOODY = OUT_RAW / "foody_csv"                                 # dữ liệu cào mới (lệnh test)
NEW_SHOPEE = OUT_RAW / "shopee_csv"
NEW_SPFD = OUT_RAW / "test_new" / "sp_fd_csv"

TEST_SIZE, RANDOM_STATE = 0.2, 42
LABEL_COL = "preference_level"
LABEL_TO_INT = {"high": 2, "moderate": 1, "low": 0}

RAW_COLUMNS = [
    "RestaurantID", "Restaurant Name", "Latitude", "Longitude", "Address", "Type", "Cuisines",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Style",
    "Has_Online_delivery", "Has_Table_booking", "Has_Wifi", "Price",
    "Product_quality(10)", "Serving_quality(10)", "Interior_design(10)",
]
TEXT_COLS = ["Restaurant Name", "Address", "Type", "Cuisines", "Style", *DAY_COLS, "Price", *BINARY_COLS]
DROP_COLS = [
    "RestaurantID", "Restaurant Name", "Address", "Type", "Cuisines", *DAY_COLS, "Style",
    "Product_quality(10)", "Serving_quality(10)", "Interior_design(10)",
    "Price", "City", "District", "Local_address",
]
# Nhóm cột theo kiểu phân phối để scaling (như notebook)
COLS_SKEW = ["Avg_open_duration", "Avg_close_hour", "Avg_open_hour", "Cuisines_MainDish",
             "Cuisines_Beverage", "Cuisines_Dessert", "Cuisines_Snack", "Cuisines_VarietyScore",
             "Min_Price", "Max_Price", "Avg_Price", "Price_range"]
COLS_UNIFORM = ["Latitude", "Longitude"]
# Phân tích tương quan (|r| > 0.85) đề xuất bỏ Avg_Price & Price_range; nhóm chỉ bỏ Avg_Price
REDUCED_DROP = ["Avg_Price"]


def _as_text(df):
    """Cột chữ bỏ trống hoàn toàn (vd 1 mẫu demo) bị pandas coi là số; đổi sang object để điền chuỗi được."""
    for col in TEXT_COLS:
        if col in df.columns and df[col].isna().all():
            df[col] = df[col].astype(object)
    return df


def _save(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    tqdm.write(f"  -> {path}  ({df.shape[0]} dòng x {df.shape[1]} cột)")


def _file_ids(folder):
    folder = Path(folder) / "D"
    if not folder.is_dir():
        return set()
    return {int(f.stem[1:]) for f in folder.iterdir() if f.is_file() and f.stem[1:].isdigit()}


# ═══════════════════════════════════════════════════════════════════════════════
# I. PHÂN TÍCH BÌNH LUẬN ĐỂ GÁN NHÃN
# ═══════════════════════════════════════════════════════════════════════════════
def combine_files(ids, shopee_dir, foody_dir, out_dir):
    """Gộp dữ liệu Shopee + Foody cho từng số hiệu file và lưu D{id}.csv vào out_dir."""
    sp_ids, fd_ids = _file_ids(shopee_dir), _file_ids(foody_dir)
    results = {}
    for i in tqdm(ids, desc="Gộp Shopee + Foody", unit="file"):
        if i not in sp_ids and i not in fd_ids:
            tqdm.write(f"ID {i}: không có file D{i}.csv trong {shopee_dir} hoặc {foody_dir}, bỏ qua.")
            continue
        sp_fd = combine_shopee_foody(shopee_idx=i if i in sp_ids else None,
                                     foody_idx=i if i in fd_ids else None,
                                     shopee_dir=str(shopee_dir), foody_dir=str(foody_dir))
        if sp_fd is not None:
            _save(sp_fd, Path(out_dir) / f"D{i}.csv")
            results[i] = sp_fd
    return results


def load_combined(spfd_dirs):
    """Tổng hợp tất cả file sp_fd thành 1 DataFrame.
    Thứ tự file: sắp xếp theo tên (D1, D10, D100, D1000, D101, ...) - đúng thứ tự notebook đã đọc
    trên Windows, nhờ đó train_test_split(random_state=42) tái tạo đúng tập train/test cũ.
    Nếu cùng tên file có ở nhiều thư mục, file ở thư mục sau sẽ được dùng."""
    files = {}
    for d in spfd_dirs:
        d = Path(d)
        if d.is_dir():
            for f in d.iterdir():
                if f.is_file() and f.suffix.lower() == ".csv":
                    files[f.name] = f
    if not files:
        raise FileNotFoundError(f"Không tìm thấy file sp_fd nào trong {[str(d) for d in spfd_dirs]}")
    ordered = [files[name] for name in sorted(files, key=str.lower)]
    print(f"Tổng hợp {len(ordered)} file sp_fd.")
    return pd.concat([pd.read_csv(f) for f in tqdm(ordered, desc="Đọc file sp_fd", unit="file")], ignore_index=True)


def split_and_label(combined_df, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Chia train/test rồi gán nhãn: q1, q2 (quantile 1/3, 2/3 của điểm) chỉ tính trên tập train."""
    train_df, test_df = train_test_split(combined_df, test_size=test_size, shuffle=True, random_state=random_state)
    annotator = LabelProcessor(label_annotating_func=label_annotating)
    train_raw = annotator.fit_transform(train_df)
    test_raw = annotator.transform(test_df)
    return train_raw, test_raw, annotator.q1, annotator.q2


# ═══════════════════════════════════════════════════════════════════════════════
# III - V. LÀM SẠCH, ĐIỀN KHUYẾT, TẠO ĐẶC TRƯNG, SCALING
# ═══════════════════════════════════════════════════════════════════════════════
class FnBPreprocessor:
    """Học mọi thông số trên tập train (fit) rồi áp dụng cho tập khác (transform).
    mode: 'fit' (train) | 'eval' (test chia từ cùng bộ dữ liệu) | 'test' (test mới, bỏ quán đã thấy)
          | 'demo' (mẫu nhập tay)."""

    def __init__(self):
        self.q1 = self.q2 = None
        self.fitted = False

    # ---------- API công khai ----------
    def fit(self, train_raw, reference_raws=(), q1=None, q2=None):
        """Fit trên train_raw (đã gán nhãn). Trả về (train_cleaned, train_unscaled)."""
        self.q1, self.q2 = q1, q2
        train_unscaled, _, train_cleaned = self._process(train_raw, mode="fit")
        self._fit_scaler(train_unscaled)
        self.seen_shops = pd.concat([self._shop_keys(r) for r in [train_raw, *reference_raws]], ignore_index=True)
        self.fitted = True
        return train_cleaned, train_unscaled

    def transform(self, raw, mode="test"):
        """Trả về dict: cleaned, unscaled, scaled, reduced, info (bảng dễ đọc cho demo)."""
        if not self.fitted:
            raise RuntimeError("Pipeline chưa được fit. Hãy chạy lệnh 'build' trước.")
        unscaled, info, cleaned = self._process(raw, mode=mode)
        scaled, reduced = self.scale(unscaled)
        return {"cleaned": cleaned, "unscaled": unscaled, "scaled": scaled, "reduced": reduced, "info": info}

    def scale(self, unscaled):
        """V. Scaling: Robust cho cột lệch, MinMax cho tọa độ; reduced = bỏ cột tương quan cao, nhãn -> số."""
        if unscaled.empty:
            return unscaled.copy(), unscaled.drop(columns=REDUCED_DROP, errors="ignore")
        scaled_part = pd.DataFrame(self.scaler.transform(unscaled[self.scaling_cols]),
                                   columns=self.scaling_cols, index=unscaled.index)
        rest = [c for c in self.binary_label_cols if c in unscaled.columns]
        scaled = pd.concat([scaled_part, unscaled[rest]], axis=1)
        reduced = scaled.drop(columns=REDUCED_DROP)
        if LABEL_COL in reduced.columns:
            reduced[LABEL_COL] = reduced[LABEL_COL].map(LABEL_TO_INT).astype("int32")
        return scaled, reduced

    def label(self, combined_raw):
        """Gán nhãn dữ liệu mới bằng ngưỡng q1, q2 đã tính trên train."""
        annotator = LabelProcessor(label_annotating_func=label_annotating)
        annotator.q1, annotator.q2 = self.q1, self.q2
        return annotator.transform(combined_raw)

    # ---------- Các bước xử lý (đúng thứ tự notebook) ----------
    STAGES = 10
    BAR_DESC = {"fit": "Fit trên train", "eval": "Xử lý test", "test": "Xử lý test mới", "demo": "Demo"}

    def _process(self, raw, mode):
        """Chạy các bước xử lý với thanh tiến trình theo bước (ẩn ở chế độ demo vì chạy rất nhanh)."""
        bar = tqdm(total=self.STAGES, desc=self.BAR_DESC.get(mode, mode), unit="bước", disable=(mode == "demo"))

        def step(name):
            bar.set_postfix_str(name, refresh=False)
            bar.update(1)
        try:
            return self._process_steps(raw, mode, step)
        finally:
            bar.close()

    def _process_steps(self, raw, mode, step):
        fit = mode == "fit"
        df = raw.copy().reset_index(drop=True)
        for col in RAW_COLUMNS:                       # demo có thể thiếu cột thô
            if col not in df.columns:
                df[col] = np.nan
        has_label = LABEL_COL in df.columns
        empty = (pd.DataFrame(columns=self.feature_cols + ([LABEL_COL] if has_label else [])) if not fit else None,
                 pd.DataFrame(), pd.DataFrame())

        # ---- III. Data Cleaning ----
        df = normalize_categorical_columns(df, df.columns)            # chuẩn hóa định dạng chữ
        df = parse_address(df)                                        # tách Local_address, District, City
        step("Chuẩn hóa & tách địa chỉ")
        before = df
        df = remove_excluded_types(df, col="Type")                    # bỏ loại hình ngoài F&B
        if mode == "demo" and len(df) < len(before):
            removed = before[~before["Restaurant Name"].isin(df["Restaurant Name"])]["Restaurant Name"]
            tqdm.write(f"[!] Bỏ {len(removed)} quán có loại hình ngoài phạm vi F&B: {list(removed)}")
        if mode != "demo":                                            # lọc quán trùng 4 lớp
            df = drop_duplicates_location(df, name_col="Restaurant Name", lat_col="Latitude", lon_col="Longitude")
        if mode == "test":
            df = self._drop_seen(df)
        step("Lọc loại hình & quán trùng")
        if df.empty:
            tqdm.write("[!] Không còn dòng nào sau bước làm sạch.")
            return empty

        df = create_price_features(df)                                # trích xuất đặc trưng giá
        if fit:
            self.outlier_handler = PriceOutlierHandler(multiplier=1.5).fit(df)
        df = self.outlier_handler.transform(df)                       # xử lý outlier giá (IQR)
        cleaned = df.copy()                                           # = train_cleaned / test_cleaned
        step("Giá & ngoại lai")
        df = _as_text(df)

        # ---- IV. Missing-values imputing & Feature engineering ----
        # Style & Cuisines
        df = _as_text(impute_cuisines_from_name(df, name_col="Restaurant Name", cuisine_col="Cuisines"))
        if fit:
            self.style_dish_map, self.dish_freq, _ = extract_style_dish_map(df)
        df, _ = impute_missing_styles_overlap(df, self.style_dish_map)
        if fit:
            self.style_location = LocationModeImputer("Style").fit(df)
        df = self.style_location.transform(df)
        df, _ = impute_missing_cuisines(df, self.dish_freq)
        step("Điền Style & Cuisines")
        df = encode_style(df)                                         # multi-hot Style
        df = extract_cuisine_features(df)                             # nhóm món + chế độ ăn
        step("Mã hóa Style & Cuisines")

        # Type
        df = modify_Type(df)
        if fit:
            self.type_price_map, _, _ = extract_type_price_map(df)
        df, _ = impute_missing_type(df, type_price_map=self.type_price_map)
        if fit:
            self.type_location = LocationModeImputer("Type").fit(df)
        df = self.type_location.transform(df)
        df = encode_type(df, "Type", prefix="Type", drop_original=False)
        step("Điền & mã hóa Type")

        # Price
        if fit:
            self.price_imputer = PriceImputer(min_group_size=10).fit(df)
        df = self.price_imputer.transform(df)
        df["Avg_Price"] = (df["Min_Price"] + df["Max_Price"]) / 2
        df["Price_range"] = df["Max_Price"] - df["Min_Price"]
        df["Same_Min_Max"] = (df["Max_Price"] == df["Min_Price"]).astype(int)
        step("Điền giá")

        # Giờ mở cửa
        df = create_opening_hour_features(df)
        if fit:
            self.open_imputer = HierarchicalModeImputer("Avg_open_hour")
            self.close_imputer = HierarchicalModeImputer("Avg_close_hour")
            df = self.open_imputer.fit_transform(df)
            df = self.close_imputer.fit_transform(df)
        else:
            df = self.open_imputer.transform(df)
            df = self.close_imputer.transform(df)
        df["Avg_open_duration"] = abs(df["Avg_close_hour"] - df["Avg_open_hour"])
        step("Giờ mở cửa")

        # Latitude & Longitude: bỏ dòng thiếu (demo: lấy tâm khu vực)
        df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce").astype("float32")
        df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce").astype("float32")
        if fit:
            self._fit_centroids(df)
        if mode == "demo":
            df = self._fill_coordinates(df)
        df = df.dropna(subset=["Latitude"])

        # Nhị phân yes/no -> 1/0
        df = encode_binary_columns(df, binary_cols=BINARY_COLS)
        missing_bin = df[BINARY_COLS].isna().sum()
        if missing_bin.sum() > 0:
            tqdm.write(f"[!] Giá trị tiện ích không hợp lệ/thiếu được gán 0: {missing_bin[missing_bin > 0].to_dict()}")
            df[BINARY_COLS] = df[BINARY_COLS].fillna(0)

        step("Tọa độ & tiện ích")
        info = df[["Restaurant Name", "City", "District", "Type", "Style", "Cuisines", "Min_Price",
                   "Max_Price", "Avg_open_hour", "Avg_close_hour", "Latitude", "Longitude"]].copy()

        # Bỏ cột thừa, đưa nhãn về cuối, căn cột theo train, int64 -> int32
        df = drop_selected_columns(df, cols_to_drop=DROP_COLS)
        if has_label:
            label = df.pop(LABEL_COL)
            df.insert(len(df.columns), LABEL_COL, label)
        if fit:
            self.feature_cols = [c for c in df.columns if c != LABEL_COL]
            self.int_cols = df[self.feature_cols].select_dtypes(include="int64").columns.tolist()
            self.known_types = sorted(c[len("Type_"):] for c in self.feature_cols if c.startswith("Type_"))
            self.known_cities = sorted(info["City"].dropna().unique().tolist())
        unknown = [c for c in df.columns if c not in self.feature_cols and c != LABEL_COL]
        if unknown:
            tqdm.write(f"[!] Bỏ các cột không có trong tập train (giá trị mới chưa từng thấy): {unknown}")
        df = df.reindex(columns=self.feature_cols + ([LABEL_COL] if has_label else []), fill_value=0)
        df[self.int_cols] = df[self.int_cols].astype("int32")
        step("Căn cột theo train")
        return df.reset_index(drop=True), info.reset_index(drop=True), cleaned.reset_index(drop=True)

    def _fit_scaler(self, train_unscaled):
        need_scaling = [c for c in train_unscaled.columns[train_unscaled.nunique() > 2] if c != LABEL_COL]
        cols_skew = [c for c in COLS_SKEW if c in need_scaling]
        cols_uniform = [c for c in COLS_UNIFORM if c in need_scaling]
        cols_standard = [c for c in need_scaling if c not in cols_skew and c not in cols_uniform]
        self.scaling_cols = cols_standard + cols_skew + cols_uniform
        self.binary_label_cols = [c for c in train_unscaled.columns if c not in need_scaling]
        self.scaler = ColumnTransformer(transformers=[
            ("std", StandardScaler(), cols_standard),
            ("robust", RobustScaler(), cols_skew),
            ("minmax", MinMaxScaler(), cols_uniform),
        ])
        self.scaler.fit(train_unscaled[self.scaling_cols])

    def _fit_centroids(self, df):
        valid = df.dropna(subset=["Latitude", "Longitude"])
        self.centroid_district = valid.groupby(["City", "District"])[["Latitude", "Longitude"]].mean()
        self.centroid_city = valid.groupby("City")[["Latitude", "Longitude"]].mean()
        self.centroid_global = valid[["Latitude", "Longitude"]].mean()

    def _fill_coordinates(self, df):
        """Demo: thiếu tọa độ -> tâm quận (hoặc tâm tỉnh / toàn bộ) của tập train."""
        for idx in df.index[df["Latitude"].isna() | df["Longitude"].isna()]:
            city, district = df.at[idx, "City"], df.at[idx, "District"]
            if (city, district) in self.centroid_district.index:
                lat, lon = self.centroid_district.loc[(city, district)]
                src = f"tâm quận '{district}'"
            elif city in self.centroid_city.index:
                lat, lon = self.centroid_city.loc[city]
                src = f"tâm tỉnh '{city}'"
            else:
                lat, lon = self.centroid_global
                src = "tâm toàn bộ dữ liệu"
            df.at[idx, "Latitude"], df.at[idx, "Longitude"] = np.float32(lat), np.float32(lon)
            tqdm.write(f"[i] '{df.at[idx, 'Restaurant Name']}': thiếu tọa độ -> dùng {src} ({lat:.5f}, {lon:.5f})")
        return df

    @staticmethod
    def _shop_keys(raw):
        """Khóa định danh quán (chuẩn hóa như pipeline) để lọc quán đã có trong dữ liệu cũ."""
        cols = ["Restaurant Name", "Latitude", "Longitude", "Address"]
        df = normalize_categorical_columns(raw[cols].copy(), cols)
        df = parse_address(df)
        return df[["Restaurant Name", "Latitude", "Longitude", "Address", "City", "District"]]

    def _drop_seen(self, df):
        """Bỏ quán mới trùng quán trong train/test cũ (cùng 4 lớp so khớp như drop_duplicates_location)."""
        ref = self.seen_shops.copy()
        ref["_is_new"] = False
        new = df.copy()
        new["_is_new"] = True
        tqdm.write("Lọc quán đã có trong dữ liệu cũ:")
        both = drop_duplicates_location(pd.concat([ref, new], ignore_index=True),
                                        name_col="Restaurant Name", lat_col="Latitude", lon_col="Longitude")
        kept = both[both["_is_new"].astype(bool)].drop(columns=["_is_new"])
        tqdm.write(f"  Đã bỏ {len(new) - len(kept)} quán trùng với train/test cũ, còn {len(kept)} quán mới.")
        return kept.reindex(columns=df.columns).reset_index(drop=True)

    # ---------- Lưu / tải ----------
    def save(self, path=ARTIFACT_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        print(f"Đã lưu trạng thái pipeline: {path}")

    @staticmethod
    def load(path=ARTIFACT_PATH):
        return joblib.load(path)


def load_or_build(path=ARTIFACT_PATH):
    if Path(path).exists():
        try:
            return FnBPreprocessor.load(path)
        except Exception as e:      # trạng thái lưu bởi phiên bản code cũ
            print(f"Không tải được trạng thái pipeline ({e}) -> chạy lại build.")
    else:
        print("Chưa có trạng thái pipeline -> chạy build trước.")
    return run_build(build_parser_defaults(path))


def preprocess_samples(samples, preprocessor=None):
    """Dùng trong notebook: samples là list[dict] với các cột thô như file D sau khi cào."""
    pre = preprocessor or load_or_build()
    return pre.transform(pd.DataFrame(samples), mode="demo")


# ═══════════════════════════════════════════════════════════════════════════════
# CÁC LỆNH
# ═══════════════════════════════════════════════════════════════════════════════
def run_combine(arg):
    ids = sorted(_file_ids(arg.shopee_dir) | _file_ids(arg.foody_dir)) if arg.all else arg.ids
    if not ids:
        print("Hãy chỉ định --ids hoặc --all.")
        return
    combine_files(ids, arg.shopee_dir, arg.foody_dir, arg.spfd_out)


def run_build(arg):
    # I. Tổng hợp, chia train/test, gán nhãn (q1, q2 tính trên train)
    combined_df = load_combined(arg.spfd_dirs)
    train_raw, test_raw, q1, q2 = split_and_label(combined_df)
    print(f"Số dòng dữ liệu thô: train {len(train_raw)} | test {len(test_raw)}")
    _save(train_raw, Path(arg.out_raw) / "train" / "train_raw.csv")
    _save(test_raw, Path(arg.out_raw) / "test" / "test_raw.csv")

    # III - IV. Fit trên train, áp dụng cho test
    pre = FnBPreprocessor()
    train_cleaned, train_unscaled = pre.fit(train_raw, reference_raws=[test_raw], q1=q1, q2=q2)
    test_res = pre.transform(test_raw, mode="eval")
    _save(train_cleaned, Path(arg.out_raw) / "train" / "train_cleaned.csv")
    _save(test_res["cleaned"], Path(arg.out_raw) / "test" / "test_cleaned.csv")

    # V. Scaling & giảm cột
    train_scaled, train_reduced = pre.scale(train_unscaled)
    out = Path(arg.out_processed)
    for name, train_df, test_df in [("unscaled", train_unscaled, test_res["unscaled"]),
                                    ("scaled", train_scaled, test_res["scaled"]),
                                    ("reduced", train_reduced, test_res["reduced"])]:
        _save(train_df, out / "train" / f"train_{name}.csv")
        _save(test_df, out / "test" / f"test_{name}.csv")
    pre.save(arg.artifact)
    return pre


def run_test(arg):
    pre = load_or_build(arg.artifact)
    if arg.q1 is not None:
        pre.q1 = arg.q1
    if arg.q2 is not None:
        pre.q2 = arg.q2
    ids = arg.ids or sorted(_file_ids(arg.shopee_dir) | _file_ids(arg.foody_dir))
    if not ids:
        print(f"Không tìm thấy file D nào trong {arg.shopee_dir} hoặc {arg.foody_dir}.")
        return
    parts = [df for df in combine_files(ids, arg.shopee_dir, arg.foody_dir, arg.spfd_out).values() if not df.empty]
    if not parts:
        print("Không có quán nào có điểm đánh giá để tạo tập test mới.")
        return

    raw = pre.label(pd.concat(parts, ignore_index=True))
    out = Path(arg.out_processed) / "test_new"
    print(f"Gán nhãn xong (q1={pre.q1}, q2={pre.q2}): {raw[LABEL_COL].value_counts().to_dict()}")
    _save(raw, Path(arg.out_raw) / "test_new" / "test_new_raw.csv")
    res = pre.transform(raw, mode="test")
    for name in ("unscaled", "scaled", "reduced"):
        _save(res[name], out / f"test_new_{name}.csv")


def _ask(prompt, default=None, required=False, validator=None):
    while True:
        suffix = f" [{default}]" if default not in (None, "") else ""
        value = input(f"{prompt}{suffix}: ").strip()
        if not value:
            value = default if default is not None else ""
        if required and not value:
            print("  Trường này bắt buộc.")
            continue
        if value and validator:
            err = validator(value)
            if err:
                print(f"  {err}")
                continue
        return value


def _yes(prompt, default="n"):
    return _ask(f"{prompt} (y/n)", default=default).lower().startswith("y")


def _check_float(value):
    try:
        float(value)
    except ValueError:
        return "Vui lòng nhập số thực, ví dụ 10.7553"
    return None


def _check_hours(value):
    return None if re.search(r"\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}", value) else "Định dạng giờ: HH:MM - HH:MM (vd 07:00 - 22:00)"


def _check_address(value):
    return None if value.count(",") >= 2 else "Cần ít nhất 'đường, quận/huyện, tỉnh/thành' (phân tách bằng dấu phẩy)"


def interactive_samples(pre):
    print("\n=== NHẬP THÔNG TIN QUÁN ĐỂ DEMO === (Enter để bỏ trống - pipeline sẽ tự điền)")
    print(f"Tỉnh/thành có trong train: {', '.join(pre.known_cities)}")
    print(f"Loại hình (Type) đã biết: {', '.join(pre.known_types)}")
    samples = []
    while True:
        print(f"\n--- Quán #{len(samples) + 1} ---")
        s = {"RestaurantID": len(samples) + 1}
        s["Restaurant Name"] = _ask("Tên quán", required=True)
        s["Address"] = _ask("Địa chỉ (vd: 84/6 Nguyễn Biểu, P. 1, Quận 5, TP. HCM)", required=True,
                            validator=_check_address)
        s["Latitude"] = _ask("Vĩ độ (Latitude)", validator=_check_float) or np.nan
        s["Longitude"] = _ask("Kinh độ (Longitude)", validator=_check_float) or np.nan
        s["Type"] = _ask("Loại hình (vd: Quán ăn, Café/Dessert)") or np.nan
        s["Cuisines"] = _ask("Món phục vụ, cách nhau dấu phẩy (vd: Bún, Hải sản, Món nước)") or np.nan
        s["Style"] = _ask("Phong cách ẩm thực (vd: Món Việt, Món Hàn)") or np.nan
        hours = _ask("Giờ mở cửa (vd: 07:00 - 22:00)", validator=_check_hours)
        if hours and not _yes("  Áp dụng cho cả 7 ngày?", default="y"):
            for day in DAY_COLS:
                s[day] = _ask(f"  {day} (Enter = nghỉ)", validator=_check_hours) or np.nan
        else:
            for day in DAY_COLS:
                s[day] = hours or np.nan
        s["Has_Online_delivery"] = "yes" if _yes("Có giao hàng online?") else "no"
        s["Has_Table_booking"] = "yes" if _yes("Có đặt bàn?") else "no"
        s["Has_Wifi"] = "yes" if _yes("Có wifi?") else "no"
        s["Price"] = _ask("Khoảng giá (vd: 30.000 - 80.000)") or np.nan
        samples.append(s)
        if not _yes("\nThêm quán khác?"):
            return samples


def run_demo(arg):
    pre = load_or_build(arg.artifact)
    raw = pd.read_csv(arg.input_csv) if arg.input_csv else pd.DataFrame(interactive_samples(pre))
    if "Restaurant Name" in raw.columns:
        dup = raw["Restaurant Name"].duplicated()
        if dup.any():
            raw.loc[dup, "Restaurant Name"] = raw.loc[dup, "Restaurant Name"] + " #" + raw.index[dup].astype(str)
    res = pre.transform(raw, mode="demo")
    out = Path(arg.out_processed) / "demo"
    print("\nKết quả sau tiền xử lý:")
    _save(raw, out / "demo_raw.csv")
    for name in ("unscaled", "scaled", "reduced"):
        _save(res[name], out / f"demo_{name}.csv")
    if not res["info"].empty:
        info = res["info"].copy()
        for c in ("Avg_open_hour", "Avg_close_hour"):
            info[c] = info[c].map(lambda h: f"{int(h):02d}:{int(round((h % 1) * 60)):02d}" if pd.notna(h) else "")
        with pd.option_context("display.max_columns", None, "display.width", 200):
            print("\nGiá trị sau khi điền khuyết (để kiểm tra):")
            print(info.to_string(index=False))
    return res


def make_parser():
    parser = argparse.ArgumentParser(description="Pipeline xây dựng & tiền xử lý dữ liệu F&B")
    parser.add_argument("--artifact", default=str(ARTIFACT_PATH), help="File lưu trạng thái pipeline đã fit")
    parser.add_argument("--out_raw", default=str(OUT_RAW), help="Thư mục ghi dữ liệu thô đã gán nhãn")
    parser.add_argument("--out_processed", default=str(OUT_PROCESSED), help="Thư mục ghi dữ liệu đã xử lý")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("combine", help="I. Gộp Shopee + Foody, chấm điểm bình luận (PhoBERT)")
    p.add_argument("--ids", type=int, nargs="*", help="Số hiệu file cần gộp")
    p.add_argument("--all", action="store_true", help="Gộp tất cả số hiệu (chậm: PhoBERT cho mọi bình luận)")
    p.add_argument("--foody_dir", default=str(SOURCE_FOODY))
    p.add_argument("--shopee_dir", default=str(SOURCE_SHOPEE))
    p.add_argument("--spfd_out", default=str(OUT_SPFD))

    p = sub.add_parser("build", help="I-V. Chia train/test, gán nhãn, làm sạch, điền khuyết, đặc trưng, scaling")
    p.add_argument("--spfd_dirs", nargs="+", default=[str(SOURCE_SPFD), str(OUT_SPFD)],
                   help="Các thư mục chứa file sp_fd (thư mục sau ghi đè file cùng tên)")

    p = sub.add_parser("test", help="Tạo tập test mới từ dữ liệu vừa cào")
    p.add_argument("--ids", type=int, nargs="*", help="Số hiệu file (mặc định: tất cả)")
    p.add_argument("--foody_dir", default=str(NEW_FOODY))
    p.add_argument("--shopee_dir", default=str(NEW_SHOPEE))
    p.add_argument("--spfd_out", default=str(NEW_SPFD))
    p.add_argument("--q1", type=float, default=None, help="Ghi đè ngưỡng low/moderate đã tính trên train")
    p.add_argument("--q2", type=float, default=None, help="Ghi đè ngưỡng moderate/high đã tính trên train")

    p = sub.add_parser("demo", help="Nhập tay thông tin quán để demo phân loại")
    p.add_argument("--input_csv", default=None, help="(Tùy chọn) đọc mẫu từ CSV thay vì nhập tay")
    return parser


def build_parser_defaults(artifact=ARTIFACT_PATH):
    return make_parser().parse_args(["--artifact", str(artifact), "build"])


def main(argv=None):
    arg = make_parser().parse_args(argv)
    {"combine": run_combine, "build": run_build, "test": run_test, "demo": run_demo}[arg.command](arg)


if __name__ == "__main__":
    # Gọi qua module của package để đối tượng lưu bằng joblib có thể tải lại từ notebook
    from n2_data_cleaning_and_imputation.preprocess_pipeline import main as _main
    _main()
