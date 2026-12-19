###
import contextlib
import csv
import io
import re
import sys
import threading
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

REPO_DIR = Path(__file__).resolve().parent.parent
for folder in (REPO_DIR / "notebooks", REPO_DIR / "notebooks" / "n4_modeling"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from modeling_utils import CLASS_NAMES, LABEL_COL, MODELING_OUT, feature_group_table, group_explanation, plt
from n2_data_cleaning_and_imputation.cleaning import remove_excluded_types
from n2_data_cleaning_and_imputation.feature_engineering import (
    BINARY_COLS, DAY_COLS, FOOD_CATEGORY_MAPPING, parse_address)
from n2_data_cleaning_and_imputation.preprocess_pipeline import RAW_COLUMNS, FnBPreprocessor

MAX_ROWS = 5000
SAMPLE_PATH = Path(__file__).resolve().parent / "examples" / "sample.csv"
MODELS = {"Random Forest": "random_forest", "XGBoost": "xgboost", "SVM": "svm",
          "Logistic Regression": "logistic_regression"}
LEVELS = {"low": "Thấp", "moderate": "Trung bình", "high": "Cao"}
PROBA_COLS = [f"P({LEVELS[c]})" for c in CLASS_NAMES]
OK, EXCLUDED = "Hợp lệ", "Ngoài phạm vi"

TYPES = ["Quán ăn", "Nhà hàng", "Sang trọng", "Café/Dessert", "Ăn vặt/vỉa hè", "Tiệm bánh", "Quán nhậu", "Buffet",
         "Shop Online", "Giao cơm văn phòng", "Khu Ẩm Thực", "Ăn chay"]
STYLES = ["Món Việt", "Món Miền Nam", "Món Bắc", "Món Miền Trung", "Món Huế", "Món Á", "Món Trung Hoa", "Món Nhật",
          "Món Hàn", "Đài Loan", "Món Thái", "Singapore", "Philippines", "Malaysia", "Campuchia", "Món Âu", "Ý",
          "Pháp", "Đức", "Tây Ban Nha", "Mỹ", "Quốc tế", "Khác"]
CUISINES = sorted({d.capitalize() for dishes in FOOD_CATEGORY_MAPPING.values() for d in dishes} |
                  {"Pizza & pasta", "Món chay"})
CITY_NAMES = {"hcm": "TP. HCM", "vũng tàu": "Bà Rịa - Vũng Tàu"}

HOURS_RE = re.compile(r"([01]?\d|2[0-4]):[0-5]\d\s*-\s*([01]?\d|2[0-4]):[0-5]\d")
PRICE_RE = re.compile(r"(\d+|\d{1,3}(?:\.\d{3})+)\s*đ?(?:\s*-\s*(\d+|\d{1,3}(?:\.\d{3})+)\s*đ?)?", re.I)
YES_NO = {"yes": "yes", "có": "yes", "1": "yes", "true": "yes", "no": "no", "không": "no", "0": "no", "false": "no"}
PLOT_LOCK = threading.Lock()


class InputError(ValueError):
    pass


@lru_cache(maxsize=1)
def get_preprocessor():
    return FnBPreprocessor.load()


@lru_cache(maxsize=None)
def get_model(name):
    folder = MODELING_OUT / MODELS[name]
    if name == "XGBoost":
        model = xgb.XGBClassifier()
        model.load_model(folder / "model.json")
        return model
    return joblib.load(folder / "model.joblib")


@lru_cache(maxsize=None)
def get_explainer(name):
    return joblib.load(MODELING_OUT / MODELS[name] / "explainer.joblib")


@lru_cache(maxsize=None)
def get_test_f1(name):
    return float(pd.read_json(MODELING_OUT / MODELS[name] / "metrics.json", typ="series")["test"]["f1_macro"])


def city_choices():
    return [(CITY_NAMES.get(c, c.title()), c) for c in get_preprocessor().known_cities]


def district_choices(city):
    prefix = f"District_{city}|"
    names = [c[len(prefix):] for c in get_preprocessor().feature_cols if c.startswith(prefix)]
    names.sort(key=lambda d: (not d.isdigit(), int(d) if d.isdigit() else 0, d))
    return [(f"Quận {d}" if d.isdigit() else d.title(), d) for d in names]


def parse_row(text):
    try:
        rows = [r for r in csv.reader(io.StringIO((text or "").strip()), strict=True) if any(c.strip() for c in r)]
    except csv.Error as e:
        raise InputError(f"Không đọc được dòng CSV: {e}") from e
    if not rows:
        raise InputError("Chưa có dữ liệu. Hãy dán một dòng CSV.")
    header = [c.strip().lstrip("\ufeff") for c in rows[0]]
    if "Restaurant Name" in header:
        rows = rows[1:]
    else:
        header = RAW_COLUMNS + ([LABEL_COL] if len(rows[0]) == len(RAW_COLUMNS) + 1 else [])
    if len(rows) != 1:
        raise InputError(f"Cần đúng 1 dòng dữ liệu, nhận được {len(rows)}. Nhiều dòng thì dùng mục Tải file.")
    if len(rows[0]) != len(header):
        raise InputError(f"Cần {len(header)} giá trị, nhận được {len(rows[0])}. "
                         "Giá trị có dấu phẩy phải đặt trong dấu ngoặc kép.")
    return pd.DataFrame(rows, columns=header)


def read_file(path):
    if not path:
        raise InputError("Chưa chọn file.")
    suffix = Path(path).suffix.lower()
    if suffix not in (".csv", ".xlsx"):
        raise InputError("Chỉ hỗ trợ file .csv hoặc .xlsx.")
    try:
        if suffix == ".csv":
            return pd.read_csv(path, dtype=str, encoding="utf-8-sig")
        return pd.read_excel(path, dtype=str)
    except Exception as e:
        raise InputError(f"Không đọc được file (CSV cần mã hóa UTF-8, phân tách bằng dấu phẩy): {e}") from e


def valid_coordinates(lat, lon):
    return bool(np.isfinite([lat, lon]).all() and abs(lat) <= 90 and abs(lon) <= 180)


def valid_hours(text):
    return all(HOURS_RE.fullmatch(part.strip()) for part in re.split(r"[,\r\n]+", text) if part.strip())


def no_hours(text):
    return {part.strip().lower() for part in text.split(",")} <= {"đang cập nhật", "tạm nghỉ"}


def valid_price(text):
    return bool(PRICE_RE.fullmatch(text))


def reversed_price(text):
    low, high = (int(p.replace(".", "")) if p else None for p in PRICE_RE.fullmatch(text).groups())
    return high is not None and low > high


def parse_coordinate(value):
    text = str(value if value is not None else "").strip().replace(",", ".")
    try:
        return float(text) if text else None
    except ValueError as e:
        raise InputError(f"Tọa độ '{value}' không phải là số.") from e


def parse_price(value):
    text = str(value if value is not None else "").strip()
    if text and (not valid_price(text) or "-" in text):
        raise InputError(f"Giá '{value}' không hợp lệ, ví dụ đúng: 30.000")
    return int(re.sub(r"\D", "", text)) if text else None


def form_row(name, street, ward, district, city, lat, lon, types, cuisines, styles, hours, by_day, day_hours,
             price_min, price_max, delivery, booking, wifi):
    for value, label in [(name, "tên quán"), (city, "tỉnh/thành"), (district, "quận/huyện")]:
        if not str(value or "").strip():
            raise InputError(f"Chưa nhập {label}.")
    lat, lon = parse_coordinate(lat), parse_coordinate(lon)
    price_min, price_max = parse_price(price_min), parse_price(price_max)
    if (lat is None) != (lon is None):
        raise InputError("Cần nhập cả vĩ độ và kinh độ, hoặc bỏ trống cả hai.")
    if lat is not None and not valid_coordinates(lat, lon):
        raise InputError("Tọa độ không hợp lệ.")
    prices = [p for p in (price_min, price_max) if p is not None]
    if any(p < 1 for p in prices) or (len(prices) == 2 and price_min > price_max):
        raise InputError("Giá phải lớn hơn 0 và giá thấp nhất không vượt quá giá cao nhất.")
    days = [(h or "").strip() for h in day_hours] if by_day else [(hours or "").strip()] * 7
    for value in days:
        if value and not valid_hours(value):
            raise InputError(f"Giờ mở cửa '{value}' sai định dạng HH:MM - HH:MM.")
    ward = (ward or "").strip()
    if ward and not re.match(r"(phường|xã|thị trấn|p\.|x\.|tt\.)", ward, re.I):
        ward = f"P. {ward}"
    address = ", ".join(p for p in [(street or "").strip(), ward, str(district).strip(), city] if p)
    yes_no = ["yes" if v else "no" for v in (delivery, booking, wifi)]
    return pd.DataFrame([{
        "RestaurantID": "1", "Restaurant Name": name, "Address": address, "Latitude": lat, "Longitude": lon,
        "Type": ", ".join(types or []), "Cuisines": ", ".join(cuisines or []), "Style": ", ".join(styles or []),
        **dict(zip(DAY_COLS, days)), **dict(zip(BINARY_COLS, yes_no)),
        "Price": " - ".join(str(p) for p in prices),
    }])


def clean_input(df):
    df = df.copy()
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    missing = [c for c in ("Restaurant Name", "Address") if c not in df.columns]
    if missing:
        raise InputError(f"Thiếu cột bắt buộc: {', '.join(missing)}.")
    if df.columns.duplicated().any():
        raise InputError(f"Cột bị trùng tên: {', '.join(df.columns[df.columns.duplicated()])}.")
    absent = [c for c in RAW_COLUMNS[:19] if c not in df.columns]
    actual = df[LABEL_COL] if LABEL_COL in df.columns else pd.Series(np.nan, index=df.index, dtype=object)
    df = df.reindex(columns=RAW_COLUMNS).astype(object)
    df = df.map(lambda v: np.nan if pd.isna(v) or not str(v).strip() else str(v).strip())
    df[LABEL_COL] = [str(v).strip().lower() if pd.notna(v) else np.nan for v in actual]
    df = df[df[RAW_COLUMNS].notna().any(axis=1)].reset_index(drop=True)
    if df.empty:
        raise InputError("Không có dòng dữ liệu nào.")
    if len(df) > MAX_ROWS:
        raise InputError(f"Tối đa {MAX_ROWS:,} dòng mỗi file, file này có {len(df):,} dòng.")
    df.insert(0, "row_id", range(1, len(df) + 1))
    return df, absent


def check_row(row, city, district):
    pre = get_preprocessor()
    known_types = set(pre.known_types) | {"ăn chay", "sang trọng", "giao cơm văn phòng"}
    known_types -= {"nhà hàng sang trọng", "quán cơm văn phòng", "Other"}
    notes, blanks = [], []
    if pd.isna(row["Restaurant Name"]):
        notes.append("thiếu tên quán")
    if city not in pre.known_cities:
        notes.append(f"tỉnh/thành '{city}' không có trong dữ liệu huấn luyện, dự đoán kém tin cậy")
    elif (city, district) not in pre.centroid_district.index:
        notes.append(f"quận/huyện '{district}' không có trong dữ liệu huấn luyện")

    lat, lon = (float(pd.to_numeric(row[c], errors="coerce")) for c in ("Latitude", "Longitude"))
    if not valid_coordinates(lat, lon):
        if pd.notna(row["Latitude"]) or pd.notna(row["Longitude"]):
            notes.append("tọa độ không hợp lệ, dùng tâm khu vực")
        row["Latitude"] = row["Longitude"] = np.nan
        blanks.append("Tọa độ")
    elif not (8 <= lat <= 13 and 103 <= lon <= 109):
        notes.append("tọa độ nằm ngoài khu vực huấn luyện")

    if pd.notna(row["Type"]):
        unknown = [t.strip() for t in row["Type"].split(",") if t.strip() and t.strip().lower() not in known_types]
        if unknown:
            notes.append(f"loại hình chưa gặp khi huấn luyện: {', '.join(unknown)}")
    blanks += [label for col, label in [("Type", "Loại hình"), ("Style", "Phong cách"), ("Cuisines", "Món")]
               if pd.isna(row[col])]

    if pd.notna(row["Price"]) and not valid_price(row["Price"]):
        notes.append(f"giá '{row['Price']}' sai định dạng (vd 30.000 - 80.000), bỏ qua")
        row["Price"] = np.nan
    elif pd.notna(row["Price"]) and reversed_price(row["Price"]):
        notes.append(f"giá thấp nhất lớn hơn giá cao nhất: '{row['Price']}'")
    if pd.isna(row["Price"]) or not re.search("[1-9]", row["Price"]):
        blanks.append("Giá")

    row.update({d: np.nan for d in DAY_COLS if pd.notna(row[d]) and no_hours(row[d])})
    bad_days = [d for d in DAY_COLS if pd.notna(row[d]) and not valid_hours(row[d])]
    if bad_days:
        notes.append(f"giờ mở cửa sai định dạng HH:MM - HH:MM, bỏ qua: {', '.join(bad_days)}")
        row.update(dict.fromkeys(bad_days, np.nan))
    if all(pd.isna(row[d]) for d in DAY_COLS):
        blanks.append("Giờ mở cửa")

    for col, label in zip(BINARY_COLS, ["Giao hàng", "Đặt bàn", "Wifi"]):
        value = YES_NO.get(str(row[col]).lower())
        if value is None:
            if pd.notna(row[col]):
                notes.append(f"{label} '{row[col]}' không hợp lệ, coi là không")
            blanks.append(f"{label} (coi là không)")
        row[col] = value or "no"
    return notes, blanks


def prepare(raw):
    df, absent = clean_input(raw)
    kept_ids = set(remove_excluded_types(df)["row_id"])
    place = parse_address(df[["Address"]].copy())
    records, warnings, filled = df.to_dict("records"), {}, {}
    for row, city, district in zip(records, place["City"], place["District"]):
        notes, blanks = check_row(row, city, district)
        row["status"] = OK if row["row_id"] in kept_ids else EXCLUDED
        warnings[row["row_id"]] = notes if row["status"] == OK else []
        filled[row["row_id"]] = blanks
    df = pd.DataFrame(records).astype({c: object for c in RAW_COLUMNS}).set_index("row_id")

    kept = df[df["status"] == OK]
    reduced, info = pd.DataFrame(), pd.DataFrame()
    if len(kept):
        with contextlib.redirect_stdout(io.StringIO()):
            result = get_preprocessor().transform(kept[RAW_COLUMNS], mode="demo")
        reduced, info = result["reduced"], result["info"]
        if len(reduced) != len(kept) or len(info) != len(kept):
            raise RuntimeError(f"Tiền xử lý trả về {len(reduced)} dòng, cần {len(kept)} dòng.")
        reduced.index = info.index = kept.index
    return {"rows": df, "reduced": reduced, "info": info, "warnings": warnings, "filled": filled, "absent": absent}


def predict(reduced, model):
    if reduced.empty:
        return pd.DataFrame(columns=CLASS_NAMES, dtype=float)
    X = reduced[list(get_explainer(model).feature_names)]
    return pd.DataFrame(get_model(model).predict_proba(X), index=X.index, columns=CLASS_NAMES)


def results_table(batch, proba):
    rows = batch["rows"]
    table = pd.DataFrame({"Dòng": rows.index, "Tên quán": rows["Restaurant Name"].fillna("(không tên)"),
                          "Trạng thái": rows["status"]}, index=rows.index)
    table["Dự đoán"] = proba.idxmax(axis=1).map(LEVELS).reindex(rows.index).fillna("") if len(proba) else ""
    for cls, col in zip(CLASS_NAMES, PROBA_COLS):
        table[col] = proba[cls].astype(float).round(3).reindex(rows.index)
    if rows[LABEL_COL].notna().any():
        table["Thực tế"] = [LEVELS.get(v, v) if pd.notna(v) else "" for v in rows[LABEL_COL]]
    return table.reset_index(drop=True)


def export_table(batch, proba):
    out = batch["rows"].rename(columns={LABEL_COL: "actual"})
    out["predicted"] = proba.idxmax(axis=1).reindex(out.index) if len(proba) else np.nan
    return out.join(proba.add_prefix("proba_")).reset_index()


@lru_cache(maxsize=None)
def vietnamese_groups(model):
    groups = feature_group_table(list(get_explainer(model).feature_names))
    groups["group"] = groups["group_vi"].str.replace(r"\s*\(.*\)$", "", regex=True)
    return groups


@lru_cache(maxsize=512)
def _explain(model, values):
    explainer = get_explainer(model)
    X = pd.DataFrame([values], columns=list(explainer.feature_names))
    return group_explanation(explainer(X)[0], vietnamese_groups(model))


def explain(batch, row_id, model):
    row = batch["reduced"].loc[row_id, list(get_explainer(model).feature_names)]
    return _explain(model, tuple(row.astype(float)))


def waterfall(explanation, cls, probability):
    k = CLASS_NAMES.index(cls)
    with PLOT_LOCK:
        plt.figure()
        shap.plots.waterfall(explanation[:, k], max_display=16, show=False)
        fig = plt.gcf()
        fig.suptitle(f"Giải thích mức {LEVELS[cls]}: xác suất {probability:.2f}, "
                     f"trung bình của mô hình {float(explanation.base_values[k]):.2f}",
                     x=-0.3, ha="left")
        image = io.BytesIO()
        fig.savefig(image, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    image.seek(0)
    return image


def format_hour(value):
    minutes = round(value * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def format_money(value):
    return f"{value:,.0f}".replace(",", ".") + " đ"


def imputed_values(batch, row_id):
    info = batch["info"].loc[row_id]
    district = str(info["District"])
    return [
        ("Tỉnh/thành", CITY_NAMES.get(info["City"], str(info["City"]).title())),
        ("Quận/huyện", f"Quận {district}" if district.isdigit() else district.title()),
        ("Loại hình", info["Type"]), ("Phong cách", info["Style"]), ("Món", info["Cuisines"]),
        ("Giá", f"{format_money(info['Min_Price'])} - {format_money(info['Max_Price'])}"),
        ("Giờ mở cửa trung bình", f"{format_hour(info['Avg_open_hour'])} - {format_hour(info['Avg_close_hour'])}"),
        ("Tọa độ", f"{info['Latitude']:.5f}, {info['Longitude']:.5f}"),
    ]
