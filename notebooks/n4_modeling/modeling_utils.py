"""
Phần dùng chung cho các script mô hình trong n4_modeling:
đường dẫn mặc định, nhóm đặc trưng, đọc dữ liệu, đánh giá, tầm quan trọng theo nhóm, biểu đồ và lưu kết quả.
"""
import json
from pathlib import Path

import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             classification_report, confusion_matrix)

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = NOTEBOOKS_DIR.parent
DEFAULT_TRAIN = REPO_DIR / "FnB" / "data_processed" / "train" / "train_reduced.csv"
DEFAULT_TEST = REPO_DIR / "FnB" / "data_processed" / "test" / "test_reduced.csv"
MODELING_OUT = NOTEBOOKS_DIR / "data" / "modeling"

LABEL_COL = "preference_level"
CLASS_NAMES = ["low", "moderate", "high"]
RANDOM_STATE = 42

# ─── Nhóm đặc trưng theo đặc điểm ─────────────────────────────────────────────
# (tên nhóm, mô tả tiếng Việt, kiểu dữ liệu, danh sách cột)
# Tên cột kết thúc bằng "*" là tiền tố: "City_*" gồm mọi cột one-hot City_... do AddressEncoder tạo
# (số cột District_... phụ thuộc dữ liệu train nên không liệt kê cố định).
FEATURE_GROUPS = [
    ("Location", "Vị trí địa lý (tọa độ)", "continuous",
     ["Latitude", "Longitude"]),
    ("Administrative area", "Đơn vị hành chính (tỉnh, quận, phường)", "binary + continuous",
     ["City_*", "District_*", "Ward_freq", "Has_ward"]),
    ("Pricing", "Giá & phân khúc giá", "continuous + binary",
     ["Min_Price", "Max_Price", "Price_range", "Same_Min_Max"]),
    ("Operating hours", "Thời gian hoạt động", "continuous + binary",
     ["Avg_open_hour", "Avg_close_hour", "Avg_open_duration", "Is_open_after_22", "Is_open_weekend"]),
    ("Menu composition", "Cơ cấu thực đơn", "count",
     ["Cuisines_MainDish", "Cuisines_Beverage", "Cuisines_Dessert", "Cuisines_Snack", "Cuisines_VarietyScore"]),
    ("Dietary focus", "Định hướng ăn uống (chay, healthy)", "binary",
     ["Is_Vegetarian", "Is_Healthy"]),
    ("Services & amenities", "Dịch vụ & tiện ích", "binary",
     ["Has_Online_delivery", "Has_Table_booking", "Has_Wifi"]),
    ("Vietnamese cuisine", "Ẩm thực Việt", "binary",
     ["Style_Vietnamese"]),
    ("Asian cuisines", "Ẩm thực châu Á (ngoài Việt Nam)", "binary",
     ["Style_Asian", "Style_Chinese", "Style_Japanese", "Style_Korean", "Style_Taiwanese", "Style_Thai",
      "Style_Filipino", "Style_Malaysian", "Style_Cambodian", "Style_Singaporean"]),
    ("Western cuisines", "Ẩm thực Âu - Mỹ", "binary",
     ["Style_American", "Style_European", "Style_French", "Style_German", "Style_Italian", "Style_Spanish"]),
    ("International / other styles", "Phong cách quốc tế / khác", "binary",
     ["Style_International", "Style_Other"]),
    ("Casual & street dining", "Quán bình dân & ăn vặt", "binary",
     ["Type_quán ăn", "Type_quán cơm văn phòng", "Type_ăn vặt/vỉa hè", "Type_khu ẩm thực"]),
    ("Full-service dining", "Nhà hàng & quán nhậu", "binary",
     ["Type_nhà hàng", "Type_nhà hàng sang trọng", "Type_buffet", "Type_quán nhậu"]),
    ("Café & bakery", "Cà phê, tráng miệng & tiệm bánh", "binary",
     ["Type_café/dessert", "Type_tiệm bánh"]),
    ("Online / other type", "Bán online / loại hình khác", "binary",
     ["Type_shop online", "Type_Other"]),
]


def expand_columns(patterns, columns):
    """Đổi danh sách tên cột / tiền tố ('City_*') thành các cột có thật trong dữ liệu."""
    out = []
    for p in patterns:
        if p.endswith("*"):
            out += [c for c in columns if c.startswith(p[:-1])]
        elif p in columns:
            out.append(p)
    return out


def feature_group_table(columns):
    """Bảng cột -> nhóm; báo lỗi nếu có cột chưa được xếp nhóm hoặc xếp 2 lần."""
    rows = [{"feature": f, "group": g, "group_vi": vi, "kind": kind}
            for g, vi, kind, feats in FEATURE_GROUPS for f in expand_columns(feats, columns)]
    table = pd.DataFrame(rows)
    missing = [c for c in columns if c not in set(table["feature"])]
    dup = table["feature"][table["feature"].duplicated()].tolist()
    if missing or dup:
        raise ValueError(f"Cột chưa có nhóm: {missing} | cột bị trùng nhóm: {dup}")
    return table


def load(path):
    """Đọc file đã xử lý; nhãn chữ (low/moderate/high) được đổi sang 0/1/2."""
    df = pd.read_csv(path)
    y = df[LABEL_COL]
    if not is_numeric_dtype(y):
        y = y.map({name: i for i, name in enumerate(CLASS_NAMES)})
    return df.drop(columns=[LABEL_COL]), y.astype(int)


def load_train_test(train_path, test_path):
    X_train, y_train = load(train_path)
    X_test, y_test = load(test_path)
    X_test = X_test[X_train.columns]
    return X_train, y_train, X_test, y_test


def evaluate(model, search, X_train, y_train, X_test, y_test):
    """Dự đoán trên test và tính các chỉ số (CV, train, test)."""
    proba = model.predict_proba(X_test)
    y_pred = proba.argmax(axis=1)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    metrics = {
        "cv_f1_macro": float(search.best_score_),
        "train": {"f1_macro": float(f1_score(y_train, model.predict(X_train), average="macro"))},
        "test": {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
            "precision_macro": float(precision_score(y_test, y_pred, average="macro")),
            "recall_macro": float(recall_score(y_test, y_pred, average="macro")),
            "per_class": classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True),
            "confusion_matrix": cm.tolist(),
        },
    }
    print(f"macro-F1: CV {metrics['cv_f1_macro']:.4f} | train {metrics['train']['f1_macro']:.4f} "
          f"| test {metrics['test']['f1_macro']:.4f}")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))
    return proba, y_pred, cm, metrics


# Giá trị SHAP từng quán của lần gọi explainer_importance() gần nhất, để group_importance() cộng theo nhóm
# giống biểu đồ waterfall mà không cần sửa các script huấn luyện.
_LAST_SHAP = {}


def group_importance(imp, groups, shap_values=None, columns=None):
    """Tầm quan trọng theo nhóm, cùng cách với biểu đồ waterfall (group_explanation):
    với mỗi quán, cộng SHAP CÓ DẤU của các đặc trưng trong nhóm, rồi lấy trung bình trị tuyệt đối trên các quán
    (từng lớp), cộng 3 lớp. Nhờ vậy nhóm có nhiều cột one-hot (City_*, District_*) không bị thổi phồng.
    shap_values: mảng (n_quán, n_đặc_trưng, 3); mặc định lấy từ lần gọi explainer_importance() gần nhất.
    Nếu không có giá trị từng quán, quay về cách cũ (cộng mean |SHAP| của từng đặc trưng).
    Cột sum_abs_shap_total giữ kết quả cách cũ để đối chiếu."""
    imp = imp.join(groups.set_index("feature")[["group", "group_vi", "kind"]])
    if shap_values is None and _LAST_SHAP and set(_LAST_SHAP["columns"]) == set(imp.index):
        shap_values, columns = _LAST_SHAP["values"], _LAST_SHAP["columns"]
    group_imp = imp.groupby("group").agg(n_features=("shap_total", "size"), top_feature=("shap_total", "idxmax"))
    class_cols = [f"shap_{c}" for c in CLASS_NAMES]
    if shap_values is not None:
        col_idx = {c: i for i, c in enumerate(columns)}
        per_group = {g: np.abs(shap_values[:, [col_idx[f] for f in feats], :].sum(axis=1)).mean(axis=0)
                     for g, feats in imp.groupby("group").groups.items()}       # (3,) mỗi nhóm
        group_vals = pd.DataFrame(per_group, index=class_cols).T
        method = "mean |tổng SHAP có dấu của nhóm|"
    else:
        group_vals = imp.groupby("group")[class_cols].sum()
        method = "tổng mean |SHAP| của từng đặc trưng (không có SHAP từng quán)"
    group_imp = group_imp.join(group_vals)
    group_imp["shap_total"] = group_imp[class_cols].sum(axis=1)
    group_imp["share"] = group_imp["shap_total"] / group_imp["shap_total"].sum()
    group_imp["sum_abs_shap_total"] = imp.groupby("group")["shap_total"].sum()
    group_imp = group_imp[["n_features", "shap_total", *class_cols, "top_feature", "share", "sum_abs_shap_total"]]
    group_imp = group_imp.sort_values("share", ascending=False)
    print(f"\nTầm quan trọng theo nhóm ({method}):")
    print(group_imp[["n_features", "share", "top_feature"]].to_string(formatters={"share": "{:.1%}".format}))
    return imp, group_imp


def plot_summary(group_imp, cm, metrics, path, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.6, 1]})
    g = group_imp.sort_values("share")
    axes[0].barh(g.index, g["share"] * 100, color="#3b6ea8")
    for i, v in enumerate(g["share"] * 100):
        axes[0].text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9)
    axes[0].set_xlabel("Tỉ lệ đóng góp (% tổng mean |SHAP nhóm|)")
    axes[0].set_title(f"{model_name}: tầm quan trọng theo nhóm đặc trưng (tập test)")
    axes[0].spines[["top", "right"]].set_visible(False)

    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    axes[1].imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            axes[1].text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]:.0%})", ha="center", va="center",
                         color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=10)
    axes[1].set_xticks(range(3), CLASS_NAMES)
    axes[1].set_yticks(range(3), CLASS_NAMES)
    axes[1].set_xlabel("Dự đoán")
    axes[1].set_ylabel("Thực tế")
    axes[1].set_title(f"Ma trận nhầm lẫn - macro-F1 {metrics['test']['f1_macro']:.3f}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_results(out, search, metrics, proba, y_pred, y_test, groups, imp, group_imp):
    """Lưu các file kết quả chung (mô hình được mỗi script tự lưu)."""
    out = Path(out)
    (out / "best_params.json").write_text(json.dumps(search.best_params_, indent=2, default=float), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pred_df = pd.DataFrame(proba, columns=[f"proba_{c}" for c in CLASS_NAMES])
    pred_df.insert(0, "predicted", [CLASS_NAMES[i] for i in y_pred])
    pred_df.insert(0, "actual", [CLASS_NAMES[i] for i in y_test])
    pred_df.to_csv(out / "test_predictions.csv", index=False, encoding="utf-8-sig")
    groups.to_csv(out / "feature_groups.csv", index=False, encoding="utf-8-sig")
    imp.to_csv(out / "feature_importance.csv", index_label="feature", encoding="utf-8-sig")
    group_imp.to_csv(out / "group_importance.csv", index_label="group", encoding="utf-8-sig")
    print(f"\nĐã lưu kết quả vào {out}")

def build_explainer(model, X_background, algorithm="permutation", n_background=100):
    background = shap.sample(X_background, n_background, random_state=RANDOM_STATE)
    if algorithm == "tree":
        explainer = shap.TreeExplainer(model, background)
    else:
        explainer = shap.Explainer(model.predict_proba, background, algorithm=algorithm,
                                   output_names=CLASS_NAMES, seed=RANDOM_STATE)
    explainer.feature_names = list(X_background.columns)
    return explainer

def explainer_importance(explainer, X, y, sample_size=0):
    if sample_size and sample_size < len(X):
        X, _ = train_test_split(X, train_size=sample_size, stratify=y, random_state=RANDOM_STATE)
    values = explainer(X).values                                    # (n_quán, n_đặc_trưng, 3)
    _LAST_SHAP.update(values=values, columns=list(X.columns))        # cho group_importance()
    imp = pd.DataFrame(np.abs(values).mean(axis=0), index=X.columns, columns=[f"shap_{c}" for c in CLASS_NAMES])
    imp["shap_total"] = imp.sum(axis=1)
    return imp.sort_values("shap_total", ascending=False)

def group_explanation(sv, groups):
    names = list(dict.fromkeys(groups["group"]))
    idx = {f: i for i, f in enumerate(sv.feature_names)}
    vals, labels = [], []
    for g in names:
        cols = [idx[f] for f in groups.loc[groups["group"] == g, "feature"]]
        vals.append(sv.values[cols].sum(axis=0))
        top = sv.feature_names[cols[int(np.abs(sv.values[cols]).sum(axis=1).argmax())]]
        labels.append(f"{g} ({top})" if len(cols) > 1 else g)
    return shap.Explanation(np.stack(vals), base_values=sv.base_values, data=None,
                            feature_names=labels, output_names=CLASS_NAMES)

def plot_waterfall(expl_path, sample, save_path=None, class_name=None, grouped=True, max_display=16, title=None):
    explainer = joblib.load(expl_path)
    if isinstance(sample, pd.Series):
        sample = sample.to_frame().T
    sample = sample.drop(columns=[LABEL_COL], errors="ignore")[explainer.feature_names].iloc[[0]].astype(float)
    sv = explainer(sample)[0]
    proba = sv.base_values + sv.values.sum(axis=0)
    pred = int(np.argmax(proba))
    cls = pred if class_name is None else CLASS_NAMES.index(class_name)
    if grouped:
        sv = group_explanation(sv, feature_group_table(list(sv.feature_names)))
    plt.figure()
    shap.plots.waterfall(sv[:, cls], max_display=max_display, show=False)
    fig = plt.gcf()
    fig.suptitle(title or f"Dự đoán: {CLASS_NAMES[pred]} (p = {proba[pred]:.2f}) | "
                          f"giải thích lớp: {CLASS_NAMES[cls]} (p = {proba[cls]:.2f})")
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, dict(zip(CLASS_NAMES, proba))
