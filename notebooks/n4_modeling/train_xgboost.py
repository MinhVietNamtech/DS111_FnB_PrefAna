"""
Huấn luyện XGBoost dự đoán mức độ yêu thích (preference_level: 0=low, 1=moderate, 2=high)
và phân tích tầm quan trọng theo NHÓM đặc trưng.

Chạy (từ thư mục notebooks/):
    pip install xgboost            # nếu chưa có
    python n4_modeling/train_xgboost.py
    python n4_modeling/train_xgboost.py --train <file.csv> --test <file.csv> --n_iter 40

Kết quả ghi vào notebooks/data/modeling/xgboost/:
    model.json, best_params.json, metrics.json, test_predictions.csv,
    feature_groups.csv, feature_importance.csv, group_importance.csv, xgboost_summary.png
"""
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             classification_report, confusion_matrix)

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = NOTEBOOKS_DIR.parent
DEFAULT_TRAIN = REPO_DIR / "FnB" / "data_processed" / "train" / "train_reduced.csv"
DEFAULT_TEST = REPO_DIR / "FnB" / "data_processed" / "test" / "test_reduced.csv"
DEFAULT_OUT = NOTEBOOKS_DIR / "data" / "modeling" / "xgboost"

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

# Không gian tìm kiếm siêu tham số
PARAM_DIST = {
    "n_estimators": [200, 300, 400, 600, 800],
    "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
    "max_depth": [3, 4, 5, 6, 8],
    "min_child_weight": [1, 3, 5, 10],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 1.0],
    "gamma": [0, 0.1, 0.3, 1.0],
    "reg_lambda": [0.5, 1.0, 2.0, 5.0],
    "reg_alpha": [0, 0.1, 0.5, 1.0],
}


def _expand(patterns, columns):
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
            for g, vi, kind, feats in FEATURE_GROUPS for f in _expand(feats, columns)]
    table = pd.DataFrame(rows)
    missing = [c for c in columns if c not in set(table["feature"])]
    dup = table["feature"][table["feature"].duplicated()].tolist()
    if missing or dup:
        raise ValueError(f"Cột chưa có nhóm: {missing} | cột bị trùng nhóm: {dup}")
    return table


def load(path):
    df = pd.read_csv(path)
    y = df[LABEL_COL]
    if y.dtype == object:
        y = y.map({name: i for i, name in enumerate(CLASS_NAMES)})
    return df.drop(columns=[LABEL_COL]), y.astype(int)


def tune(X, y, n_iter):
    """RandomizedSearch + StratifiedKFold(5) tối ưu macro-F1 trên tập train."""
    base = xgb.XGBClassifier(objective="multi:softprob", num_class=3, tree_method="hist",
                             eval_metric="mlogloss", random_state=RANDOM_STATE, n_jobs=-1)
    search = RandomizedSearchCV(base, PARAM_DIST, n_iter=n_iter, scoring="f1_macro",
                                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
                                random_state=RANDOM_STATE, n_jobs=1, verbose=1, refit=True)
    search.fit(X, y)
    return search


def shap_importance(model, X):
    """Mean |SHAP| mỗi đặc trưng (cộng trên 3 lớp), dùng pred_contribs có sẵn của XGBoost."""
    contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)   # (n, 3, n_feat + 1)
    contribs = contribs[:, :, :-1]                                                # bỏ cột bias
    per_class = np.abs(contribs).mean(axis=0)                                     # (3, n_feat)
    imp = pd.DataFrame(per_class.T, index=X.columns, columns=[f"shap_{c}" for c in CLASS_NAMES])
    imp["shap_total"] = imp.sum(axis=1)
    imp["gain"] = pd.Series(model.get_booster().get_score(importance_type="total_gain")).reindex(X.columns).fillna(0)
    return imp.sort_values("shap_total", ascending=False)


def plot_summary(group_imp, cm, metrics, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.6, 1]})
    g = group_imp.sort_values("share")
    axes[0].barh(g.index, g["share"] * 100, color="#3b6ea8")
    for i, v in enumerate(g["share"] * 100):
        axes[0].text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9)
    axes[0].set_xlabel("Tỉ lệ đóng góp (% tổng mean |SHAP|)")
    axes[0].set_title("Tầm quan trọng theo nhóm đặc trưng (tập test)")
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="XGBoost dự đoán preference_level")
    parser.add_argument("--train", default=str(DEFAULT_TRAIN))
    parser.add_argument("--test", default=str(DEFAULT_TEST))
    parser.add_argument("--out_dir", default=str(DEFAULT_OUT))
    parser.add_argument("--n_iter", type=int, default=30, help="Số tổ hợp siêu tham số thử")
    arg = parser.parse_args(argv)
    out = Path(arg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load(arg.train)
    X_test, y_test = load(arg.test)
    X_test = X_test[X_train.columns]
    groups = feature_group_table(list(X_train.columns))
    print(f"Train {X_train.shape} | Test {X_test.shape} | {groups['group'].nunique()} nhóm đặc trưng")
    print("Phân bố nhãn train:", y_train.value_counts().sort_index().rename(dict(enumerate(CLASS_NAMES))).to_dict())

    # 1. Tối ưu siêu tham số bằng cross-validation trên train
    search = tune(X_train, y_train, arg.n_iter)
    model = search.best_estimator_
    print(f"Best CV macro-F1: {search.best_score_:.4f}")
    print("Best params:", search.best_params_)

    # 2. Dự đoán & đánh giá trên test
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
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))

    # 3. Tầm quan trọng đặc trưng & theo nhóm (SHAP trên tập test)
    imp = shap_importance(model, X_test)
    imp = imp.join(groups.set_index("feature")[["group", "group_vi", "kind"]])
    group_imp = (imp.groupby("group")
                 .agg(n_features=("shap_total", "size"), shap_total=("shap_total", "sum"),
                      shap_low=("shap_low", "sum"), shap_moderate=("shap_moderate", "sum"),
                      shap_high=("shap_high", "sum"), top_feature=("shap_total", "idxmax")))
    group_imp["share"] = group_imp["shap_total"] / group_imp["shap_total"].sum()
    group_imp = group_imp.sort_values("share", ascending=False)
    print("\nTầm quan trọng theo nhóm:")
    print(group_imp[["n_features", "share", "top_feature"]].to_string(formatters={"share": "{:.1%}".format}))

    # 4. Lưu kết quả
    model.save_model(out / "model.json")
    (out / "best_params.json").write_text(json.dumps(search.best_params_, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pred_df = pd.DataFrame(proba, columns=[f"proba_{c}" for c in CLASS_NAMES])
    pred_df.insert(0, "predicted", [CLASS_NAMES[i] for i in y_pred])
    pred_df.insert(0, "actual", [CLASS_NAMES[i] for i in y_test])
    pred_df.to_csv(out / "test_predictions.csv", index=False, encoding="utf-8-sig")
    groups.to_csv(out / "feature_groups.csv", index=False, encoding="utf-8-sig")
    imp.to_csv(out / "feature_importance.csv", index_label="feature", encoding="utf-8-sig")
    group_imp.to_csv(out / "group_importance.csv", index_label="group", encoding="utf-8-sig")
    plot_summary(group_imp, cm, metrics, out / "xgboost_summary.png")
    print(f"\nĐã lưu kết quả vào {out}")


if __name__ == "__main__":
    main()
