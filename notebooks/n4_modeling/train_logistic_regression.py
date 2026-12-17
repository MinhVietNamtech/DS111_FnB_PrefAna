import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import matplotlib.pyplot as plt
from scipy.stats import loguniform
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV

from modeling_utils import (DEFAULT_TRAIN, DEFAULT_TEST, MODELING_OUT, CLASS_NAMES, RANDOM_STATE,
                            expand_columns, feature_group_table, load_train_test, evaluate,
                            group_importance, plot_summary, save_results, build_explainer, plot_waterfall,
                            explainer_importance)

DEFAULT_OUT = MODELING_OUT / "logistic_regression"

# Cột bỏ khi dùng mô hình tuyến tính (trùng thông tin hoàn toàn với cột khác, xem EDA mục 9)
LINEAR_DROP = ["Price_range", "City_*"]

# Không gian tìm kiếm siêu tham số
PARAM_DIST = {
    "C": loguniform(1e-3, 1e2),                  # độ mạnh regularization (nhỏ = phạt mạnh)
    "l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],     # 0 = L2 (Ridge), 1 = L1 (Lasso), giữa = Elastic-net
    "class_weight": [None, "balanced"],
}

# scikit-learn >= 1.8 bỏ tham số penalty (l1_ratio tự quyết định loại phạt); bản cũ cần penalty="elasticnet"
_SKLEARN_VERSION = tuple(int(p) for p in sklearn.__version__.split(".")[:2])
_PENALTY_ARGS = {} if _SKLEARN_VERSION >= (1, 8) else {"penalty": "elasticnet"}


def tune(X, y, n_iter):
    """RandomizedSearch + StratifiedKFold(5) tối ưu macro-F1 trên tập train."""
    base = LogisticRegression(solver="saga", max_iter=5000, tol=1e-3, random_state=RANDOM_STATE,
                              **_PENALTY_ARGS)
    search = RandomizedSearchCV(base, PARAM_DIST, n_iter=n_iter, scoring="f1_macro",
                                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
                                random_state=RANDOM_STATE, n_jobs=-1, verbose=1, refit=True)
    search.fit(X, y)
    return search


def linear_shap_importance(model, X_background, X):
    """Mean |SHAP| tuyến tính mỗi đặc trưng cho từng lớp, kèm hệ số của từng lớp."""
    coef = model.coef_                                                   # (3, n_feat)
    centered = X.to_numpy(dtype=float) - X_background.to_numpy(dtype=float).mean(axis=0)
    per_class = np.abs(centered[:, None, :] * coef[None, :, :]).mean(axis=0)   # (3, n_feat)
    imp = pd.DataFrame(per_class.T, index=X.columns, columns=[f"shap_{c}" for c in CLASS_NAMES])
    imp["shap_total"] = imp.sum(axis=1)
    for k, c in enumerate(CLASS_NAMES):
        imp[f"coef_{c}"] = coef[k]
    imp["zero_coef"] = (np.abs(coef) < 1e-10).all(axis=0)
    return imp.sort_values("shap_total", ascending=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Logistic Regression dự đoán preference_level")
    parser.add_argument("--train", default=str(DEFAULT_TRAIN))
    parser.add_argument("--test", default=str(DEFAULT_TEST))
    parser.add_argument("--out_dir", default=str(DEFAULT_OUT))
    parser.add_argument("--n_iter", type=int, default=30, help="Số tổ hợp siêu tham số thử")
    parser.add_argument("--keep_all", action="store_true", help="Không bỏ các cột trong LINEAR_DROP")
    parser.add_argument("--shap_sample", type=int, default=1000,
                        help="Số quán test (lấy mẫu phân tầng) dùng tính SHAP; 0 = toàn bộ tập test")
    parser.add_argument("--n_background", type=int, default=100, help="Số dòng train làm nền cho SHAP explainer")
    arg = parser.parse_args(argv)
    out = Path(arg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_test, y_test = load_train_test(arg.train, arg.test)
    if not arg.keep_all:
        dropped = expand_columns(LINEAR_DROP, list(X_train.columns))
        X_train, X_test = X_train.drop(columns=dropped), X_test.drop(columns=dropped)
        print(f"Bỏ {len(dropped)} cột trùng thông tin: {dropped}")
    groups = feature_group_table(list(X_train.columns))
    print(f"Train {X_train.shape} | Test {X_test.shape} | {groups['group'].nunique()} nhóm đặc trưng")
    print("Phân bố nhãn train:", y_train.value_counts().sort_index().rename(dict(enumerate(CLASS_NAMES))).to_dict())

    # 1. Tối ưu siêu tham số bằng cross-validation trên train
    search = tune(X_train, y_train, arg.n_iter)
    model = search.best_estimator_
    print("Best params:", search.best_params_)

    # 2. Dự đoán & đánh giá trên test
    proba, y_pred, cm, metrics = evaluate(model, search, X_train, y_train, X_test, y_test)

    # 3. Tầm quan trọng đặc trưng & theo nhóm (SHAP thang xác suất trên mẫu của tập test)
    explainer = build_explainer(model, X_train, algorithm='permutation', n_background=arg.n_background)
    joblib.dump(explainer, out / "explainer.joblib", compress=3)
    imp = explainer_importance(explainer, X_test, y_test, arg.shap_sample)
    linear = linear_shap_importance(model, X_train, X_test).drop(columns=[f"shap_{c}" for c in CLASS_NAMES])
    imp = imp.join(linear.rename(columns={"shap_total": "logodds_shap_total"}))
    imp, group_imp = group_importance(imp, groups)
    print(f"Số đặc trưng bị L1 loại (hệ số = 0 ở cả 3 lớp): {int(imp['zero_coef'].sum())}/{len(imp)}")
    fig, _ = plot_waterfall(out / "explainer.joblib", X_test.iloc[[0]], out / "waterfall_test0.png")
    plt.close(fig)

    # 4. Lưu kết quả
    joblib.dump(model, out / "model.joblib")
    save_results(out, search, metrics, proba, y_pred, y_test, groups, imp, group_imp)
    plot_summary(group_imp, cm, metrics, out / "logistic_regression_summary.png", "Logistic Regression")


if __name__ == "__main__":
    main()
