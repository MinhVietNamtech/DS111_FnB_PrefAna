import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, train_test_split

from modeling_utils import (DEFAULT_TRAIN, DEFAULT_TEST, MODELING_OUT, CLASS_NAMES, RANDOM_STATE,
                            feature_group_table, load_train_test, evaluate, group_importance,
                            plot_summary, save_results, build_explainer, plot_waterfall)

DEFAULT_OUT = MODELING_OUT / "random_forest"

# Không gian tìm kiếm siêu tham số.
# max_depth bị giới hạn (không dùng None): cây mọc hết cỡ làm TreeSHAP chậm hàng chục lần và dễ overfit.
PARAM_DIST = {
    "n_estimators": [200, 300, 400, 600],
    "criterion": ["gini", "entropy"],
    "max_depth": [8, 10, 12, 16, 20],
    "min_samples_leaf": [2, 5, 10, 20],
    "max_features": ["sqrt", "log2", 0.3, 0.5],
    "max_samples": [None, 0.7, 0.9],              # tỷ lệ mẫu bootstrap cho mỗi cây
    "class_weight": [None, "balanced", "balanced_subsample"],
}


def tune(X, y, n_iter):
    """RandomizedSearch + StratifiedKFold(5) tối ưu macro-F1 trên tập train."""
    base = RandomForestClassifier(bootstrap=True, random_state=RANDOM_STATE, n_jobs=-1)
    search = RandomizedSearchCV(base, PARAM_DIST, n_iter=n_iter, scoring="f1_macro",
                                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
                                random_state=RANDOM_STATE, n_jobs=1, verbose=1, refit=True)
    search.fit(X, y)
    return search


def shap_importance(model, X, y, sample_size):
    """Mean |SHAP| mỗi đặc trưng (TreeSHAP, thang xác suất), tính trên mẫu phân tầng của tập test.
    Kèm độ quan trọng MDI có sẵn của sklearn (giảm impurity) để đối chiếu."""
    import shap                                     # pip install shap
    if sample_size and sample_size < len(X):
        X, _ = train_test_split(X, train_size=sample_size, stratify=y, random_state=RANDOM_STATE)
    values = shap.TreeExplainer(model).shap_values(X)
    values = np.stack(values, axis=-1) if isinstance(values, list) else values   # (n, n_feat, 3)
    per_class = np.abs(values).mean(axis=0)                                        # (n_feat, 3)
    imp = pd.DataFrame(per_class, index=X.columns, columns=[f"shap_{c}" for c in CLASS_NAMES])
    imp["shap_total"] = imp.sum(axis=1)
    imp["mdi"] = model.feature_importances_
    return imp.sort_values("shap_total", ascending=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Random Forest dự đoán preference_level")
    parser.add_argument("--train", default=str(DEFAULT_TRAIN))
    parser.add_argument("--test", default=str(DEFAULT_TEST))
    parser.add_argument("--out_dir", default=str(DEFAULT_OUT))
    parser.add_argument("--n_iter", type=int, default=30, help="Số tổ hợp siêu tham số thử")
    parser.add_argument("--shap_sample", type=int, default=1000,
                        help="Số quán test (lấy mẫu phân tầng) dùng tính SHAP; 0 = toàn bộ tập test")
    parser.add_argument("--n_background", type=int, default=30, help="Số dòng train làm nền cho SHAP explainer")
    arg = parser.parse_args(argv)
    out = Path(arg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_test, y_test = load_train_test(arg.train, arg.test)
    groups = feature_group_table(list(X_train.columns))
    print(f"Train {X_train.shape} | Test {X_test.shape} | {groups['group'].nunique()} nhóm đặc trưng")
    print("Phân bố nhãn train:", y_train.value_counts().sort_index().rename(dict(enumerate(CLASS_NAMES))).to_dict())

    # 1. Tối ưu siêu tham số bằng cross-validation trên train
    search = tune(X_train, y_train, arg.n_iter)
    model = search.best_estimator_
    print("Best params:", search.best_params_)

    # 2. Dự đoán & đánh giá trên test
    proba, y_pred, cm, metrics = evaluate(model, search, X_train, y_train, X_test, y_test)

    # 3. Tầm quan trọng đặc trưng & theo nhóm (TreeSHAP trên mẫu của tập test)
    imp, group_imp = group_importance(shap_importance(model, X_test, y_test, arg.shap_sample), groups)

    explainer = build_explainer(model, X_train, algorithm='tree', n_background=arg.n_background)
    joblib.dump(explainer, out / "explainer.joblib", compress=3)
    fig, _ = plot_waterfall(out / "explainer.joblib", X_test.iloc[[0]], out / "waterfall_test0.png")
    plt.close(fig)

    # 4. Lưu kết quả
    joblib.dump(model, out / "model.joblib", compress=3)
    save_results(out, search, metrics, proba, y_pred, y_test, groups, imp, group_imp)
    plot_summary(group_imp, cm, metrics, out / "random_forest_summary.png", "Random Forest")


if __name__ == "__main__":
    main()
