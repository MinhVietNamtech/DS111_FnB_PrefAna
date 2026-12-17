import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV

from modeling_utils import (DEFAULT_TRAIN, DEFAULT_TEST, MODELING_OUT, CLASS_NAMES, RANDOM_STATE,
                            feature_group_table, load_train_test, evaluate, group_importance,
                            plot_summary, save_results, build_explainer, plot_waterfall, explainer_importance)

DEFAULT_OUT = MODELING_OUT / "xgboost"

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


def main(argv=None):
    parser = argparse.ArgumentParser(description="XGBoost dự đoán preference_level")
    parser.add_argument("--train", default=str(DEFAULT_TRAIN))
    parser.add_argument("--test", default=str(DEFAULT_TEST))
    parser.add_argument("--out_dir", default=str(DEFAULT_OUT))
    parser.add_argument("--n_iter", type=int, default=30, help="Số tổ hợp siêu tham số thử")
    parser.add_argument("--shap_sample", type=int, default=1000,
                        help="Số quán test (lấy mẫu phân tầng) dùng tính SHAP; 0 = toàn bộ tập test")
    parser.add_argument("--n_background", type=int, default=100, help="Số dòng train làm nền cho SHAP explainer")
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

    # 3. Tầm quan trọng đặc trưng & theo nhóm (SHAP thang xác suất trên mẫu của tập test)
    explainer = build_explainer(model, X_train, algorithm='permutation', n_background=arg.n_background)
    joblib.dump(explainer, out / "explainer.joblib", compress=3)
    imp = explainer_importance(explainer, X_test, y_test, arg.shap_sample)
    native = shap_importance(model, X_test)[["shap_total", "gain"]]
    imp = imp.join(native.rename(columns={"shap_total": "logodds_shap_total"}))
    imp, group_imp = group_importance(imp, groups)
    fig, _ = plot_waterfall(out / "explainer.joblib", X_test.iloc[[0]], out / "waterfall_test0.png")
    plt.close(fig)

    # 4. Lưu kết quả
    model.save_model(out / "model.json")
    save_results(out, search, metrics, proba, y_pred, y_test, groups, imp, group_imp)
    plot_summary(group_imp, cm, metrics, out / "xgboost_summary.png", "XGBoost")


if __name__ == "__main__":
    main()
