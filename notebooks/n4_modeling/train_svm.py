import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, train_test_split

from modeling_utils import (DEFAULT_TRAIN, DEFAULT_TEST, MODELING_OUT, CLASS_NAMES, RANDOM_STATE,
                            feature_group_table, load_train_test, evaluate, group_importance,
                            ###
                            plot_summary, save_results, build_explainer, plot_waterfall)

DEFAULT_OUT = MODELING_OUT / 'svm'

PARAM_DIST = {
    'C': np.logspace(-3, 2, 6),
    'kernel': ['rbf', 'poly'],
    'degree': [3, 4, 5],
    'shrinking': [True, False],
}

def tune(X, y, n_iter):
    base = SVC(random_state=RANDOM_STATE)
    search = RandomizedSearchCV(base, PARAM_DIST, n_iter=n_iter, scoring='f1_macro',
                                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
                                ###
                                random_state=RANDOM_STATE, n_jobs=1, verbose=1, refit=False)
    search.fit(X, y)
    ###
    model = SVC(**search.best_params_, probability=True, random_state=RANDOM_STATE).fit(X, y)

    return search, model

###
def shap_importance(explainer, X, y, sample_size):
    if sample_size and sample_size < len(X):
        X, _ = train_test_split(X, train_size=sample_size, stratify=y, random_state=RANDOM_STATE)
    values = explainer(X).values
    per_class = np.abs(values).mean(axis=0)
    imp = pd.DataFrame(per_class, index=X.columns, columns=[f"shap_{c}" for c in CLASS_NAMES])
    imp["shap_total"] = imp.sum(axis=1)

    return imp.sort_values("shap_total", ascending=False)

def main(args: argparse.Namespace) -> None:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train, test, n_iter, shap_sample = args.train, args.test, args.n_iter, args.shap_sample

    X_train, y_train, X_test, y_test = load_train_test(train, test)
    groups = feature_group_table(list(X_train.columns))
    print(f'Train {X_train.shape} | Test {X_test.shape} | {groups['group'].nunique()} feature groups')
    print('Train labels distribution:', y_train.value_counts().sort_index().rename(dict(enumerate(CLASS_NAMES))).to_dict())

    search, model = tune(X_train, y_train, n_iter)
    print('Best params:', search.best_params_)

    proba,  y_pred, cm, metrics = evaluate(model, search, X_train, y_train, X_test, y_test)

    ###
    explainer = build_explainer(model, X_train, args.n_background)
    joblib.dump(explainer, out / 'explainer.joblib', compress=3)
    imp, group_imp = group_importance(shap_importance(explainer, X_test, y_test, shap_sample), groups)
    fig, _ = plot_waterfall(out / 'explainer.joblib', X_test.iloc[[0]], out / 'waterfall_test0.png')
    plt.close(fig)

    joblib.dump(model, out / 'model.joblib', compress=3)
    save_results(out, search, metrics, proba, y_pred, y_test, groups, imp, group_imp)
    plot_summary(group_imp, cm, metrics, out / 'svm_summary.png', 'Support Vector Machine')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SVM predicting preference_level')
    parser.add_argument(
        '--train',
        default=str(DEFAULT_TRAIN)
    )
    parser.add_argument(
        '--test',
        default=str(DEFAULT_TEST)
    )
    parser.add_argument(
        '--out_dir',
        default=str(DEFAULT_OUT)
    )
    parser.add_argument(
        '--n_iter',
        type=int,
        default=30,
        help='Number of randomized parameters searches'
    )
    parser.add_argument(
        '--shap_sample',
        type=int,
        default=200,
        help='Sample size extracted from test set (0 = all)'
    )
    parser.add_argument(
        '--n_background',
        type=int,
        default=30,
        help='Number of training rows used as SHAP background'
    )
    main(parser.parse_args())