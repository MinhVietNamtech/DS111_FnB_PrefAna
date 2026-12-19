###
import sys
from pathlib import Path

import numpy as np
import pandas as pd
###
import matplotlib.pyplot as plt
import scikit_posthocs as sp
from scipy.stats import kruskal, chi2_contingency
from sklearn.metrics import f1_score
from statsmodels.stats.contingency_tables import StratifiedTable

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = NOTEBOOKS_DIR.parent
DATA_RAW = REPO_DIR / "FnB" / "data_raw"
DATA_PROCESSED = REPO_DIR / "FnB" / "data_processed"
MODELING_OUT = NOTEBOOKS_DIR / "data" / "modeling"

LABEL_COL = "preference_level"
LABELS = ["low", "moderate", "high"]
IMPUTED_SOURCES = {"Style": ["Style"], "Type": ["Type"], "Cuisines": ["Cuisines"], "Price": ["Min_Price", "Max_Price"]}
IMPUTED_FEATURES = {"Style": ["Style_"], "Type": ["Type_"], "Cuisines": ["Cuisines_", "Is_Vegetarian", "Is_Healthy"],
                    "Price": ["Min_Price", "Max_Price", "Avg_Price", "Price_range", "Same_Min_Max"]}


def load_analysis_data(split="train"):
    unscaled = pd.read_csv(DATA_PROCESSED / split / f"{split}_unscaled.csv")
    cleaned = pd.read_csv(DATA_RAW / split / f"{split}_cleaned.csv")
    cleaned = cleaned[pd.to_numeric(cleaned["Latitude"], errors="coerce").notna()].reset_index(drop=True)
    if len(cleaned) != len(unscaled) \
            or not np.allclose(cleaned["Latitude"], unscaled["Latitude"], atol=1e-4) \
            or not (cleaned[LABEL_COL].values == unscaled[LABEL_COL].values).all():
        raise ValueError(f"{split}: cleaned và unscaled không khớp thứ tự dòng, hãy chạy lại build.")
    df = unscaled.copy()
    df[LABEL_COL] = pd.Categorical(df[LABEL_COL], categories=LABELS, ordered=True)
    df["City"], df["District"] = cleaned["City"].values, cleaned["District"].values
    df["Region"] = np.where(df["City"] == "hcm", "HCM", "Other")
    for name, cols in IMPUTED_SOURCES.items():
        df[f"imputed_{name}"] = cleaned[cols].isna().any(axis=1).astype(int).values
    df["is_high"] = (df[LABEL_COL] == "high").astype(int)
    return df


def feature_lists(df):
    skip = {LABEL_COL, "is_high", "City", "District", "Region"} | {c for c in df.columns if c.startswith("imputed_")}
    numeric = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
    continuous = [c for c in numeric if df[c].nunique() > 2]
    binary = [c for c in numeric if df[c].nunique() == 2]
    return continuous, binary


def imputed_feature_cols(df, name):
    return [c for c in df.columns if any(c.startswith(p) for p in IMPUTED_FEATURES[name])]


def epsilon_squared(h, n):
    return h / (n - 1)


def cramers_v(table):
    table = np.asarray(table)
    chi2 = chi2_contingency(table, correction=False)[0]
    k = min(table.shape) - 1
    return np.sqrt(chi2 / (table.sum() * k)) if k > 0 else np.nan


def effect_size_label(value, kind, dof=1):
    if pd.isna(value):
        return "n/a"
    if kind == "epsilon2":
        cuts = (0.01, 0.08, 0.26)
    else:
        cuts = tuple(c / np.sqrt(dof) for c in (0.1, 0.3, 0.5))
    return "negligible" if value < cuts[0] else "small" if value < cuts[1] else "medium" if value < cuts[2] else "large"


def kruskal_table(df, cols, label=LABEL_COL):
    rows = []
    for col in cols:
        groups = [g[col].dropna().values for _, g in df.groupby(label, observed=True)]
        groups = [g for g in groups if len(g)]
        if len(groups) < 2 or len(np.unique(np.concatenate(groups))) < 2:
            continue
        h, p = kruskal(*groups)
        n = sum(len(g) for g in groups)
        eps2 = epsilon_squared(h, n)
        rows.append({"feature": col, "n": n, "H": h, "p_value": p, "epsilon2": eps2,
                     "effect": effect_size_label(eps2, "epsilon2"),
                     **{f"median_{k}": g[col].median() for k, g in df.groupby(label, observed=True)}})
    if not rows:
        return pd.DataFrame(columns=["n", "H", "p_value", "epsilon2", "effect"]).rename_axis("feature")
    return pd.DataFrame(rows).set_index("feature").sort_values("epsilon2", ascending=False)


def dunn_table(df, col, label=LABEL_COL, p_adjust="holm"):
    mat = sp.posthoc_dunn(df[[col, label]].dropna(), val_col=col, group_col=label, p_adjust=p_adjust)
    pairs = [(a, b) for i, a in enumerate(LABELS) for b in LABELS[i + 1:] if a in mat.index and b in mat.columns]
    return pd.DataFrame([{"feature": col, "pair": f"{a} vs {b}", "p_adj": mat.loc[a, b]} for a, b in pairs])


def chi2_table(df, cols, label=LABEL_COL):
    rows = []
    for col in cols:
        table = pd.crosstab(df[col], df[label])
        if table.shape[0] < 2 or table.shape[1] < 2:
            continue
        chi2, p, dof, expected = chi2_contingency(table)
        v = cramers_v(table)
        k = min(table.shape) - 1
        rows.append({"feature": col, "n": int(table.values.sum()), "levels": table.shape[0], "chi2": chi2, "dof": dof,
                     "p_value": p, "cramers_v": v, "effect": effect_size_label(v, "cramers_v", k),
                     "low_expected_cells": float((expected < 5).mean())})
    if not rows:
        return pd.DataFrame(columns=["n", "chi2", "dof", "p_value", "cramers_v", "effect"]).rename_axis("feature")
    return pd.DataFrame(rows).set_index("feature").sort_values("cramers_v", ascending=False)


def compare_effects(df, subsets, continuous, categorical, label=LABEL_COL):
    parts = []
    for name, mask in subsets.items():
        sub = df[mask]
        k = kruskal_table(sub, continuous, label)[["epsilon2", "p_value", "n"]].rename(columns={"epsilon2": "effect_size"})
        c = chi2_table(sub, categorical, label)[["cramers_v", "p_value", "n"]].rename(columns={"cramers_v": "effect_size"})
        k["metric"], c["metric"] = "epsilon2", "cramers_v"
        parts.append(pd.concat([k, c]).assign(subset=name))
    long = pd.concat(parts).reset_index()
    wide = long.pivot_table(index=["feature", "metric"], columns="subset", values=["effect_size", "p_value"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    return wide


def direction_table(df, binary_cols, group_col="Region", outcome="is_high"):
    rows = []
    for col in binary_cols:
        row = {"feature": col}
        def diff(d):
            on, off = d.loc[d[col] == 1, outcome], d.loc[d[col] == 0, outcome]
            return on.mean() - off.mean() if len(on) and len(off) else np.nan
        row["pooled"] = diff(df)
        for g, d in df.groupby(group_col):
            row[str(g)] = diff(d)
        rows.append(row)
    out = pd.DataFrame(rows).set_index("feature")
    groups = [c for c in out.columns if c != "pooled"]
    signs = np.sign(out[groups])
    out["simpson_reversal"] = (signs.ne(np.sign(out["pooled"]), axis=0) & signs.ne(0)).all(axis=1) & out[groups].notna().all(axis=1)
    out["direction_differs"] = signs.nunique(axis=1) > 1
    return out.sort_values("pooled", key=np.abs, ascending=False)


def cmh_table(df, binary_cols, strata="City", outcome="is_high"):
    rows = []
    for col in binary_cols:
        tables = []
        for _, d in df.groupby(strata):
            t = pd.crosstab(d[col], d[outcome]).reindex(index=[1, 0], columns=[1, 0], fill_value=0).values
            if (t.sum(axis=0) > 0).all() and (t.sum(axis=1) > 0).all():
                tables.append(t)
        if len(tables) < 2:
            continue
        st = StratifiedTable(tables)
        null = st.test_null_odds(correction=True)
        equal = st.test_equal_odds()
        rows.append({"feature": col, "strata": len(tables), "cmh_chi2": null.statistic, "cmh_p": null.pvalue,
                     "pooled_odds_ratio": st.oddsratio_pooled, "breslow_day_p": equal.pvalue})
    return pd.DataFrame(rows).set_index("feature").sort_values("cmh_p")


def missingness_table(df, label=LABEL_COL):
    rows = []
    for col in [c for c in df.columns if c.startswith("imputed_")]:
        table = pd.crosstab(df[col], df[label])
        if table.shape[0] < 2:
            continue
        chi2, p, _, _ = chi2_contingency(table)
        v = cramers_v(table)
        rows.append({"flag": col, "imputed_share": df[col].mean(), "chi2": chi2, "p_value": p, "cramers_v": v,
                     "effect": effect_size_label(v, "cramers_v", min(table.shape) - 1),
                     **{f"high_rate_imputed={k}": g["is_high"].mean() for k, g in df.groupby(col)}})
    return pd.DataFrame(rows).set_index("flag")


def model_f1_by_subset(df_test, by, models=("logistic_regression", "random_forest", "xgboost", "svm")):
    rows = []
    for m in models:
        path = MODELING_OUT / m / "test_predictions.csv"
        if not path.exists():
            continue
        pred = pd.read_csv(path)
        if len(pred) != len(df_test):
            raise ValueError(f"{m}: test_predictions có {len(pred)} dòng, dữ liệu test có {len(df_test)} dòng.")
        for g, idx in df_test.groupby(by).groups.items():
            rows.append({"model": m, by: g, "n": len(idx),
                         "macro_f1": f1_score(pred.loc[idx, "actual"], pred.loc[idx, "predicted"], average="macro")})
    return pd.DataFrame(rows).pivot_table(index="model", columns=by, values=["macro_f1", "n"])


def shap_group_share_by_subset(model_name, X_test, subsets, sample_size=300):
    import joblib
    sys.path.insert(0, str(NOTEBOOKS_DIR / "n4_modeling"))
    ###
    from modeling_utils import explainer_importance, feature_group_table
    explainer = joblib.load(MODELING_OUT / model_name / "explainer.joblib")
    cols = explainer.feature_names
    groups = feature_group_table(cols).set_index("feature")["group"]
    out = {}
    for name, mask in subsets.items():
        X = X_test.loc[mask, cols]
        X = X.sample(min(sample_size, len(X)), random_state=42)
        imp = explainer_importance(explainer, X, None)
        share = imp["shap_total"].groupby(groups).sum()
        out[name] = share / share.sum()
    return pd.DataFrame(out).sort_values(list(subsets)[0], ascending=False)


###
DAY_COLS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ASIAN_STYLES = ["Style_Asian", "Style_Chinese", "Style_Japanese", "Style_Korean", "Style_Taiwanese", "Style_Thai",
                "Style_Filipino", "Style_Malaysian", "Style_Cambodian", "Style_Singaporean"]
CASUAL_TYPES = ["Type_quán ăn", "Type_ăn vặt/vỉa hè", "Type_quán cơm văn phòng", "Type_khu ẩm thực"]
RESTAURANT_TYPES = ["Type_nhà hàng", "Type_nhà hàng sang trọng"]
PRICE_BINS = [0, 20000, 35000, 60000, np.inf]
PRICE_LABELS = ["<=20k", "20-35k", "35-60k", ">60k"]


def load_cleaned(split="test"):
    cleaned = pd.read_csv(DATA_RAW / split / f"{split}_cleaned.csv")
    return cleaned[pd.to_numeric(cleaned["Latitude"], errors="coerce").notna()].reset_index(drop=True)


def restaurant_density(df, reference, radius_km=0.5):
    from sklearn.neighbors import BallTree
    tree = BallTree(np.radians(reference[["Latitude", "Longitude"]].values), metric="haversine")
    return tree.query_radius(np.radians(df[["Latitude", "Longitude"]].values), r=radius_km / 6371.0,
                             count_only=True) - 1


def collapse_onehot(df, prefix):
    cols = [c for c in df.columns if c.startswith(prefix)]
    n = df[cols].sum(axis=1)
    main = df[cols].idxmax(axis=1).str.removeprefix(prefix)
    return main.where(n == 1, "(multi)").where(n > 0, "(none)")


def add_hypothesis_features(df, cleaned, reference):
    df = df.copy()
    df["y"] = df[LABEL_COL].cat.codes
    df["is_low"] = (df["y"] == 0).astype(int)
    for r in (0.5, 1.0):
        df[f"density_{r}km"] = restaurant_density(df, reference, r)
    df["Type_main"] = collapse_onehot(df, "Type_")
    df["District_key"] = df["City"] + "|" + df["District"]
    df["no_hours"] = cleaned[DAY_COLS].isna().all(axis=1).astype(int).values
    df["no_ward"] = 1 - df["Has_ward"]
    df["milk_tea"] = cleaned["Cuisines"].fillna("").str.contains("trà sữa").astype(int).values
    df["specialised"] = (df["Cuisines_VarietyScore"] <= 1).astype(int)
    df["log_min_price"] = np.log(df["Min_Price"].clip(lower=1000))
    df["price_segment"] = pd.cut(df["Min_Price"], PRICE_BINS, labels=PRICE_LABELS, include_lowest=True)
    df["price_tertile"] = pd.qcut(df["Min_Price"], 3, labels=["low", "mid", "high"], duplicates="drop")
    casual = df[CASUAL_TYPES].sum(axis=1) > 0
    asian_or_tea = (df[ASIAN_STYLES].sum(axis=1) > 0) | (df["milk_tea"] == 1)
    restaurant = df[RESTAURANT_TYPES].sum(axis=1) > 0
    df["casual_asian"] = np.select([casual & asian_or_tea & ~restaurant, restaurant], [1, 0], default=-1)
    return df


def label_share(df, col, label=LABEL_COL):
    share = pd.crosstab(df[col], df[label], normalize="index").mul(100).reindex(columns=LABELS)
    return share.join(df[col].value_counts().rename("n"))


def partial_spearman(df, x, covariates=(), y="y"):
    from scipy.stats import t as t_dist
    parts = [np.ones((len(df), 1))]
    for c in covariates:
        if pd.api.types.is_numeric_dtype(df[c]):
            parts.append(df[[c]].rank().values)
        else:
            parts.append(pd.get_dummies(df[c], drop_first=True, dtype=float).values)
    Z = np.hstack(parts)
    resid = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    r = np.corrcoef(resid(df[x].rank().values), resid(df[y].rank().values))[0, 1]
    dof = len(df) - Z.shape[1] - 1
    p = 2 * t_dist.sf(abs(r) * np.sqrt(dof / (1 - r ** 2)), dof)
    return pd.Series({"n": len(df), "rho": r, "p_value": p, "controls": ", ".join(covariates) or "none"})


def spearman_by_group(df, x, by, y="y", min_n=50):
    from scipy.stats import spearmanr
    rows = []
    for g, s in df.groupby(by, observed=True):
        if len(s) >= min_n and s[x].nunique() > 1:
            r, p = spearmanr(s[x], s[y])
            rows.append({by: g, "n": len(s), "rho": r, "p_value": p})
    return pd.DataFrame(rows).set_index(by)


def cmh_test(df, x, strata, outcome="is_high"):
    res = cmh_table(df, [x], strata=strata, outcome=outcome)
    return res.iloc[0].rename(f"{x} | {strata} -> {outcome}") if len(res) else None


def mann_whitney(df, group, y="y"):
    from scipy.stats import mannwhitneyu
    a, b = df.loc[df[group] == 1, y], df.loc[df[group] == 0, y]
    u, p = mannwhitneyu(a, b)
    return pd.Series({"n_1": len(a), "n_0": len(b), "U": u, "p_value": p, "rank_biserial": 2 * u / (len(a) * len(b)) - 1})


def kruskal_by_group(df, group, y="y"):
    groups = [s[y].values for _, s in df.groupby(group, observed=True)]
    h, p = kruskal(*groups)
    eps2 = epsilon_squared(h, len(df))
    return pd.Series({"H": h, "p_value": p, "epsilon2": eps2, "effect": effect_size_label(eps2, "epsilon2")})


def ordinal_logit(df, predictors, label=LABEL_COL):
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    model = OrderedModel(df[label], df[predictors].astype(float), distr="logit").fit(method="bfgs", disp=False)
    ci = np.exp(model.conf_int().loc[predictors])
    return pd.DataFrame({"odds_ratio": np.exp(model.params[predictors]), "ci_low": ci[0], "ci_high": ci[1],
                         "p_value": model.pvalues[predictors]})


def holm_table(p_values):
    from statsmodels.stats.multitest import multipletests
    p = pd.Series(p_values)
    reject, p_holm, _, _ = multipletests(p, method="holm")
    return pd.DataFrame({"p_value": p, "p_holm": p_holm, "significant": reject})


###
LABEL_COLORS = {"low": "#ec4647", "moderate": "#b3b3b3", "high": "#257de0"}
SERIES_COLORS = ["#257de0", "#f47230"]
INK, INK_SECONDARY, GRID_COLOR = "#191919", "#666666", "#e6e6e6"


def cmh_odds_ratio(df, x, strata, outcome="is_high"):
    tables = []
    for _, d in df.groupby(strata, observed=True):
        t = pd.crosstab(d[x], d[outcome]).reindex(index=[1, 0], columns=[1, 0], fill_value=0).values
        if (t.sum(axis=0) > 0).all() and (t.sum(axis=1) > 0).all():
            tables.append(t)
    st = StratifiedTable(tables)
    low, high = st.oddsratio_pooled_confint()
    return {"odds_ratio": st.oddsratio_pooled, "ci_low": low, "ci_high": high,
            "p_value": st.test_null_odds(correction=True).pvalue}


def style_axes(ax):
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.tick_params(colors=INK_SECONDARY, length=0, labelsize=9)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.title.set_color(INK)


def plot_label_share(ax, share, title):
    y = np.arange(len(share))[::-1]
    left = np.zeros(len(share))
    for lab in LABELS:
        width = share[lab].values
        ax.barh(y, width, left=left, height=0.62, color=LABEL_COLORS[lab], edgecolor="white", linewidth=2, label=lab)
        for yi, li, wi in zip(y, left, width):
            if wi >= 9:
                ax.text(li + wi / 2, yi, f"{wi:.0f}%", ha="center", va="center", fontsize=8.5,
                        color=INK if lab == "moderate" else "white")
        left += width
    ax.set_yticks(y, [f"{i}  (n={n:,})" for i, n in zip(share.index, share["n"])], fontsize=9)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_title(title, loc="left", fontsize=11)
    style_axes(ax)


def add_label_legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles[:3], labels[:3], ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 1.0),
               fontsize=9, labelcolor=INK_SECONDARY, handlelength=1, handleheight=1)


def plot_rho(ax, table, title, xlabel="Spearman ρ (95% CI)"):
    t = table.sort_values("rho")
    y = np.arange(len(t))
    se = 1.06 / np.sqrt(t["n"] - 3)
    low, high = np.tanh(np.arctanh(t["rho"]) - 1.96 * se), np.tanh(np.arctanh(t["rho"]) + 1.96 * se)
    sig = (t["p_value"] < 0.05).values
    ax.axvline(0, color=INK_SECONDARY, lw=1)
    ax.hlines(y, low, high, color=SERIES_COLORS[0], lw=2)
    ax.scatter(t["rho"][sig], y[sig], s=64, color=SERIES_COLORS[0], edgecolor="white", linewidth=2, zorder=3,
               label="p < 0.05")
    ax.scatter(t["rho"][~sig], y[~sig], s=64, facecolor="white", edgecolor=SERIES_COLORS[0], linewidth=2, zorder=3,
               label="p ≥ 0.05")
    ax.set_yticks(y, [f"{i}  (n={n})" for i, n in zip(t.index, t["n"])], fontsize=9)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="x", color=GRID_COLOR, lw=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=INK_SECONDARY)


def plot_forest(ax, table, title, series_col=None, xlabel="Odds ratio (95% CI, log scale)"):
    t = table.reset_index(drop=True)
    rows = list(dict.fromkeys(t["row"]))
    series = list(dict.fromkeys(t[series_col])) if series_col else [None]
    offsets = np.linspace(-0.15, 0.15, len(series)) if len(series) > 1 else [0]
    ax.axvline(1, color=INK_SECONDARY, lw=1)
    for k, s in enumerate(series):
        d = t if s is None else t[t[series_col] == s]
        y = np.array([len(rows) - 1 - rows.index(r) for r in d["row"]]) + offsets[k]
        ax.hlines(y, d["ci_low"], d["ci_high"], color=SERIES_COLORS[k], lw=2)
        ax.scatter(d["odds_ratio"], y, s=64, color=SERIES_COLORS[k], edgecolor="white", linewidth=2, zorder=3, label=s)
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(plt.NullLocator())
    low, high = min(t["ci_low"].min(), 1), max(t["ci_high"].max(), 1)
    ax.set_xlim(low / 1.25, high * 1.25)
    ax.set_xticks([v for v in [0.25, 0.5, 1, 2, 4, 8] if low / 1.25 <= v <= high * 1.25])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yticks(range(len(rows)), rows[::-1], fontsize=9)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="x", color=GRID_COLOR, lw=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)
    if series_col:
        ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=INK_SECONDARY)


def plot_rate_lines(ax, table, x, series, value, count, names, title, xlabel):
    xs = list(dict.fromkeys(table[x].astype(str)))
    for k, (s, name) in enumerate(names.items()):
        d = table[table[series] == s]
        xv = [xs.index(v) for v in d[x].astype(str)]
        yv = d[value] * 100
        ax.plot(xv, yv, color=SERIES_COLORS[k], lw=2, marker="o", ms=8, mec="white", mew=2)
        for xi, yi, n in zip(xv, yv, d[count]):
            ax.annotate(f"n={n}", (xi, yi), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8,
                        color=INK_SECONDARY)
        ax.annotate(name, (xv[-1], yv.iloc[-1]), textcoords="offset points", xytext=(10, 0), va="center", fontsize=9,
                    color=INK)
    ax.set_xticks(range(len(xs)), xs)
    ax.set_xlim(-0.3, len(xs) - 1 + 1.1)
    ax.set_ylim(0, max(70, table[value].max() * 115))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="y", color=GRID_COLOR, lw=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)


###
def plot_effect_sizes(ax, values, title, thresholds, xlabel, top=15):
    v = values.sort_values(ascending=False).head(top)[::-1]
    y = np.arange(len(v))
    ax.hlines(y, 0, v.values, color=SERIES_COLORS[0], lw=2)
    ax.scatter(v.values, y, s=64, color=SERIES_COLORS[0], edgecolor="white", linewidth=2, zorder=3)
    for name, x in thresholds.items():
        ax.axvline(x, color=INK_SECONDARY, lw=1, ls="--")
        ax.annotate(name, (x, len(v) - 0.4), textcoords="offset points", xytext=(3, 0), fontsize=8, color=INK_SECONDARY)
    ax.set_yticks(y, v.index, fontsize=9)
    ax.set_xlim(0, max(v.max(), max(thresholds.values())) * 1.15)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="x", color=GRID_COLOR, lw=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)


def plot_dumbbell(ax, table, a_col, b_col, names, title, xlabel, fmt=None, legend_below=False):
    t = table[[a_col, b_col]].iloc[::-1]
    y = np.arange(len(t))
    ax.hlines(y, t.min(axis=1), t.max(axis=1), color=GRID_COLOR, lw=3, zorder=1)
    for k, (col, name) in enumerate([(a_col, names[0]), (b_col, names[1])]):
        ax.scatter(t[col], y, s=64, color=SERIES_COLORS[k], edgecolor="white", linewidth=2, zorder=3, label=name)
    ax.set_yticks(y, t.index, fontsize=9)
    if fmt:
        ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt))
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="x", color=GRID_COLOR, lw=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)
    where = dict(loc="upper center", bbox_to_anchor=(0.5, -0.22)) if legend_below else \
        dict(loc="lower right", bbox_to_anchor=(1, 1.0))
    ax.legend(frameon=False, fontsize=8.5, ncol=2, labelcolor=INK_SECONDARY, **where)
