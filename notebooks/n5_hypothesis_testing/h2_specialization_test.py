"""
Kiểm định giả thuyết H2 (mục 11.3, EDA): quán chuyên một nhóm món được ưa thích hơn quán đa dạng.

Biến: Cuisines_VarietyScore = số nhóm món (món chính, nước, tráng miệng, ăn vặt) quán có.
    chuyên    : VarietyScore = 1
    đa dạng   : VarietyScore >= 2
    VarietyScore = 0 (không xác định được nhóm món) bị loại.
Kiểm định trên nhãn của TẬP TEST (giả thuyết sinh ra từ EDA trên train):
    (a) Mann–Whitney U trên nhãn thứ bậc (low=0 < moderate=1 < high=2), effect size rank-biserial
    (b) Chi-square chuyên/đa dạng × nhãn, Cramér's V
    (c) Partial Spearman (VarietyScore 1–4 và cờ chuyên/đa dạng), kiểm soát giá (Min_Price, Max_Price),
        tỉnh (City_*), loại hình (Type_*), phong cách (Style_*)
    (d) Cochran–Mantel–Haenszel theo tầng loại hình chính (main_type), nhãn gộp thành high / không high
    (e) Như (c) và kiểm soát thêm tổng số món (menu_items = tổng 4 cột Cuisines_*): tách hiệu ứng "chuyên"
        khỏi hiệu ứng "thực đơn ngắn"; và chiều ngược lại (tổng số món, kiểm soát VarietyScore)
p-value hiệu chỉnh Holm trên toàn bộ phép thử. Kèm tỷ lệ nhãn theo VarietyScore và theo từng loại hình.

Chạy (từ thư mục notebooks/):
    python n5_hypothesis_testing/h2_specialization_test.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests

from h1_density_test import DATA_DIR, LABEL_COL, LABELS, NOTEBOOKS_DIR, partial_spearman

DEFAULT_OUT = NOTEBOOKS_DIR / "data" / "hypothesis" / "h2_specialization"
MIN_STRATUM = 30          # tầng loại hình cần ít nhất 30 quán và có cả quán chuyên lẫn đa dạng


def load_test(data_dir):
    df = pd.read_csv(Path(data_dir) / "test" / "test_unscaled.csv")
    df["y"] = df[LABEL_COL].map({l: i for i, l in enumerate(LABELS)})
    type_cols = [c for c in df.columns if c.startswith("Type_")]
    n_type = df[type_cols].sum(axis=1)
    df["main_type"] = (df[type_cols].idxmax(axis=1).str.removeprefix("Type_")
                       .where(n_type == 1, "(multi)").where(n_type > 0, "(none)"))
    df = df[df["Cuisines_VarietyScore"] > 0].reset_index(drop=True)
    df["specialized"] = (df["Cuisines_VarietyScore"] == 1).astype(int)
    df["menu_items"] = df[["Cuisines_MainDish", "Cuisines_Beverage", "Cuisines_Dessert", "Cuisines_Snack"]].sum(axis=1)
    return df


def cramers_v(table):
    chi2, p, _, _ = stats.chi2_contingency(table, correction=False)
    n = table.values.sum(); r, k = table.shape
    phi2 = max(0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return np.sqrt(phi2 / max(min(kc - 1, rc - 1), 1e-12)), chi2, p


def main(argv=None):
    parser = argparse.ArgumentParser(description="Kiểm định H2: quán chuyên một nhóm món và mức ưa thích")
    parser.add_argument("--data_dir", default=str(DATA_DIR))
    parser.add_argument("--out_dir", default=str(DEFAULT_OUT))
    arg = parser.parse_args(argv)
    out = Path(arg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = load_test(arg.data_dir)
    spec, div = df[df["specialized"] == 1], df[df["specialized"] == 0]
    print(f"Tập test: {len(df):,} quán xác định được nhóm món ({len(spec):,} chuyên, {len(div):,} đa dạng)")

    # Tỷ lệ nhãn theo VarietyScore và theo chuyên / đa dạng
    share = pd.crosstab(df["Cuisines_VarietyScore"], df[LABEL_COL], normalize="index").mul(100).reindex(columns=LABELS).round(1)
    share["n"] = df["Cuisines_VarietyScore"].value_counts()
    group = pd.crosstab(df["specialized"].map({1: "chuyên (=1)", 0: "đa dạng (>=2)"}), df[LABEL_COL],
                        normalize="index").mul(100).reindex(columns=LABELS).round(1)
    share.to_csv(out / "h2_label_share_by_variety.csv", encoding="utf-8-sig")
    print("\n=== Tỷ lệ nhãn (%) theo số nhóm món ===")
    print(share.to_string())
    print(group.to_string())

    rows = []
    # (a) Mann–Whitney: quán chuyên có nhãn cao hơn quán đa dạng? (một phía)
    U, p = stats.mannwhitneyu(spec["y"], div["y"], alternative="greater")
    rbc = 2 * U / (len(spec) * len(div)) - 1                      # rank-biserial: >0 nghĩa là chuyên cao hơn
    rows.append({"test": "(a) Mann–Whitney (chuyên > đa dạng, 1 phía)", "stat": U, "effect": rbc,
                 "effect_name": "rank-biserial", "p": p})
    # (b) Chi-square + Cramér's V
    v, chi2, p = cramers_v(pd.crosstab(df["specialized"], df[LABEL_COL]))
    rows.append({"test": "(b) Chi-square chuyên/đa dạng × nhãn", "stat": chi2, "effect": v,
                 "effect_name": "Cramér's V", "p": p})
    # (c) Partial Spearman, kiểm soát giá, tỉnh, loại hình, phong cách
    controls = ["Min_Price", "Max_Price"] + [c for c in df.columns if c.startswith(("City_", "Type_", "Style_"))]
    Z = df[controls].to_numpy(dtype=float)
    for col, name in [("Cuisines_VarietyScore", "VarietyScore (1–4)"), ("specialized", "cờ chuyên (=1)")]:
        r, p = partial_spearman(df[col].to_numpy(dtype=float), df["y"].to_numpy(dtype=float), Z)
        rows.append({"test": f"(c) partial Spearman {name}: giá, tỉnh, Type, Style", "stat": np.nan,
                     "effect": r, "effect_name": "partial ρ", "p": p})
    # (d) CMH theo tầng loại hình: high / không high
    tables, strata = [], []
    for t, g in df.groupby("main_type"):
        tab = pd.crosstab(g["specialized"], g[LABEL_COL] == "high").reindex(index=[1, 0], columns=[True, False], fill_value=0)
        if len(g) >= MIN_STRATUM and (tab.sum(axis=1) > 0).all():
            tables.append(tab.to_numpy()); strata.append((t, len(g), tab))
    st = StratifiedTable(tables)
    cmh = st.test_null_odds(correction=False)
    rows.append({"test": "(d) CMH theo loại hình chính (high vs không high)", "stat": cmh.statistic,
                 "effect": st.oddsratio_pooled, "effect_name": "OR gộp (chuyên vs đa dạng)", "p": cmh.pvalue})
    homog = st.test_equal_odds()

    # (e) Tách "chuyên một nhóm" khỏi "ít món": kiểm soát thêm tổng số món, và ngược lại
    y = df["y"].to_numpy(dtype=float)
    for col, extra, name in [("specialized", "menu_items", "cờ chuyên (=1) | + tổng số món"),
                             ("menu_items", "Cuisines_VarietyScore", "tổng số món | + VarietyScore")]:
        r, p = partial_spearman(df[col].to_numpy(dtype=float), y, df[controls + [extra]].to_numpy(dtype=float))
        rows.append({"test": f"(e) partial Spearman {name}", "stat": np.nan, "effect": r,
                     "effect_name": "partial ρ", "p": p})

    res = pd.DataFrame(rows)
    res["p_holm"] = multipletests(res["p"], method="holm")[1]
    res["significant"] = res["p_holm"] < 0.05
    res.to_csv(out / "h2_tests.csv", index=False, encoding="utf-8-sig")
    print("\n=== Kết quả kiểm định (tập test) ===")
    print(res.to_string(index=False, formatters={"stat": "{:.1f}".format, "effect": "{:+.3f}".format,
                                                  "p": "{:.1e}".format, "p_holm": "{:.1e}".format}))
    print(f"Kiểm định đồng nhất OR giữa các tầng (Breslow–Day): p = {homog.pvalue:.3f}")

    # Tỷ lệ high trong từng loại hình
    by_type = []
    for t, n, tab in strata:
        hi = tab[True] / tab.sum(axis=1) * 100
        by_type.append({"type": t, "n": n, "n_chuyên": int(tab.loc[1].sum()), "n_đa_dạng": int(tab.loc[0].sum()),
                        "%high_chuyên": round(hi.loc[1], 1), "%high_đa_dạng": round(hi.loc[0], 1)})
    by_type = pd.DataFrame(by_type)
    by_type.to_csv(out / "h2_by_type.csv", index=False, encoding="utf-8-sig")
    print("\n=== Tỷ lệ high (%) trong từng loại hình ===")
    print(by_type.to_string(index=False))
    print(f"\nĐã lưu kết quả vào {out}")


if __name__ == "__main__":
    main()
