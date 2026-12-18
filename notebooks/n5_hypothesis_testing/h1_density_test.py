"""
Kiểm định giả thuyết H1 (mục 11.3, EDA): mật độ quán cao làm giảm mức ưa thích.

Mật độ đo bằng khoảng cách haversine (tọa độ đổi sang radian, BallTree metric="haversine"),
tách thành 2 trường hợp cạnh tranh cùng loại:
    Type  : số quán khác trong bán kính r có chung ít nhất một nhãn Type_*  với quán đang xét
    Style : số quán khác trong bán kính r có chung ít nhất một nhãn Style_* với quán đang xét
Đối thủ được đếm trên toàn bộ quán đã thu thập (train + test) vì đó là thị trường thật;
giả thuyết được kiểm định trên nhãn của TẬP TEST (giả thuyết sinh ra từ EDA trên train).

Với mỗi trường hợp và mỗi bán kính (0.3 / 0.5 / 1 km):
    (a) Spearman giữa mật độ và nhãn thứ bậc (low=0 < moderate=1 < high=2)
    (b) Partial Spearman, kiểm soát giá (Min_Price, Max_Price), tỉnh (City_*), loại hình (Type_*), phong cách (Style_*)
    (c) Như (b) và kiểm soát thêm tổng mật độ cùng bán kính: hiệu ứng riêng của cạnh tranh CÙNG LOẠI
p-value hiệu chỉnh Holm trên toàn bộ phép thử. Kèm bảng tỷ lệ nhãn theo nhóm mật độ (ngũ phân vị)
và Spearman trong từng loại hình chính (kiểm soát loại hình bằng phân tầng).

Chạy (từ thư mục notebooks/):
    python n5_hypothesis_testing/h1_density_test.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.neighbors import BallTree
from statsmodels.stats.multitest import multipletests

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = NOTEBOOKS_DIR.parent
DATA_DIR = REPO_DIR / "FnB" / "data_processed"
DEFAULT_OUT = NOTEBOOKS_DIR / "data" / "hypothesis" / "h1_density"

LABEL_COL = "preference_level"
LABELS = ["low", "moderate", "high"]
EARTH_RADIUS_KM = 6371.0
RADII_KM = [0.3, 0.5, 1.0]
CASES = {"Type": "Type_", "Style": "Style_"}


def load_data(data_dir):
    train = pd.read_csv(Path(data_dir) / "train" / "train_unscaled.csv").assign(split="train")
    test = pd.read_csv(Path(data_dir) / "test" / "test_unscaled.csv").assign(split="test")
    df = pd.concat([train, test], ignore_index=True)
    df["y"] = df[LABEL_COL].map({l: i for i, l in enumerate(LABELS)})
    return df


def density_features(df, radii_km):
    """Tổng mật độ và mật độ cùng Type / cùng Style trong từng bán kính (khoảng cách haversine)."""
    coords = np.radians(df[["Latitude", "Longitude"]].to_numpy(dtype=float))
    tree = BallTree(coords, metric="haversine")
    onehot = {case: df[[c for c in df.columns if c.startswith(prefix)]].to_numpy(dtype=np.int8)
              for case, prefix in CASES.items()}
    out = pd.DataFrame(index=df.index)
    for r in radii_km:
        neighbours = tree.query_radius(coords, r=r / EARTH_RADIUS_KM)
        total = np.empty(len(df)); same = {case: np.empty(len(df)) for case in CASES}
        for i, nb in enumerate(neighbours):
            nb = nb[nb != i]                                         # bỏ chính quán đang xét
            total[i] = len(nb)
            for case, M in onehot.items():
                same[case][i] = (M[nb] @ M[i] > 0).sum() if len(nb) else 0   # chung >= 1 nhãn
        out[f"total_{r}km"] = total
        for case in CASES:
            out[f"same{case}_{r}km"] = same[case]
    return out


def partial_spearman(x, y, controls):
    """Partial Spearman: tương quan Pearson giữa phần dư hạng của x và y sau khi hồi quy theo hạng các biến kiểm soát."""
    rank = lambda a: stats.rankdata(a, axis=0)
    Z = np.column_stack([np.ones(len(x)), rank(controls)]) if controls is not None else np.ones((len(x), 1))
    rx = rank(x) - Z @ np.linalg.lstsq(Z, rank(x), rcond=None)[0]
    ry = rank(y) - Z @ np.linalg.lstsq(Z, rank(y), rcond=None)[0]
    r = np.corrcoef(rx, ry)[0, 1]
    k = np.linalg.matrix_rank(Z) - 1                                # số biến kiểm soát độc lập
    dof = len(x) - 2 - k
    t = r * np.sqrt(dof / max(1e-12, 1 - r ** 2))
    return r, 2 * stats.t.sf(abs(t), dof)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Kiểm định H1: mật độ quán cùng loại và mức ưa thích")
    parser.add_argument("--data_dir", default=str(DATA_DIR))
    parser.add_argument("--out_dir", default=str(DEFAULT_OUT))
    arg = parser.parse_args(argv)
    out = Path(arg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = load_data(arg.data_dir)
    dens = density_features(df, RADII_KM)
    df = pd.concat([df, dens], axis=1)
    test = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Đối thủ đếm trên {len(df):,} quán (train + test); kiểm định trên {len(test):,} quán test")

    base_controls = ["Min_Price", "Max_Price"] + [c for c in df.columns if c.startswith(("City_", "Type_", "Style_"))]
    rows = []
    for case in CASES:
        for r in RADII_KM:
            x = test[f"same{case}_{r}km"].to_numpy(dtype=float)
            y = test["y"].to_numpy(dtype=float)
            rho, p = stats.spearmanr(x, y)
            rows.append({"case": case, "radius_km": r, "test": "(a) Spearman", "rho": rho, "p": p})
            rho, p = partial_spearman(x, y, test[base_controls].to_numpy(dtype=float))
            rows.append({"case": case, "radius_km": r, "test": "(b) partial: giá, tỉnh, Type, Style", "rho": rho, "p": p})
            ctrl = test[base_controls + [f"total_{r}km"]].to_numpy(dtype=float)
            rho, p = partial_spearman(x, y, ctrl)
            rows.append({"case": case, "radius_km": r, "test": "(c) (b) + tổng mật độ", "rho": rho, "p": p})
    res = pd.DataFrame(rows)
    res["p_holm"] = multipletests(res["p"], method="holm")[1]
    res["significant"] = res["p_holm"] < 0.05
    res.to_csv(out / "h1_tests.csv", index=False, encoding="utf-8-sig")
    print("\n=== Kết quả kiểm định (tập test) ===")
    print(res.to_string(index=False, formatters={"rho": "{:+.3f}".format, "p": "{:.1e}".format, "p_holm": "{:.1e}".format}))

    # Tỷ lệ nhãn theo ngũ phân vị mật độ (bán kính 0.5 km)
    for case in CASES:
        col = f"same{case}_0.5km"
        bins = pd.qcut(test[col], q=5, duplicates="drop")
        share = pd.crosstab(bins, test[LABEL_COL], normalize="index").mul(100).reindex(columns=LABELS).round(1)
        share["n"] = bins.value_counts()
        share.to_csv(out / f"h1_label_share_same{case}_0.5km.csv", encoding="utf-8-sig")
        print(f"\n=== Tỷ lệ nhãn (%) theo nhóm mật độ cùng {case}, bán kính 0.5 km ===")
        print(share.to_string())

    # Phân tầng theo loại hình chính (quán chỉ có 1 Type, nhóm có >= 100 quán test)
    type_cols = [c for c in df.columns if c.startswith("Type_")]
    one_type = test[type_cols].sum(axis=1) == 1
    main_type = test.loc[one_type, type_cols].idxmax(axis=1).str.removeprefix("Type_")
    strat = []
    for t, idx in main_type.groupby(main_type).groups.items():
        if len(idx) < 100:
            continue
        for case in CASES:
            rho, p = stats.spearmanr(test.loc[idx, f"same{case}_0.5km"], test.loc[idx, "y"])
            strat.append({"type": t, "n": len(idx), "case": case, "rho": rho, "p": p})
    strat = pd.DataFrame(strat)
    strat.to_csv(out / "h1_by_type_0.5km.csv", index=False, encoding="utf-8-sig")
    print("\n=== Spearman trong từng loại hình (bán kính 0.5 km) ===")
    print(strat.to_string(index=False, formatters={"rho": "{:+.3f}".format, "p": "{:.1e}".format}))
    print(f"\nĐã lưu kết quả vào {out}")


if __name__ == "__main__":
    main()
