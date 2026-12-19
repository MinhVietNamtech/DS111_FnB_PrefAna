###
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import pipeline as pl

RAW_TEST = pl.REPO_DIR / "FnB" / "data_raw" / "test" / "test_raw.csv"
REDUCED_TEST = pl.REPO_DIR / "FnB" / "data_processed" / "test" / "test_reduced.csv"
FORM = dict(name="Quán A", street="84/6 Nguyễn Biểu", ward="Phường 1", district="5", city="hcm", lat=10.7553,
            lon=106.6843, types=["Quán ăn"], cuisines=["Bún", "Hải sản"], styles=["Món Việt"], hours="07:00 - 22:00",
            by_day=False, day_hours=[""] * 7, price_min=30000, price_max=80000, delivery=True, booking=False, wifi=True)


def words(value):
    return " ".join(str(value).lower().replace(",", " ").split())


class PipelineTest(unittest.TestCase):
    def test_models_reproduce_saved_predictions(self):
        X = pd.read_csv(REDUCED_TEST)
        for name, folder in pl.MODELS.items():
            with self.subTest(name):
                saved = pd.read_csv(pl.MODELING_OUT / folder / "test_predictions.csv")
                proba = pl.predict(X, name)
                np.testing.assert_allclose(proba, saved[[f"proba_{c}" for c in pl.CLASS_NAMES]], atol=1e-6)
                self.assertEqual(proba.idxmax(axis=1).tolist(), saved["predicted"].tolist())

    def test_rows_stay_aligned(self):
        raw = pl.read_file(RAW_TEST)
        batch = pl.prepare(raw)
        self.assertEqual(len(batch["rows"]), len(raw))
        self.assertGreater((batch["rows"]["status"] == pl.EXCLUDED).sum(), 0)
        names = batch["rows"].loc[batch["info"].index, "Restaurant Name"]
        self.assertEqual([words(n) for n in batch["info"]["Restaurant Name"]], [words(n) for n in names])
        table = pl.results_table(batch, pl.predict(batch["reduced"], "Logistic Regression"))
        self.assertTrue((table["Dự đoán"].eq("") == table["Trạng thái"].eq(pl.EXCLUDED)).all())

        kept = raw.loc[batch["reduced"].index - 1].drop(columns=[pl.LABEL_COL])
        direct = pl.get_preprocessor().transform(kept, mode="demo")["reduced"].astype(float)
        np.testing.assert_allclose(batch["reduced"].astype(float), direct, atol=1e-9)

    def test_same_features_from_every_input(self):
        form = pl.form_row(**FORM)
        header = form.reindex(columns=pl.RAW_COLUMNS)
        with tempfile.TemporaryDirectory() as folder:
            csv_path, xlsx_path = Path(folder) / "a.csv", Path(folder) / "a.xlsx"
            header.to_csv(csv_path, index=False, encoding="utf-8-sig")
            header.to_excel(xlsx_path, index=False)
            routes = [pl.parse_row(header.to_csv(index=False, header=False)), pl.parse_row(header.to_csv(index=False)),
                      pl.read_file(csv_path), pl.read_file(xlsx_path)]
        expected = pl.prepare(form)
        self.assertEqual(expected["warnings"][1], [])
        self.assertEqual(expected["filled"][1], [])
        for route in routes:
            pd.testing.assert_frame_equal(pl.prepare(route)["reduced"], expected["reduced"])

    def test_form_text_values(self):
        expected = pl.prepare(pl.form_row(**FORM))["reduced"]
        typed = pl.form_row(**{**FORM, "lat": "10,7553", "lon": "106.6843", "price_min": "30.000", "price_max": "80.000đ"})
        pd.testing.assert_frame_equal(pl.prepare(typed)["reduced"], expected)
        blank = pl.prepare(pl.form_row(**{**FORM, "lat": "", "lon": "", "price_min": "", "price_max": ""}))
        self.assertEqual(blank["filled"][1], ["Tọa độ", "Giá"])
        self.assertEqual(blank["warnings"][1], [])

    def test_waterfall_adds_up(self):
        batch = pl.prepare(pl.read_file(pl.SAMPLE_PATH))
        for name in pl.MODELS:
            proba = pl.predict(batch["reduced"], name)
            for row_id in proba.index[:1 if name == "SVM" else None]:
                with self.subTest(name, row=row_id):
                    sv = pl.explain(batch, row_id, name)
                    np.testing.assert_allclose(sv.base_values + sv.values.sum(axis=0), proba.loc[row_id], atol=0.01)
                    self.assertGreater(len(pl.waterfall(sv, "high", 0.5).getvalue()), 1000)

    def test_rejected_input(self):
        cases = [lambda: pl.parse_row(""), lambda: pl.parse_row("a,b,c"), lambda: pl.parse_row('"a'),
                 lambda: pl.read_file(None), lambda: pl.read_file("a.txt"), lambda: pl.read_file("missing.csv"),
                 lambda: pl.prepare(pd.DataFrame({"Restaurant Name": ["A"]})),
                 lambda: pl.prepare(pd.DataFrame({"Restaurant Name": [], "Address": []})),
                 lambda: pl.prepare(pd.DataFrame({"Restaurant Name": ["A"] * 5001, "Address": "x"})),
                 *(lambda change=change: pl.form_row(**{**FORM, **change}) for change in [
                     {"name": " "}, {"city": None}, {"district": None}, {"lat": None}, {"lat": 200},
                     {"hours": "7h - 22h"}, {"price_min": 90000}, {"price_min": -1}, {"price_min": "rẻ"}, {"price_max": 0, "price_min": None}, {"lat": "abc"}])]
        for k, case in enumerate(cases):
            with self.subTest(k), self.assertRaises(pl.InputError):
                case()

    def test_warnings(self):
        base = pl.form_row(**FORM)
        cases = [({"Address": "1 Tràng Tiền, Hoàn Kiếm, Hà Nội"}, "hà nội"), ({"Address": np.nan}, "unknown"),
                 ({"Address": "1 A, Quận 99, TP. HCM"}, "99"), ({"Latitude": "abc"}, "tọa độ"),
                 ({"Longitude": np.nan}, "tọa độ"), ({"Latitude": "inf"}, "tọa độ"), ({"Latitude": "21.0"}, "ngoài khu vực"),
                 ({"Price": "30,000 - 80,000"}, "giá"), ({"Price": "rẻ"}, "giá"),
                 ({"Price": "80.000 - 30.000"}, "giá thấp nhất"), ({"Monday": "cả ngày"}, "Monday"),
                 ({"Has_Wifi": "maybe"}, "Wifi"), ({"Type": "Quán lạ"}, "loại hình"), ({"Restaurant Name": np.nan}, "tên")]
        for change, text in cases:
            with self.subTest(change):
                batch = pl.prepare(base.astype(object).assign(**change))
                self.assertIn(text, "; ".join(batch["warnings"][1]))
                self.assertFalse(pl.predict(batch["reduced"], "XGBoost").isna().any(axis=None))

    def test_only_out_of_scope_rows(self):
        batch = pl.prepare(pl.form_row(**FORM).assign(Type="Karaoke"))
        proba = pl.predict(batch["reduced"], "Random Forest")
        self.assertEqual(pl.results_table(batch, proba)["Trạng thái"].tolist(), [pl.EXCLUDED])
        self.assertEqual(len(pl.export_table(batch, proba)), 1)

    def test_price_text_is_kept(self):
        row = pl.form_row(**FORM)[["Restaurant Name", "Address", "Price"]].assign(Price="30.000")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.csv"
            row.to_csv(path, index=False)
            batch = pl.prepare(pl.read_file(path))
        self.assertEqual(batch["info"].at[1, "Min_Price"], 30000)
        self.assertIn("Type", batch["absent"])


if __name__ == "__main__":
    unittest.main()
