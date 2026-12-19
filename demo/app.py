###
import base64
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd
from PIL import Image

import pipeline as pl

PREDICTED = "predicted"
CLASS_CHOICES = [("Mức được dự đoán", PREDICTED)] + [(pl.LEVELS[c], c) for c in pl.CLASS_NAMES]
DAY_LABELS = ["Thứ hai", "Thứ ba", "Thứ tư", "Thứ năm", "Thứ sáu", "Thứ bảy", "Chủ nhật"]
MAX_NOTES = 10
NO_SELECTION = "Chọn một dòng trong bảng kết quả để phân tích."
PLOT_NOTE = ("Mỗi thanh cho biết nhóm đặc trưng làm tăng (đỏ) hay giảm (xanh) xác suất so với trung bình của mô hình. "
             "Biểu đồ mô tả cách mô hình dự đoán, không phải quan hệ nhân quả.")

###
PEACH = gr.themes.Color(name="peach", c50="#fff8f1", c100="#ffecdc", c200="#ffdcc2", c300="#ffcba4", c400="#ffbb8a",
                        c500="#ffad73", c600="#e08a50", c700="#b8602c", c800="#8f4519", c900="#6b3413", c950="#43200c")
THEME = gr.themes.Soft(primary_hue=PEACH, secondary_hue=PEACH, neutral_hue=gr.themes.colors.stone,
                       font=["Segoe UI", "sans-serif"], font_mono=["Consolas", "monospace"]).set(
    body_background_fill="*primary_50", body_background_fill_dark="*neutral_900",
    color_accent_soft="*primary_100", color_accent_soft_dark="*neutral_700",
    link_text_color="*primary_800", link_text_color_dark="*primary_300",
    input_border_color="*primary_200", input_border_color_dark="*neutral_600",
    input_border_color_focus="*primary_500", input_border_color_focus_dark="*primary_500",
    block_label_background_fill="*primary_100", block_label_background_fill_dark="*primary_950",
    block_label_text_color="*primary_800", block_label_text_color_dark="*primary_300",
    block_title_text_color="*primary_800", block_title_text_color_dark="*primary_300",
    button_primary_background_fill="*primary_300", button_primary_background_fill_dark="*primary_300",
    button_primary_background_fill_hover="*primary_400", button_primary_background_fill_hover_dark="*primary_400",
    button_primary_text_color="*primary_950", button_primary_text_color_dark="*primary_950",
    button_secondary_background_fill_hover="*primary_100", button_secondary_background_fill_hover_dark="*primary_900",
    button_secondary_text_color_hover_dark="*primary_200",
    checkbox_label_background_fill_hover="*primary_100", checkbox_label_background_fill_hover_dark="*primary_900",
    checkbox_background_color_selected="*primary_700", checkbox_background_color_selected_dark="*primary_700",
    checkbox_border_color="*primary_300", checkbox_border_color_selected="*primary_700",
    checkbox_border_color_selected_dark="*primary_700",
    checkbox_label_background_fill_selected="*primary_300", checkbox_label_background_fill_selected_dark="*primary_300",
    checkbox_label_text_color_selected="*primary_950", checkbox_label_text_color_selected_dark="*primary_950",
    stat_background_fill="*primary_300", stat_background_fill_dark="*primary_400",
)
LOAD_THEME = """<script>
(() => {
    const saved = localStorage.getItem("demo-theme");
    if (!saved) return;
    const url = new URL(window.location);
    url.searchParams.set("__theme", saved);
    history.replaceState(null, "", url);
    if (document.body) document.body.classList.toggle("dark", saved === "dark");
})();
</script>
<style>
@media (prefers-reduced-motion: reduce) {
    .gradio-container :is(button.sm, button.lg, .class-choice label) {
        --hover-scale: 1 !important; --press-scale: 1 !important; transition: none !important;
    }
}
</style>"""
CSS = """
.gradio-container button[role="tab"].selected { color: var(--link-text-color); }
footer, footer * { color: var(--body-text-color) !important; }
.gradio-container :is(button.sm, button.lg, .class-choice label) {
    --hover-scale: 0.97; --press-scale: 0.94; --hit-area: -4%;
    position: relative; transition: all 0.2s ease;
}
.gradio-container button.lg.primary { --hover-scale: 0.99; --press-scale: 0.98; --hit-area: -1.5%; }
.gradio-container :is(button.sm, button.lg, .class-choice label):hover:not(:disabled) {
    transform: scale(var(--hover-scale)); overflow: visible;
}
.gradio-container :is(button.sm, button.lg, .class-choice label):active:not(:disabled) {
    transform: scale(var(--press-scale));
}
.gradio-container :is(button.sm, button.lg, .class-choice label):hover::after {
    content: ""; position: absolute; inset: var(--hit-area); z-index: -1;
}
.gradio-container .class-choice label.selected:hover { background: var(--checkbox-label-background-fill-selected); }
.dark .class-choice label:not(.selected):hover { color: var(--primary-200); }
#theme-button { width: 42px; height: 42px; padding: 0; border-radius: 50%; font-size: 0; }
#theme-button::before {
    content: ""; width: 20px; height: 20px; background: var(--link-text-color);
    mask: var(--theme-icon) center / contain no-repeat;
}
.values-table table { border: 0 !important; }
.values-table :is(tr, th, td) { border: 0 !important; background: transparent !important; }
.values-table :is(th, td) { border-bottom: 1px solid var(--input-border-color) !important; }
"""
###
ICONS = {name: base64.b64encode((Path(__file__).resolve().parent / "icons" / f"{name}.png").read_bytes()).decode()
         for name in ("moon", "sun")}
CSS += f"""
#theme-button {{ --theme-icon: url("data:image/png;base64,{ICONS['moon']}"); }}
.dark #theme-button {{ --theme-icon: url("data:image/png;base64,{ICONS['sun']}"); }}
"""
SWITCH_THEME = """() => {
    const dark = document.body.classList.toggle("dark");
    localStorage.setItem("demo-theme", dark ? "dark" : "light");
}"""


def model_note(model):
    slow = " Vẽ biểu đồ mất khoảng 10-15 giây." if model == "SVM" else ""
    return f"Macro-F1 trên tập test: **{pl.get_test_f1(model):.3f}**.{slow}"


def escape(text):
    return "".join(f"\\{c}" if c in "\\`*_{}[]()#+-!|<>~$" else c for c in str(text))


def summary(batch):
    rows = batch["rows"]
    excluded = int((rows["status"] == pl.EXCLUDED).sum())
    lines = [f"**{len(rows) - excluded}** quán được dự đoán, **{excluded}** quán ngoài phạm vi F&B.", ""]
    if batch["absent"]:
        lines.append(f"- File không có các cột: {escape(', '.join(batch['absent']))}. Giá trị được điền tự động.")
    notes = [(i, n) for i, n in batch["warnings"].items() if n]
    lines += [f"- Dòng {i}: {escape('; '.join(n))}." for i, n in notes[:MAX_NOTES]]
    if len(notes) > MAX_NOTES:
        lines.append(f"- Còn {len(notes) - MAX_NOTES} dòng khác có cảnh báo.")
    return "\n".join(lines)


def save_csv(batch, proba):
    path = Path(tempfile.mkdtemp()) / "ket_qua_du_doan.csv"
    pl.export_table(batch, proba).to_csv(path, index=False, encoding="utf-8-sig")
    return str(path)


def show_results(batch, model):
    proba = pl.predict(batch["reduced"], model)
    return (gr.update(value=pl.results_table(batch, proba), visible=True),
            gr.update(value=save_csv(batch, proba), visible=True))


def run(read):
    try:
        batch = pl.prepare(read())
    except pl.InputError as e:
        raise gr.Error(str(e), title="Lỗi", print_exception=False) from e
    selected = int(batch["rows"].index[0]) if len(batch["rows"]) == 1 else None
    return batch, selected, summary(batch), gr.update(visible=False), gr.update(visible=False)


def run_form(*values):
    return run(lambda: pl.form_row(*values[:12], values[12:19], *values[19:]))


def run_paste(text):
    return run(lambda: pl.parse_row(text))


def run_file(path):
    return run(lambda: pl.read_file(path))


def change_model(model, batch):
    if batch is None:
        return model_note(model), gr.skip(), gr.skip()
    return model_note(model), *show_results(batch, model)


def select_row(event: gr.SelectData):
    return int(event.row_value[0])


def values_table(batch, selected):
    rows = [f"| {escape(k)} | {escape(', '.join(p.strip() for p in str(v).split(',')))} |"
            for k, v in pl.imputed_values(batch, selected)]
    return "\n".join(["**Giá trị sau khi điền khuyết**", "", "| Trường | Giá trị dùng để dự đoán |", "|---|---|", *rows])


def analyse(batch, selected, model, cls, progress=gr.Progress()):
    if batch is None or selected is None:
        return NO_SELECTION, None, None, None
    name = batch["rows"].at[selected, "Restaurant Name"]
    title = f"### Dòng {selected}: {escape(name if pd.notna(name) else '(không tên)')}"
    if selected not in batch["reduced"].index:
        return f"{title}\nQuán có loại hình ngoài phạm vi F&B nên không được dự đoán.", None, None, None
    proba = pl.predict(batch["reduced"].loc[[selected]], model).loc[selected]
    blanks = batch["filled"][selected]
    note = f"Trường bỏ trống, được điền tự động: {escape(', '.join(blanks))}." if blanks else "Không có trường bỏ trống."
    cls = proba.idxmax() if cls == PREDICTED else cls
    progress(0.3, desc="Đang tính SHAP")
    image = Image.open(pl.waterfall(pl.explain(batch, selected, model), cls, proba[cls]))
    return (f"{title}\n{note}", {pl.LEVELS[c]: float(proba[c]) for c in pl.CLASS_NAMES},
            values_table(batch, selected), image)


def paste_example():
    return pl.SAMPLE_PATH.read_text(encoding="utf-8-sig").splitlines()[1]


def build():
    with gr.Blocks(title="Dự đoán mức độ ưa thích quán F&B", analytics_enabled=False) as app:
        batch, selected = gr.State(), gr.State()
        ###
        with gr.Row(equal_height=True):
            gr.Markdown("# Dự đoán mức độ ưa thích quán F&B")
            theme_button = gr.Button("Sáng / Tối", size="sm", scale=0, min_width=42, elem_id="theme-button")
        theme_button.click(None, js=SWITCH_THEME)
        with gr.Row():
            model = gr.Dropdown(list(pl.MODELS), value="Random Forest", label="Mô hình")
            note = gr.Markdown(model_note("Random Forest"))

        with gr.Tab("Nhập tay"):
            with gr.Row():
                name = gr.Textbox(label="Tên quán *")
                types = gr.Dropdown(pl.TYPES, multiselect=True, label="Loại hình", value=[])
            with gr.Row():
                city = gr.Dropdown(pl.city_choices(), value="hcm", label="Tỉnh/thành *")
                district = gr.Dropdown(pl.district_choices("hcm"), value=None, label="Quận/huyện *")
                ward = gr.Textbox(label="Phường/xã", placeholder="Phường 1")
                street = gr.Textbox(label="Số nhà, đường", placeholder="84/6 Nguyễn Biểu")
            with gr.Row():
                cuisines = gr.Dropdown(pl.CUISINES, multiselect=True, label="Món phục vụ", value=[])
                styles = gr.Dropdown(pl.STYLES, multiselect=True, label="Phong cách ẩm thực", value=[])
            with gr.Row():
                price_min = gr.Textbox(label="Giá thấp nhất (đồng)", placeholder="30.000")
                price_max = gr.Textbox(label="Giá cao nhất (đồng)", placeholder="80.000")
                lat = gr.Textbox(label="Vĩ độ", placeholder="10.7553")
                lon = gr.Textbox(label="Kinh độ", placeholder="106.6843")
            with gr.Row():
                hours = gr.Textbox(label="Giờ mở cửa cả tuần", placeholder="07:00 - 22:00")
                by_day = gr.Checkbox(label="Giờ khác nhau theo ngày")
            with gr.Row(visible=False) as day_row:
                days = [gr.Textbox(label=d, placeholder="Trống = nghỉ", min_width=110) for d in DAY_LABELS]
            with gr.Row():
                delivery = gr.Checkbox(label="Giao hàng online")
                booking = gr.Checkbox(label="Đặt bàn")
                wifi = gr.Checkbox(label="Wifi")
            gr.Markdown("Trường có dấu \\* là bắt buộc. Trường bỏ trống được điền tự động.")
            form_button = gr.Button("Dự đoán", variant="primary")

        with gr.Tab("Dán một dòng"):
            text = gr.Textbox(label="Một dòng CSV", lines=4, info="Thứ tự cột: " + ", ".join(pl.RAW_COLUMNS))
            with gr.Row():
                example_button = gr.Button("Dùng ví dụ", size="sm", scale=0, min_width=140)
            paste_button = gr.Button("Dự đoán", variant="primary")

        with gr.Tab("Tải file"):
            file = gr.File(label=f"File .csv hoặc .xlsx, tối đa {pl.MAX_ROWS:,} dòng", file_types=[".csv", ".xlsx"])
            ###
            with gr.Row():
                sample_button = gr.Button("Dùng file mẫu", size="sm", scale=0, min_width=140)
            file_button = gr.Button("Dự đoán", variant="primary")

        message = gr.Markdown()
        table = gr.Dataframe(visible=False, interactive=False, label="Kết quả (chọn một dòng để phân tích)",
                             max_height=400)
        ###
        with gr.Row():
            download = gr.DownloadButton("Tải kết quả (CSV)", visible=False, size="sm", scale=0, min_width=160)

        with gr.Row():
            with gr.Column(scale=2):
                detail = gr.Markdown(NO_SELECTION)
                label = gr.Label(label="Xác suất")
                ###
                values = gr.Markdown(elem_classes="values-table")
            with gr.Column(scale=3):
                gr.Markdown("### Ảnh hưởng của từng nhóm đặc trưng")
                cls = gr.Radio(CLASS_CHOICES, value=PREDICTED, label="Mức cần giải thích",
                               elem_classes="class-choice")
                plot = gr.Image(show_label=False, interactive=False, buttons=["download", "fullscreen"])
                gr.Markdown(PLOT_NOTE)

        results = [batch, selected, message, table, download]
        form = [name, street, ward, district, city, lat, lon, types, cuisines, styles, hours, by_day, *days,
                price_min, price_max, delivery, booking, wifi]
        analysis = dict(fn=analyse, inputs=[batch, selected, model, cls], outputs=[detail, label, values, plot],
                        show_progress_on=[plot])

        city.change(lambda c: gr.update(choices=pl.district_choices(c), value=None), city, district)
        by_day.change(lambda on: (gr.update(visible=on), gr.update(interactive=not on)), by_day, [day_row, hours])
        example_button.click(paste_example, None, text)
        sample_button.click(lambda: str(pl.SAMPLE_PATH), None, file)
        for button, fn, inputs in [(form_button, run_form, form), (paste_button, run_paste, text),
                                   (file_button, run_file, file)]:
            button.click(fn, inputs, results).success(
                show_results, [batch, model], [table, download]).success(**analysis)
        model.change(change_model, [model, batch], [note, table, download],
                     trigger_mode="always_last").success(**analysis)
        table.select(select_row, None, selected, trigger_mode="always_last").success(**analysis)
        cls.change(**analysis, trigger_mode="always_last")
    return app


if __name__ == "__main__":
    pl.get_preprocessor()
    build().launch(allowed_paths=[str(pl.SAMPLE_PATH.parent)],
                   theme=THEME, css=CSS, head=LOAD_THEME)
