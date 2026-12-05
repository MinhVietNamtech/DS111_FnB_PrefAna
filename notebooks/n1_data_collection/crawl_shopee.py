"""
Cào dữ liệu quán ăn (file D) và bình luận (file C) từ ShopeeFood.

Phiên bản script của notebook crawl_from_shopeefood.ipynb, dùng các hàm trong
shopee_tools.py. Cách dùng tương tự crawl_foody.py:

    python crawl_shopee.py \
        --shopee_url "https://shopeefood.vn/dong-nai/danh-sach-dia-diem-giao-tan-noi?q=tr%C3%A0%20s%E1%BB%AFa" \
        --limit 300 --output_index 1000

Kết quả:
    {output_dir}/D/D{output_index}.csv  - thông tin quán
    {output_dir}/C/C{output_index}.csv  - bình luận
    {text_dir}/link_shopee.txt          - danh sách link quán đã thu thập
"""
import os
import time
import logging
import argparse

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.wait import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options

from shopee_tools import write_file_txt, read_file_txt, human_action_simulation, get_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# get_data() trong shopee_tools.py ghi file tạm theo đường dẫn cố định (tương đối với thư mục chạy)
SHOPEE_TMP_DIR = "../../data/data_raw/shopee_csv"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "data"))  # notebooks/data

ITEM_XPATH = '//div[@class="now-list-restaurant"]//div[@class="list-restaurant"]/div[@class="item-restaurant"]'
COUNT_XPATH = '//*[@id="app"]/div/div[1]/div[1]/div[1]/div[2]/div'
NEXT_CSS = "span.icon.icon-paging-next"


def build_chrome_options() -> Options:
    chrome_options = Options()
    user_agent = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
    chrome_options.add_argument(f"user-agent={user_agent}")
    chrome_options.add_argument("--disable-blink-features=AutomationControlled")  # Ẩn cờ "bot" của Selenium
    chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
    chrome_options.add_experimental_option("useAutomationExtension", False)
    return chrome_options


def collect_page_links(driver, list_links: list, processed_links: set) -> None:
    """Lấy link của các quán trên trang hiện tại, lọc trùng ngay lập tức."""
    for div_restaurant in driver.find_elements(By.XPATH, ITEM_XPATH):
        try:
            link = div_restaurant.find_element(By.XPATH, 'a[@class="item-content"]').get_attribute("href")
        except Exception:
            continue
        if link and link not in processed_links:
            list_links.append(link + "\n")
            processed_links.add(link)


def paginate_and_collect_links(driver, link_file: str, max_links: int = 300) -> list:
    try:
        count_text = driver.find_element(By.XPATH, COUNT_XPATH).text
        count_item = int(count_text.split(" ")[0])
    except Exception:
        count_item = None  # Không đọc được tổng số kết quả
    log.info(f"Total expected: {count_item}")

    list_links, processed_links = [], set()
    page = 1
    while True:
        collect_page_links(driver, list_links, processed_links)
        log.info(f"Page {page}: {len(list_links)} links")

        # Ghi file sau mỗi trang để không mất link khi lỗi giữa chừng
        write_file_txt(link_file, list_links)

        if len(list_links) >= max_links:
            log.info("Đã đủ số link yêu cầu.")
            break
        if count_item is not None and len(list_links) >= count_item:
            log.info("Đã lấy hết các quán.")
            break

        try:
            next_button = WebDriverWait(driver, 5).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, NEXT_CSS))
            )
            driver.execute_script("arguments[0].click();", next_button)
            time.sleep(4)
            page += 1
        except Exception:
            log.info("Hết trang (không còn nút Next).")
            break

    list_links = list_links[:max_links]
    write_file_txt(link_file, list_links)
    log.info(f"Done! Saved {len(list_links)} links to {link_file}")
    return list_links


def get_links(area_url: str, link_file: str, chrome_options: Options, max_links: int = 300) -> list:
    driver = webdriver.Chrome(options=chrome_options)
    driver.maximize_window()
    try:
        driver.get(area_url)
        human_action_simulation(driver)
        time.sleep(3)  # Đợi hiện số kết quả ở góc trên bên phải
        return paginate_and_collect_links(driver, link_file, max_links)
    finally:
        driver.quit()


def reset_tmp_files() -> None:
    """get_data() nối thêm vào D/Dtmp.csv và C/Ctmp.csv rồi đọc lại toàn bộ file,
    nên phải làm rỗng chúng trước mỗi lần chạy để không lẫn dữ liệu của lần trước."""
    for sub, name in (("D", "Dtmp.csv"), ("C", "Ctmp.csv")):
        folder = os.path.join(SHOPEE_TMP_DIR, sub)
        os.makedirs(folder, exist_ok=True)
        open(os.path.join(folder, name), "w").close()


def parse_args():
    parser = argparse.ArgumentParser(description="Crawl ShopeeFood restaurants and reviews")
    parser.add_argument("--shopee_url", type=str,
                        default="https://shopeefood.vn/dong-nai/danh-sach-dia-diem-giao-tan-noi?q=tr%C3%A0%20s%E1%BB%AFa")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--output_index", type=int, required=True,
                        help="Số hiệu file đầu ra: D{index}.csv và C{index}.csv")
    parser.add_argument("--output_dir", type=str, default=os.path.join(DATA_DIR, "data_raw", "shopee_csv"))
    parser.add_argument("--text_dir", type=str, default=os.path.join(DATA_DIR, "data_raw", "text_dir"))
    parser.add_argument("--restaurant_id_start", type=int, default=1)
    parser.add_argument("--review_id_start", type=int, default=1)
    parser.add_argument("--skip_links", action="store_true",
                        help="Bỏ qua bước lấy link, dùng lại file link_shopee.txt có sẵn")
    return parser.parse_args()


def main():
    arg = parse_args()
    os.makedirs(arg.text_dir, exist_ok=True)
    os.makedirs(os.path.join(arg.output_dir, "D"), exist_ok=True)
    os.makedirs(os.path.join(arg.output_dir, "C"), exist_ok=True)

    link_file = os.path.join(arg.text_dir, "link_shopee.txt")
    chrome_options = build_chrome_options()

    # Bước 1: Lấy danh sách link quán
    if not arg.skip_links:
        get_links(arg.shopee_url, link_file, chrome_options, max_links=arg.limit)

    if not os.path.exists(link_file):
        log.error(f"Không tìm thấy file link: {link_file}")
        return
    links = [l for l in read_file_txt(link_file) if l.strip() and l != "link error"]
    log.info(f"Đọc {len(links)} links từ file")
    if not links:
        log.error("Không có link nào để cào. Dừng chương trình.")
        return

    # Bước 2: Cào thông tin quán và bình luận
    reset_tmp_files()
    restaurant_df, review_df = get_data(links, arg.restaurant_id_start, arg.review_id_start, chrome_options)

    # Bước 3: Lưu theo định dạng D{số hiệu}.csv / C{số hiệu}.csv
    d_path = os.path.join(arg.output_dir, "D", f"D{arg.output_index}.csv")
    c_path = os.path.join(arg.output_dir, "C", f"C{arg.output_index}.csv")
    restaurant_df.to_csv(d_path, index=False, encoding="utf-8-sig")
    review_df.to_csv(c_path, index=False, encoding="utf-8-sig")
    log.info(f"Saved {len(restaurant_df)} restaurants -> {d_path}")
    log.info(f"Saved {len(review_df)} reviews -> {c_path}")


if __name__ == "__main__":
    main()
