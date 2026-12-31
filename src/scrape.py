import time
import random
import requests
import pandas as pd
from bs4 import BeautifulSoup

BASE_URL = "https://ikman.lk/en/ads/sri-lanka/cars"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/124.0.0.0 Safari/537.36"
}

def scrape_cars(max_pages=40):
    records = []
    for page in range(1, max_pages + 1):
        url = f"{BASE_URL}?page={page}"
        print(f"Scraping page {page}/{max_pages}: {url}")
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            if resp.status_code != 200:
                print(f"Skipped page {page} (status {resp.status_code})")
                continue
        except requests.RequestException as e:
            print(f"Request error on page {page}: {e}")
            continue

        soup = BeautifulSoup(resp.text, "html.parser")
        cards = soup.select("li.normal--2QYVk, li[class*='normal']")
        if not cards:
            print("No ad cards found; site HTML classes may have updated.")
            break

        for card in cards:
            title_el = card.select_one("h2")
            price_el = card.select_one("div[class*='price']")
            meta_el = card.select_one("div[class*='description']")
            link_el = card.select_one("a[href]")

            records.append({
                "Title": title_el.get_text(strip=True) if title_el else None,
                "PriceRaw": price_el.get_text(strip=True) if price_el else None,
                "LocationRaw": meta_el.get_text(strip=True) if meta_el else None,
                "URL": f"https://ikman.lk{link_el['href']}" if link_el else None
            })

        time.sleep(random.uniform(2, 4))

    df = pd.DataFrame(records)
    df.to_csv("data/raw_vehicles.csv", index=False)
    print(f"Saved {len(df)} raw records to data/raw_vehicles.csv")

if __name__ == "__main__":
    scrape_cars(max_pages=40)