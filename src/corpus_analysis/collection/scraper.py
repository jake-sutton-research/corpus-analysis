"""Scrape Resident Advisor review pages (was: review_scraper.py).

Samples up to SAMPLE_SIZE_PER_YEAR review IDs per year from fixed ID ranges, downloads each page, extracts title,
date, author, keywords and body, and writes one text file per review. Progress is resumable.
The random sampling is not seeded, as in the original, unless CORPUS_ANALYSIS_SEED is set.
Run: python review_scraper.py   (or: python -m corpus_analysis.collection.scraper)
"""
import os
import re
import sys
import time
import json
import random
import requests
from bs4 import BeautifulSoup
from corpus_analysis import paths
from corpus_analysis.utils.seed import seed_from_env

# Constants
HEADERS = {"User-Agent": "Mozilla/5.0"}
BASE_URL = "https://ra.co/reviews/"
SAMPLE_SIZE_PER_YEAR = 2000
PROGRESS_FILE = paths.SCRAPE_CACHE_JSON
OUTPUT_FOLDER = paths.REVIEWS_DIR
SKIPPED_LOG = paths.SKIPPED_REVIEWS_LOG
SOFT_WARNINGS_LOG = paths.SOFT_WARNINGS_LOG

# Ensure output directory exists
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Review ID ranges by year
ID_RANGES_BY_YEAR = {
    2002: (174, 776), 2003: (777, 1603), 2004: (1604, 2593), 2005: (2594, 3492),
    2006: (3493, 4171), 2007: (4172, 4953), 2008: (4954, 5762), 2009: (5763, 6973),
    2010: (6974, 8460), 2011: (8461, 10234), 2012: (10235, 12137), 2013: (12138, 14171),
    2014: (14172, 16208), 2015: (16209, 18336), 2016: (18337, 20271), 2017: (20272, 21921),
    2018: (21922, 23297), 2019: (23298, 24545), 2020: (24546, 25444), 2021: (25445, 34550),
    2022: (34551, 35236), 2023: (35237, 35870), 2024: (35871, 36235)
}

def log_message(file_name, url, reason=""):
    with open(file_name, "a") as log:
        log.write(f"{url} - {reason}\n")

def read_log(file_name):
    with open(file_name, "r") as file:
        lines = file.readlines()
    return [int(m.group(1)) for line in lines if (m := re.search(r'/reviews/(\d+)', line))]

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r") as f:
            return json.load(f)
    return {str(year): [] for year in ID_RANGES_BY_YEAR}

def save_progress(progress):
    with open(PROGRESS_FILE, "w") as f:
        json.dump(progress, f)

def extract_review_data(soup, url):
    script_tags = soup.find_all("script", type="application/ld+json")
    review_data = None

    for script in script_tags:
        try:
            json_data = json.loads(script.string)
            if isinstance(json_data, list):
                review_data = next((item for item in json_data if item.get("@type") == "Review"), None)
            elif isinstance(json_data, dict) and json_data.get("@type") == "Review":
                review_data = json_data
            if review_data:
                break
        except Exception:
            continue

    if not review_data:
        print(f"❌ Review data not found in JSON for {url}")
        log_message(SKIPPED_LOG, url, "No JSON review data")
        return None

    try:
        item = review_data.get("itemReviewed", {})
        title = item.get("name", "Unknown")
        raw_date = review_data.get("datePublished", "Unknown")
        date = raw_date[:10] if isinstance(raw_date, str) else "Unknown"

        author_data = review_data.get("author")
        author = author_data.get("name", "Unknown") if isinstance(author_data, dict) else "Unknown"

        keywords_raw = review_data.get("keywords", [])
        if isinstance(keywords_raw, list):
            keywords = ", ".join(keywords_raw)
        elif isinstance(keywords_raw, str):
            keywords = keywords_raw
        else:
            keywords = "Unknown"

        # Validate presence of 'album' or 'single'
        if not any(k in keywords.lower() for k in ["album", "single"]):
            print(f"⚠️ Skipping {url} — keywords do not contain 'Album' or 'Single'.")
            log_message(SKIPPED_LOG, url, "Keywords missing Album/Single")
            return None

        if title == "Unknown" and date == "Unknown":
            print(f"⚠️ Skipping {url} — no title or date found.")
            log_message(SKIPPED_LOG, url, "Missing title and date")
            return None
        elif title == "Unknown" or date == "Unknown":
            print(f"⚠️ {url} missing title or date.")
            log_message(SOFT_WARNINGS_LOG, url, "Missing title or date")

        review_body = review_data.get("reviewBody")
        if not isinstance(review_body, str) or not review_body.strip():
            print(f"⚠️ Skipping {url} — review body not found.")
            log_message(SKIPPED_LOG, url, "Missing review body")
            return None

        if len(review_body.strip()) < 600:
            print(f"⚠️ Skipping {url} — review body too short.")
            log_message(SKIPPED_LOG, url, "Review body too short")
            return None

        return {
            "title": title,
            "date": date,
            "author": author,
            "keywords": keywords,
            "review_body": review_body
        }
    except Exception as e:
        print(f"❌ Error processing review JSON for {url}: {e}")
        log_message(SKIPPED_LOG, url, f"Exception {e}")
        return None

def save_review_file(data, url):
    safe_title = re.sub(r'[^a-zA-Z0-9_]+', '_', data["title"].lower())[:40]
    filename = f"{data['date']}_{safe_title}.txt"
    filepath = os.path.join(OUTPUT_FOLDER, filename)

    if os.path.exists(filepath):
        print(f"⚠️ Skipping {url} — file already exists: {filename}")
        log_message(SOFT_WARNINGS_LOG, url, "File already exists")
        return False

    content = f"""Title: {data['title']}
Date: {data['date']}
Author: {data['author']}
Keywords: {data['keywords']}
URL: {url}

---

{data['review_body']}
"""
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"✅ Saved: {filename}")
    return True

def scrape_review(url):
    try:
        print(f"🔎 Scraping: {url}")
        response = requests.get(url, headers=HEADERS)

        if response.status_code == 429:
            print("🛑 Rate limited (429 Too Many Requests). Exiting.")
            sys.exit()
        elif response.status_code == 403:
            print("🛑 Access denied (403 Forbidden). Exiting.")
            sys.exit()
        elif "captcha" in response.text.lower() or "access denied" in response.text.lower():
            print("🛑 Page content blocked. Possible IP ban or CAPTCHA. Exiting.")
            sys.exit()
        elif response.status_code != 200:
            print(f"❌ Unexpected status code {response.status_code} for {url}")
            log_message(SKIPPED_LOG, url, f"Status code {response.status_code}")
            return False

        soup = BeautifulSoup(response.text, "html.parser")
        data = extract_review_data(soup, url)
        return save_review_file(data, url) if data else False

    except SystemExit:
        raise
    except Exception as e:
        print(f"❌ Failed to scrape {url}: {e}")
        log_message(SKIPPED_LOG, url, f"Exception {e}")
        return False

def main():
    seed_from_env()  # FIX F20: repeatable only if CORPUS_ANALYSIS_SEED is set; otherwise unseeded as before
    progress = load_progress()
    bad_ids = set(read_log(SKIPPED_LOG) + read_log(SOFT_WARNINGS_LOG))

    for year, (start, end) in ID_RANGES_BY_YEAR.items():
        year_str = str(year)
        progress.setdefault(year_str, [])

        all_ids = set(range(start, end))
        scraped_ids = set(progress[year_str])
        available_ids = all_ids - scraped_ids - bad_ids

        print(f"Year {year}: {len(scraped_ids)} scraped, {len(available_ids)} remaining")

        while len(progress[year_str]) < SAMPLE_SIZE_PER_YEAR and available_ids:
            review_id = random.choice(list(available_ids))
            url = f"{BASE_URL}{review_id}"
            if scrape_review(url):
                progress[year_str].append(review_id)
            available_ids.remove(review_id)
            save_progress(progress)
            time.sleep(0)

        if len(progress[year_str]) < SAMPLE_SIZE_PER_YEAR:
            print(f"⚠️ Could not meet sample size for year {year}. Only collected {len(progress[year_str])} reviews.")

    print("✅ Completed stratified scraping.")

if __name__ == "__main__":
    main()
