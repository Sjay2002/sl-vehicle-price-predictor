import re
import numpy as np
import pandas as pd

def clean_price(val):
    if pd.isna(val):
        return np.nan
    s = str(val).lower().replace(",", "").strip()
    if "negotiable" in s or "contact" in s:
        return np.nan
    m = re.search(r"([\d.]+)", s)
    if not m:
        return np.nan
    num = float(m.group(1))
    if "lakh" in s:
        num *= 100_000
    elif "mn" in s or "million" in s:
        num *= 1_000_000
    return num

def extract_year(title):
    if pd.isna(title):
        return np.nan
    # Find a 4-digit year between 1950 and 2027
    m = re.search(r"\b(19[5-9]\d|20[0-2]\d)\b", str(title))
    return float(m.group(1)) if m else np.nan

def extract_brand(title):
    if pd.isna(title):
        return "Unknown"
    parts = str(title).strip().split()
    return parts[0].title() if parts else "Unknown"

def extract_model(title):
    if pd.isna(title):
        return "Unknown"
    parts = str(title).strip().split()
    # Second word is usually the model (e.g., "Roomy", "X-Trail", "Vitz", "Vezel")
    return parts[1].title() if len(parts) >= 2 else "Unknown"

def extract_location(loc_raw):
    if pd.isna(loc_raw):
        return "Unknown"
    return str(loc_raw).split(",")[0].strip().title()

def preprocess(input_path="data/raw_vehicles.csv", output_path="data/cleaned_vehicles.csv"):
    df = pd.read_csv(input_path)

    # 1. Parse target and features from scraped text
    df["Price"] = df["PriceRaw"].apply(clean_price)
    df["Brand"] = df["Title"].apply(extract_brand)
    df["Model"] = df["Title"].apply(extract_model)
    df["Year"] = df["Title"].apply(extract_year)
    df["Location"] = df["LocationRaw"].apply(extract_location)

    # 2. Drop rows missing Price or Year
    df = df.dropna(subset=["Price", "Year"])

    # 3. Remove obvious typos / extreme outliers (Rs. 500K – 150M)
    df = df[(df["Price"] >= 500_000) & (df["Price"] <= 150_000_000)]

    # 4. Keep only clean modeling columns (NO Price_Normalized / NO data leakage)
    df = df[["Brand", "Model", "Year", "Location", "Price"]].copy()
    df["Year"] = df["Year"].astype(int)

    # 5. Drop duplicate listings
    df = df.drop_duplicates()

    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} cleaned records to {output_path}")
    print(df.head(10))

if __name__ == "__main__":
    preprocess()