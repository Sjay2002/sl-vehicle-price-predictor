# Data Card: Sri Lanka Used Vehicles (ikman.lk)

- **Source:** https://ikman.lk/en/ads/sri-lanka/cars
- **Collection Method:** Automated web scraping (`src/scrape.py`) using `requests` and `BeautifulSoup` with 2–4s polite delays.
- **Columns:**
  - `Brand` (Categorical): Vehicle manufacturer parsed from listing title.
  - `Model` (Categorical): Vehicle model parsed from listing title.
  - `Year` (Numerical): Manufacture year extracted from listing title.
  - `Location` (Categorical): Sri Lankan district/city parsed from listing metadata.
  - `Price` (Numerical, Target): Listed asking price in LKR (filtered to Rs. 500,000 – 150,000,000).
- **Known Limitations:**
  - Represents *asking prices* rather than final negotiated transaction prices.
  - Missing attributes such as mileage, engine capacity, fuel type, transmission, and accident/service history.
  - Fewer samples for luxury/rare vehicles (above Rs. 40M), which increases error on the upper tail.