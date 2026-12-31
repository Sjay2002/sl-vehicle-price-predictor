# sl-vehicle-price-predictor
ML assignment
# Sri Lanka Used Vehicle Price Predictor

A machine learning application that predicts fair market prices (in LKR) for used cars in Sri Lanka using listings scraped from **ikman.lk**. Built for the **CM4371 – Machine Learning & Pattern Recognition** continuous assessment.

## Links
- **Live Deployed App:** https://sl-vehicle-price-predictor-azu4hyc77sdcaxmfgg63ic.streamlit.app/
- **Published Dataset (Hugging Face):** https://huggingface.co/datasets/SavidyaSithu/sl-used-vehicle-prices
- **Data Source:** https://ikman.lk/en/ads/sri-lanka/cars

## Project Structure
- `data/` — Raw and cleaned CSV datasets plus `DATA_CARD.md`
- `src/scrape.py` — Web scraper for ikman.lk car listings
- `src/preprocess.py` — Data cleaning and feature extraction (no data leakage)
- `src/train.py` — Baseline Linear Regression vs. Optuna-tuned CatBoost Regressor + SHAP explainability
- `models/` — Saved CatBoost model (`catboost_vehicle_price.cbm`) and `metadata.json`
- `outputs/plots/` — Actual vs. Predicted, Residuals, and SHAP summary plots
- `app/streamlit_app.py` — Interactive Streamlit web application

## Setup & Run Locally
```bash
git clone [https://github.com/](https://github.com/)Sjay2002/sl-vehicle-price-predictor.git
cd sl-vehicle-price-predictor
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py