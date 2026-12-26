# Groww Options Research Assistant v3

## Run on Mac
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501

## Data sources
- Underlying daily candles: Yahoo Finance (`yfinance`), not a guaranteed live feed.
- Option chain: ICICI Direct Breeze API, requiring an ICICI Direct account, App Key, Secret Key and daily session token.
- News: Google News RSS headlines; verify primary sources.
- Execution: manual in Groww only. No orders are placed by this app.

## Security
Enter credentials only in the local app sidebar. Do not commit credentials, `.streamlit/secrets.toml`, or session tokens to GitHub.

## Important
This app is a research/screening tool, not a profit guarantee or personalized investment advice. Option prices and liquidity change quickly. Verify the exact contract, expiry, LTP, bid/ask, volume and OI in Groww immediately before execution.
