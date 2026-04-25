"""Map exchange tickers to human-readable company names (static + optional Yahoo short_name)."""

from __future__ import annotations

from typing import Any, Mapping

# Nifty 50 style liquid names (tickers as traded on NSE). Used when no custom universe is sent.
# Data snapshots still come from Yahoo (`*.NS`); list may drift vs index rebalances.
SYMBOL_COMPANY_NAME: dict[str, str] = {
    "ADANIENT": "Adani Enterprises Limited",
    "ADANIPORTS": "Adani Ports and Special Economic Zone Limited",
    "APOLLOHOSP": "Apollo Hospitals Enterprise Limited",
    "ASIANPAINT": "Asian Paints Limited",
    "AXISBANK": "Axis Bank Limited",
    "BAJAJ-AUTO": "Bajaj Auto Limited",
    "BAJFINANCE": "Bajaj Finance Limited",
    "BAJAJFINSV": "Bajaj Finserv Limited",
    "BHARTIARTL": "Bharti Airtel Limited",
    "BPCL": "Bharat Petroleum Corporation Limited",
    "BRITANNIA": "Britannia Industries Limited",
    "CIPLA": "Cipla Limited",
    "COALINDIA": "Coal India Limited",
    "DIVISLAB": "Divi's Laboratories Limited",
    "DRREDDY": "Dr. Reddy's Laboratories Limited",
    "EICHERMOT": "Eicher Motors Limited",
    "GRASIM": "Grasim Industries Limited",
    "HCLTECH": "HCL Technologies Limited",
    "HDFCBANK": "HDFC Bank Limited",
    "HDFCLIFE": "HDFC Life Insurance Company Limited",
    "HEROMOTOCO": "Hero MotoCorp Limited",
    "HINDALCO": "Hindalco Industries Limited",
    "HINDUNILVR": "Hindustan Unilever Limited",
    "ICICIBANK": "ICICI Bank Limited",
    "ITC": "ITC Limited",
    "INDUSINDBK": "IndusInd Bank Limited",
    "INFY": "Infosys Limited",
    "JSWSTEEL": "JSW Steel Limited",
    "KOTAKBANK": "Kotak Mahindra Bank Limited",
    "LT": "Larsen & Toubro Limited",
    "M&M": "Mahindra & Mahindra Limited",
    "MARUTI": "Maruti Suzuki India Limited",
    "NTPC": "NTPC Limited",
    "NESTLEIND": "Nestlé India Limited",
    "ONGC": "Oil and Natural Gas Corporation Limited",
    "POWERGRID": "Power Grid Corporation of India Limited",
    "RELIANCE": "Reliance Industries Limited",
    "SBIN": "State Bank of India",
    "SBILIFE": "SBI Life Insurance Company Limited",
    "SHRIRAMFIN": "Shriram Finance Limited",
    "SUNPHARMA": "Sun Pharmaceutical Industries Limited",
    "TCS": "Tata Consultancy Services Limited",
    "TATACONSUM": "Tata Consumer Products Limited",
    "TATAMOTORS": "Tata Motors Limited",
    "TATASTEEL": "Tata Steel Limited",
    "TECHM": "Tech Mahindra Limited",
    "TITAN": "Titan Company Limited",
    "UPL": "UPL Limited",
    "ULTRACEMCO": "UltraTech Cement Limited",
    "WIPRO": "Wipro Limited",
}


def company_name_for_symbol(symbol: str) -> str:
    key = symbol.strip().upper()
    return SYMBOL_COMPANY_NAME.get(key, key)


def display_name_from_financials(symbol: str, financials: Mapping[str, Any] | None) -> str:
    """Prefer Yahoo `short_name` from live financials, then static table, then ticker."""
    if financials:
        sn = financials.get("short_name")
        if isinstance(sn, str) and sn.strip():
            return sn.strip()
        ln = financials.get("longName") or financials.get("long_name")
        if isinstance(ln, str) and ln.strip():
            return ln.strip()
    return company_name_for_symbol(symbol)
