# trialapp.py
# Indian Market Date Insights & Trend Comments — PRO build
# - Robust yfinance fetching with retries & fallbacks
# - Canonical OHLC columns (even when Yahoo is quirky)
# - Safe date lookups (match by df.index.date)
# - n-1, n, n+1 Open/Close + trend + weekly/monthly/yearly/ATH/ATL flags
# - Keeps your "nearest trading day on or after" behavior intact

import re
import calendar
from typing import List, Optional, Tuple, Dict
from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Indian Market Date Insights & Trend Comments", page_icon="📊", layout="wide")

# -------------------- Symbol handling --------------------
INDEX_ALIASES: Dict[str, str] = {
    "nifty": "^NSEI",
    "nifty50": "^NSEI",
    "nifty 50": "^NSEI",
    "nifty-50": "^NSEI",
    "nse": "^NSEI",
    "banknifty": "^NSEBANK",
    "bank nifty": "^NSEBANK",
    "nifty bank": "^NSEBANK",
}

def to_ticker(user_text: str) -> str:
    s = (user_text or "").strip().lower()
    if s in INDEX_ALIASES:
        return INDEX_ALIASES[s]
    for k, v in INDEX_ALIASES.items():
        if k in s:
            return v
    if s.endswith(".ns") or s.startswith("^"):
        return user_text.strip()
    sym = re.sub(r"[^A-Za-z0-9]", "", user_text).upper()
    return (sym + ".NS") if sym else user_text.strip()

# -------------------- Date parsing --------------------
DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")

def parse_dates_from_text(text: str) -> List[date]:
    out: List[date] = []
    for d, m, y in DATE_RE.findall(text or ""):
        try:
            out.append(date(int(y), int(m), int(d)))
        except ValueError:
            pass
    seen, uniq = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq

# -------------------- Data normalization --------------------
def _flatten_and_map_columns(df: pd.DataFrame) -> pd.DataFrame:
    # Flatten MultiIndex -> strings
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [" ".join([str(x) for x in tup if x]).strip() for tup in df.columns]
    else:
        df.columns = [str(c) for c in df.columns]
    # Lowercase -> canonical names
    lower = [c.strip().lower() for c in df.columns]
    df.columns = lower
    col_map = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "adj close": "Adj Close",
        "volume": "Volume",
    }
    df.rename(columns={c: col_map.get(c, c) for c in df.columns}, inplace=True)
    return df

def _normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    # Normalize to midnight, drop tz, keep DatetimeIndex (not plain date)
    idx = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index = pd.DatetimeIndex(idx, name="Date")
    return df

def _ensure_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Make sure Open/High/Low/Close exist and are numeric. If Close missing, use Adj Close.
       If Open missing everywhere, as a last resort copy Close (so we can still display something)."""
    cols = set(df.columns)
    if "Close" not in cols and "Adj Close" in cols:
        df["Close"] = df["Adj Close"]
    for c in ["Open", "High", "Low", "Close"]:
        if c not in df.columns:
            df[c] = np.nan
    # cast to float where possible
    for c in ["Open", "High", "Low", "Close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # last resort: if Open is still all NaN but Close exists, copy Close
    if df["Open"].isna().all() and not df["Close"].isna().all():
        df["Open"] = df["Close"]
    return df[["Open", "High", "Low", "Close"]].join(df.drop(columns=[c for c in ["Open","High","Low","Close"] if c in df.columns]))

def _fetch_via_download(ticker: str, start: date, end: date) -> pd.DataFrame:
    return yf.download(ticker, start=start, end=end + timedelta(days=1),
                       auto_adjust=False, progress=False, threads=False)

def _fetch_via_ticker_history(ticker: str, start: date, end: date, auto_adjust: bool) -> pd.DataFrame:
    return yf.Ticker(ticker).history(start=start, end=end + timedelta(days=1),
                                     interval="1d", auto_adjust=auto_adjust, actions=False)

@st.cache_data(show_spinner=False)
def fetch_history(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Resilient fetch with fallbacks."""
    attempts = []
    for fn in (
        lambda: _fetch_via_download(ticker, start, end),
        lambda: _fetch_via_ticker_history(ticker, start, end, auto_adjust=False),
        lambda: _fetch_via_ticker_history(ticker, start, end, auto_adjust=True),
    ):
        try:
            df = fn()
            if df is None or df.empty:
                continue
            df = df.copy()
            df = _flatten_and_map_columns(df)
            df = _normalize_index(df)
            df = _ensure_ohlc(df)
            # if still nothing usable, skip
            if {"Open", "Close"}.issubset(df.columns) and not df["Close"].isna().all():
                return df
            attempts.append("got dataframe but OHLC invalid")
        except Exception as e:
            attempts.append(str(e))
            continue
    return pd.DataFrame()  # all attempts failed

# -------------------- Trading day logic (unchanged behavior) --------------------
def nearest_trading_day_on_or_after(target: date, trading_days: List[date]) -> Optional[date]:
    for d in sorted(trading_days):
        if d >= target:
            return d
    return None

def get_prev_next_trading_days(curr: date, trading_days: List[date]) -> Tuple[Optional[date], Optional[date]]:
    arr = sorted(trading_days)
    try:
        i = arr.index(curr)
    except ValueError:
        return (None, None)
    prev_d = arr[i - 1] if i - 1 >= 0 else None
    next_d = arr[i + 1] if i + 1 < len(arr) else None
    return prev_d, next_d

# -------------------- Period bounds & extremes --------------------
def week_bounds(d: date) -> Tuple[date, date]:
    start = d - timedelta(days=d.weekday())
    end = start + timedelta(days=6)
    return start, end

def month_bounds(d: date) -> Tuple[date, date]:
    last = calendar.monthrange(d.year, d.month)[1]
    return date(d.year, d.month, 1), date(d.year, d.month, last)

def year_bounds(d: date) -> Tuple[date, date]:
    return date(d.year, 1, 1), date(d.year, 12, 31)

def _mask_range(df: pd.DataFrame, start_d: date, end_d: date) -> pd.Series:
    di = df.index.date
    return (di >= start_d) & (di <= end_d)

def period_extremes(df: pd.DataFrame, start: date, end: date) -> Dict[str, Optional[object]]:
    if "High" not in df.columns or "Low" not in df.columns:
        return {"high": None, "low": None, "high_date": None, "low_date": None}
    seg = df.loc[_mask_range(df, start, end)]
    if seg.empty:
        return {"high": None, "low": None, "high_date": None, "low_date": None}
    high_val = float(seg["High"].max())
    low_val = float(seg["Low"].min())
    high_date = seg.index[seg["High"].values.argmax()].date()
    low_date = seg.index[seg["Low"].values.argmin()].date()
    return {"high": high_val, "low": low_val, "high_date": high_date, "low_date": low_date}

# -------------------- Row & price helpers --------------------
def row_by_date(df: pd.DataFrame, d: Optional[date]) -> Optional[pd.Series]:
    if d is None: return None
    sel = df.loc[df.index.date == d]
    if sel.empty: return None
    return sel.iloc[0]

def get_price(row: Optional[pd.Series], key: str, alt_key: Optional[str] = None) -> Optional[float]:
    if row is None: return None
    if key in row and pd.notna(row[key]): 
        try: return float(row[key])
        except Exception: pass
    if alt_key and alt_key in row and pd.notna(row[alt_key]):
        try: return float(row[alt_key])
        except Exception: pass
    return None

# -------------------- Trend logic --------------------
def trend_comment(prev_close: Optional[float], curr_close: Optional[float], next_close: Optional[float]) -> str:
    def ok(x): return x is not None and not (isinstance(x, float) and np.isnan(x))
    if not ok(curr_close): return "No data to assess trend."
    pc = (curr_close - prev_close) if ok(prev_close) else None
    cn = (next_close - curr_close) if ok(next_close) else None
    if pc is None and cn is None: return "Insufficient adjacent data for trend."
    if pc is None:
        if cn > 0: return "Up move from event day continues."
        if cn < 0: return "Down move from event day begins (possible reversal)."
        return "Next session unchanged; trend unclear."
    if cn is None:
        if pc > 0: return "Up day into event; next session missing."
        if pc < 0: return "Down day into event; next session missing."
        return "Flat day into event; next session missing."
    if pc > 0 and cn > 0: return "Bullish continuation."
    if pc < 0 and cn < 0: return "Bearish continuation."
    if pc > 0 and cn < 0: return "Possible reversal after up day."
    if pc < 0 and cn > 0: return "Possible reversal after down day."
    if pc == 0 and cn == 0: return "Two-session flat; indecisive."
    if pc == 0 and cn > 0: return "Breakout after flat day."
    if pc == 0 and cn < 0: return "Breakdown after flat day."
    return "Trend unclear."

# -------------------- Single-date analysis --------------------
def analyze_single_date(df_all: pd.DataFrame, raw_date: date) -> Dict[str, object]:
    if df_all.empty:
        return {"error": "No historical data available."}

    trading_days: List[date] = list(df_all.index.date)
    n_date = nearest_trading_day_on_or_after(raw_date, trading_days)
    if n_date is None:
        return {"error": f"No trading day on/after {raw_date.strftime('%d/%m/%Y')} in data."}

    prev_d, next_d = get_prev_next_trading_days(n_date, trading_days)

    r_prev = row_by_date(df_all, prev_d)
    r_curr = row_by_date(df_all, n_date)
    r_next = row_by_date(df_all, next_d)

    prev_open  = get_price(r_prev, "Open")
    prev_close = get_price(r_prev, "Close", "Adj Close")
    curr_open  = get_price(r_curr, "Open")
    curr_close = get_price(r_curr, "Close", "Adj Close")
    next_open  = get_price(r_next, "Open")
    next_close = get_price(r_next, "Close", "Adj Close")

    w_start, w_end = week_bounds(n_date)
    m_start, m_end = month_bounds(n_date)
    y_start, y_end = year_bounds(n_date)

    ext_week  = period_extremes(df_all, w_start, w_end)
    ext_month = period_extremes(df_all, m_start, m_end)
    ext_year  = period_extremes(df_all, y_start, y_end)

    # All-time extremes within fetched window (use High/Low)
    all_time_high_date = df_all.index[df_all["High"].values.argmax()].date() if "High" in df_all.columns else None
    all_time_low_date  = df_all.index[df_all["Low"].values.argmin()].date()  if "Low"  in df_all.columns else None

    flags: List[str] = []
    if ext_week["high_date"]  == n_date: flags.append("Weekly high made on this date")
    if ext_week["low_date"]   == n_date: flags.append("Weekly low made on this date")
    if ext_month["high_date"] == n_date: flags.append("Monthly high made on this date")
    if ext_month["low_date"]  == n_date: flags.append("Monthly low made on this date")
    if ext_year["high_date"]  == n_date: flags.append("Yearly high made on this date")
    if ext_year["low_date"]   == n_date: flags.append("Yearly low made on this date")
    if all_time_high_date     == n_date: flags.append("All-time high made on this date")
    if all_time_low_date      == n_date: flags.append("All-time low made on this date")

    comment = trend_comment(prev_close, curr_close, next_close)
    if flags:
        comment += " | " + " | ".join(flags)

    return {
        "raw_input_date": raw_date,
        "event_trading_date": n_date,
        "prev_open": prev_open,   "prev_close": prev_close,
        "curr_open": curr_open,   "curr_close": curr_close,
        "next_open": next_open,   "next_close": next_close,
        "comment": comment,
    }

# -------------------- UI --------------------
st.markdown("## 📊 Indian Market Date Insights & Trend Comments")

col1, col2 = st.columns([1, 1])
with col1:
    instrument_input = st.text_input("Instrument", value="RELIANCE", placeholder="Nifty 50, BankNifty, RELIANCE, TCS …")
with col2:
    event_block = st.text_area("Event name + dates (DD/MM/YYYY)",
                               value="12/07/2025, 14/06/2025, 05/12/2024, 19/08/2024",
                               height=110)

if st.button("Analyze 🚀"):
    ticker = to_ticker(instrument_input)
    dates = parse_dates_from_text(event_block)

    if not dates:
        st.error("No valid dates found in your input.")
        st.stop()

    # Keep your proven window logic
    start = min(dates) - timedelta(days=370)
    end   = max(dates) + timedelta(days=370)

    with st.spinner(f"Fetching data for {ticker} …"):
        df_all = fetch_history(ticker, start, end)

    if df_all.empty:
        st.error(f"No data found for {ticker}. Try another symbol.")
        st.stop()

    # ---- Optional quick sanity info in an expander (helps if anything goes off) ----
    with st.expander("Diagnostics (for sanity checks)"):
        st.write("Columns:", list(df_all.columns))
        st.write("First rows:", df_all.head(3))
        st.write("Last rows:", df_all.tail(3))

    results = [analyze_single_date(df_all, d) for d in dates]
    rows = []
    for r in results:
        if "event_trading_date" not in r:
            rows.append({
                "Input Date": r.get("raw_input_date"),
                "Trading Date (n)": None,
                "Open(n-1)": None, "Close(n-1)": None,
                "Open(n)": None,   "Close(n)": None,
                "Open(n+1)": None, "Close(n+1)": None,
                "Comment": r.get("error", "Unknown error"),
            })
        else:
            rows.append({
                "Input Date": r["raw_input_date"].strftime("%d/%m/%Y"),
                "Trading Date (n)": r["event_trading_date"].strftime("%d/%m/%Y"),
                "Open(n-1)": r["prev_open"],  "Close(n-1)": r["prev_close"],
                "Open(n)":   r["curr_open"],  "Close(n)":   r["curr_close"],
                "Open(n+1)": r["next_open"],  "Close(n+1)": r["next_close"],
                "Comment":   r["comment"],
            })

    st.subheader("Summary")
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
