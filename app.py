import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from tab_ballenas import render_whales_tab

# ================= CONFIGURACIÓN DE PÁGINA =================
st.set_page_config(
    page_title="Laboratorio Francotirador",
    page_icon="🎯",
    layout="wide",
)

# ================= CANDADO DE CONTRASEÑA =================
def check_password() -> bool:
    app_pwd = st.secrets.get("APP_PASSWORD", "kimosabi")
    if st.session_state.get("auth_ok"):
        return True

    st.title("🔒 Laboratorio Francotirador")
    pwd = st.text_input("Contraseña de acceso", type="password")
    if st.button("Entrar", type="primary"):
        if pwd == app_pwd:
            st.session_state["auth_ok"] = True
            st.rerun()
        else:
            st.error("Contraseña incorrecta.")
    return False


if not check_password():
    st.stop()


# ================= UTILIDADES =================
KNOWN_CRYPTOS = {
    "BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE",
    "AVAX", "LINK", "DOT", "SUI", "MATIC", "LTC", "UNI", "ATOM"
}


def detect_asset_type(raw_ticker: str, mode: str) -> tuple[str, str]:
    sym = raw_ticker.strip().upper().replace("/", "")
    if mode == "Acción":
        return "STOCK", sym
    if mode == "Cripto":
        if not sym.endswith(("USDT", "USDC", "BUSD")):
            sym = sym.replace("-USD", "") + "USDT"
        return "CRYPTO", sym

    # Auto-detección
    if sym.endswith(("USDT", "USDC", "BUSD")):
        return "CRYPTO", sym
    if sym.endswith("-USD"):
        return "CRYPTO", sym.replace("-USD", "") + "USDT"
    if sym in KNOWN_CRYPTOS:
        return "CRYPTO", sym + "USDT"
    return "STOCK", sym


def send_discord(msg: str) -> tuple[bool, str]:
    webhook = st.secrets.get("DISCORD_WEBHOOK_URL", "")
    if not webhook:
        return False, "No hay DISCORD_WEBHOOK_URL configurada en Streamlit Secrets."
    try:
        r = requests.post(webhook, json={"content": msg[:1950]}, timeout=15)
        if r.status_code in (200, 204):
            return True, "Enviado a Discord."
        return False, f"Error Discord ({r.status_code}): {r.text}"
    except Exception as e:
        return False, f"Error enviando a Discord: {e}"


# ================= MOTOR REGLA #1 (ACCIONES) =================
def get_row(df: pd.DataFrame, names: list[str]) -> pd.Series | None:
    for n in names:
        if n in df.index:
            s = df.loc[n].dropna()
            if len(s) >= 2:
                return s.iloc[::-1]
    return None


def calc_cagr(series: pd.Series | None) -> float | None:
    if series is None or len(series) < 2:
        return None
    s0, s1 = float(series.iloc[0]), float(series.iloc[-1])
    n = len(series) - 1
    if s0 <= 0 or s1 <= 0 or n <= 0:
        return None
    return (s1 / s0) ** (1 / n) - 1


def calc_return_metric(inc, bal, info) -> tuple[float | None, str]:
    sector = info.get("sector", "")
    if "Financial" in sector:
        roe = info.get("returnOnEquity")
        return (float(roe), "ROE") if roe is not None else (None, "ROE")

    ebit = get_row(inc, ["EBIT", "Operating Income"])
    equity = get_row(bal, ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"])
    debt = get_row(bal, ["Total Debt", "Long Term Debt"])
    cash = get_row(bal, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"])
    if ebit is None or equity is None:
        return None, "ROIC"

    nopat = float(ebit.iloc[-1]) * 0.79
    inv_cap = float(equity.iloc[-1]) + (float(debt.iloc[-1]) if debt is not None else 0.0) - (float(cash.iloc[-1]) if cash is not None else 0.0)
    if inv_cap <= 0:
        roe = info.get("returnOnEquity")
        return (float(roe), "ROE*") if roe is not None else (None, "ROIC")
    return nopat / inv_cap, "ROIC"


def analyze_rule1(symbol: str) -> dict | None:
    try:
        tk = yf.Ticker(symbol)
        info = tk.info or {}
        inc, bal, cf = tk.income_stmt, tk.balance_sheet, tk.cashflow
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        eps = info.get("trailingEps")
        pe = info.get("trailingPE")

        if not price or inc is None or inc.empty or bal is None or bal.empty or cf is None or cf.empty:
            return None

        ret_val, ret_type = calc_return_metric(inc, bal, info)
        sales_g = calc_cagr(get_row(inc, ["Total Revenue", "Operating Revenue"]))
        eps_g = calc_cagr(get_row(inc, ["Diluted EPS", "Basic EPS", "Net Income"]))
        equity_g = calc_cagr(get_row(bal, ["Stockholders Equity", "Common Stock Equity"]))
        fcf_g = calc_cagr(get_row(cf, ["Free Cash Flow"]))

        metrics = [ret_val, sales_g, eps_g, equity_g, fcf_g]
        score = sum(1 for m in metrics if m is not None and m >= 0.10)

        valid_g = [g for g in [eps_g, equity_g, sales_g] if g is not None and g > 0]
        sticker, mos, diff_stick = None, None, None
        if valid_g and eps and eps > 0:
            g = min(min(valid_g), 0.20)
            fut_eps = eps * ((1 + g) ** 10)
            r1_pe = min(g * 100 * 2, 30.0)
            fut_pe = min(r1_pe, pe) if (pe and pe > 0) else r1_pe
            sticker = (fut_eps * fut_pe) / ((1.15) ** 10)
            mos = sticker * 0.50
            diff_stick = ((price - sticker) / sticker) * 100

        if mos and price <= mos:
            status = "🟢 GANGA"
        elif sticker and price <= sticker:
            status = "🔵 JUSTO"
        elif sticker:
            status = "🔴 CARA"
        else:
            status = "⚪ SIN VALUACIÓN"

        return {
            "Nombre": info.get("shortName", symbol),
            "Sector": info.get("sector", "N/A"),
            "Score": score,
            "Tipo": ret_type,
            "Ret%": round(ret_val * 100, 1) if ret_val is not None else None,
            "SalesG%": round(sales_g * 100, 1) if sales_g is not None else None,
            "EPSG%": round(eps_g * 100, 1) if eps_g is not None else None,
            "EqG%": round(equity_g * 100, 1) if equity_g is not None else None,
            "FCFG%": round(fcf_g * 100, 1) if fcf_g is not None else None,
            "Precio": round(price, 2),
            "Sticker": round(sticker, 2) if sticker else None,
            "MOS": round(mos, 2) if mos else None,
            "vsStick%": round(diff_stick, 1) if diff_stick is not None else None,
            "Estado": status,
        }
    except Exception:
        return None


# ================= MOTOR ACCIONES 2H (ATR x2.0 | TOPE 25%) =================
def run_stock_pipeline(symbol: str, capital: float, mc_runs: int) -> dict | None:
    df = yf.Ticker(symbol).history(period="729d", interval="1h", auto_adjust=True)
    if df.empty or len(df) < 250:
        return None

    df_2h = df.resample("2h").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna()

    df_2h["EMA200"] = df_2h["Close"].ewm(span=200, adjust=False).mean()
    df_2h["DC_HIGH_20"] = df_2h["High"].rolling(20).max().shift(1)
    df_2h["DC_LOW_10"] = df_2h["Low"].rolling(10).min().shift(1)

    prev_close = df_2h["Close"].shift(1)
    tr = pd.concat([
        df_2h["High"] - df_2h["Low"],
        (df_2h["High"] - prev_close).abs(),
        (df_2h["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df_2h["ATR14"] = tr.rolling(14).mean()
    df_2h = df_2h.dropna()
    if len(df_2h) < 30:
        return None

    risk_pct = 0.01
    max_pos_pct = 0.25
    atr_mult = 2.0
    comm = 0.0005
    risk_budget = capital * risk_pct

    trades = []
    in_pos = False
    entry_p, stop_p, shares = 0.0, 0.0, 0.0

    for _, row in df_2h.iterrows():
        if not in_pos:
            if row["Close"] > row["EMA200"] and row["Close"] > row["DC_HIGH_20"] and row["ATR14"] > 0:
                entry_p = float(row["Close"]) * (1 + comm)
                rps = float(row["ATR14"]) * atr_mult
                stop_p = entry_p - rps
                shares = min(risk_budget / rps, (capital * max_pos_pct) / entry_p)
                if shares > 0:
                    in_pos = True
        else:
            exit_p, is_gap = None, False
            if row["Open"] <= stop_p:
                exit_p, is_gap = float(row["Open"]) * (1 - comm), True
            elif row["Low"] <= stop_p:
                exit_p = stop_p * (1 - comm)
            elif row["Close"] < row["DC_LOW_10"]:
                exit_p = float(row["Close"]) * (1 - comm)

            if exit_p is not None:
                pnl = (exit_p - entry_p) * shares
                trades.append({"R": pnl / risk_budget, "Gap": is_gap})
                in_pos = False

    # Señal en vivo (última vela cerrada)
    last = df_2h.iloc[-2]
    live_p = float(df_2h.iloc[-1]["Close"])
    trend = "ALCISTA" if last["Close"] > last["EMA200"] else "BAJISTA"
    if last["Close"] > last["EMA200"] and last["Close"] > last["DC_HIGH_20"]:
        signal = "🟢 COMPRAR"
    elif last["Close"] < last["DC_LOW_10"]:
        signal = "🔴 VENDER / STOP"
    else:
        signal = "⚪ ESPERAR"

    rps_live = float(last["ATR14"]) * atr_mult
    stop_live = float(last["Close"]) - rps_live
    qty_live = min(risk_budget / rps_live, (capital * max_pos_pct) / float(last["Close"])) if rps_live > 0 else 0.0

    # Métricas + Monte Carlo
    rs = np.array([t["R"] for t in trades])
    if len(rs) == 0:
        return None
    wins, losses = rs[rs > 0], rs[rs <= 0]
    pf = float(abs(wins.sum() / losses.sum())) if len(losses) > 0 and losses.sum() != 0 else 99.0
    win_rate = float(len(wins) / len(rs) * 100)
    total_r = float(rs.sum())
    worst_r = float(rs.min())
    gaps = sum(1 for t in trades if t["Gap"])

    eq_real = capital
    for r in rs:
        eq_real = max(0.0, eq_real + eq_real * risk_pct * r)

    mc = run_montecarlo_r(rs, capital, risk_pct, mc_runs)
