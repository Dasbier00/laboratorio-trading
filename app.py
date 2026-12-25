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

    if pf >= 1.50 and total_r >= 6.0 and worst_r >= -2.5 and mc["p95_dd"] <= 20.0:
        verdict = "✅ CANDIDATA TOP"
    elif pf >= 1.25 and total_r > 0:
        verdict = "🟡 OBSERVACIÓN"
    else:
        verdict = "❌ DESCARTAR"

    return {
        "tipo": "STOCK",
        "symbol": symbol,
        "regla1": analyze_rule1(symbol),
        "trades": len(rs),
        "win_rate": win_rate,
        "pf": pf,
        "total_r": total_r,
        "worst_r": worst_r,
        "gaps": gaps,
        "eq_real": eq_real,
        "mc": mc,
        "verdict": verdict,
        "live": {
            "precio_vivo": live_p,
            "cierre": float(last["Close"]),
            "ema200": float(last["EMA200"]),
            "techo": float(last["DC_HIGH_20"]),
            "piso": float(last["DC_LOW_10"]),
            "stop_atr": stop_live,
            "qty": qty_live,
            "monto": qty_live * float(last["Close"]),
            "tendencia": trend,
            "senal": signal,
        },
    }


# ================= MOTOR CRIPTO 4H (DONCHIAN 20/10 + EMA 200) =================
def fetch_binance_4h(symbol: str, total_bars: int = 4400) -> pd.DataFrame | None:
    url = "https://data-api.binance.vision/api/v3/klines"
    all_rows = []
    end_time = None

    while len(all_rows) < total_bars:
        params = {"symbol": symbol, "interval": "4h", "limit": 1000}
        if end_time is not None:
            params["endTime"] = end_time
        try:
            r = requests.get(url, params=params, timeout=15)
            if r.status_code != 200:
                break
            data = r.json()
            if not data:
                break
            all_rows = data + all_rows
            end_time = data[0][0] - 1
            if len(data) < 1000:
                break
            time.sleep(0.05)
        except Exception:
            break

    if len(all_rows) < 250:
        return None

    df = pd.DataFrame(
        [[int(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4]), float(v[5])] for v in all_rows],
        columns=["ts", "Open", "High", "Low", "Close", "Volume"],
    ).drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)

    df["EMA200"] = df["Close"].ewm(span=200, adjust=False, min_periods=200).mean()
    df["DC_HIGH_20"] = df["High"].rolling(20).max().shift(1)
    df["DC_LOW_10"] = df["Low"].rolling(10).min().shift(1)
    return df.dropna().reset_index(drop=True)


def run_crypto_pipeline(symbol: str, capital: float, mc_runs: int) -> dict | None:
    df = fetch_binance_4h(symbol)
    if df is None or len(df) < 30:
        return None

    risk_pct = 0.01
    comm = 0.001  # 0.10% por lado Binance Spot
    risk_budget = capital * risk_pct

    trades = []
    in_pos = False
    entry_p, units = 0.0, 0.0

    for _, row in df.iterrows():
        c, dh, dl, ema = float(row["Close"]), float(row["DC_HIGH_20"]), float(row["DC_LOW_10"]), float(row["EMA200"])
        if not in_pos:
            if c > dh and c > ema and c > dl:
                entry_p = c * (1 + comm)
                risk_unit = entry_p - dl
                if risk_unit > 0:
                    units = risk_budget / risk_unit
                    max_inv = capital * 0.95
                    if units * entry_p > max_inv:
                        units = max_inv / entry_p
                    in_pos = True
        else:
            if c < dl:
                exit_p = c * (1 - comm)
                pnl = (exit_p - entry_p) * units
                trades.append({"R": pnl / risk_budget})
                in_pos = False

    last = df.iloc[-2]
    live_p = float(df.iloc[-1]["Close"])
    trend = "ALCISTA" if last["Close"] > last["EMA200"] else "BAJISTA"
    if last["Close"] > last["EMA200"] and last["Close"] > last["DC_HIGH_20"]:
        signal = "🟢 COMPRAR"
    elif last["Close"] < last["DC_LOW_10"]:
        signal = "🔴 VENDER / STOP"
    else:
        signal = "⚪ ESPERAR"

    ru = float(last["Close"]) - float(last["DC_LOW_10"])
    qty_live = min(risk_budget / ru, (capital * 0.95) / float(last["Close"])) if ru > 0 else 0.0

    rs = np.array([t["R"] for t in trades])
    if len(rs) == 0:
        return None
    wins, losses = rs[rs > 0], rs[rs <= 0]
    pf = float(abs(wins.sum() / losses.sum())) if len(losses) > 0 and losses.sum() != 0 else 99.0
    win_rate = float(len(wins) / len(rs) * 100)
    total_r = float(rs.sum())
    worst_r = float(rs.min())

    eq_real = capital
    for r in rs:
        eq_real = max(0.0, eq_real + eq_real * risk_pct * r)

    mc = run_montecarlo_r(rs, capital, risk_pct, mc_runs)

    if pf >= 1.50 and mc["prob_profit"] >= 70.0 and mc["p95_dd"] <= 20.0:
        verdict = "✅ APROBADA"
    elif pf >= 1.20 and total_r > 0:
        verdict = "🟡 OBSERVACIÓN"
    else:
        verdict = "❌ DESCARTAR"

    return {
        "tipo": "CRYPTO",
        "symbol": symbol,
        "regla1": None,
        "trades": len(rs),
        "win_rate": win_rate,
        "pf": pf,
        "total_r": total_r,
        "worst_r": worst_r,
        "gaps": 0,
        "eq_real": eq_real,
        "mc": mc,
        "verdict": verdict,
        "live": {
            "precio_vivo": live_p,
            "cierre": float(last["Close"]),
            "ema200": float(last["EMA200"]),
            "techo": float(last["DC_HIGH_20"]),
            "piso": float(last["DC_LOW_10"]),
            "stop_atr": float(last["DC_LOW_10"]),
            "qty": qty_live,
            "monto": qty_live * float(last["Close"]),
            "tendencia": trend,
            "senal": signal,
        },
    }


def run_montecarlo_r(r_arr: np.ndarray, capital: float, risk_pct: float, runs: int) -> dict:
    rng = np.random.default_rng(42)
    n = len(r_arr)
    final_eq, max_dds = [], []
    sample_curves = {}

    for i in range(runs):
        sample = rng.choice(r_arr, size=n, replace=True)
        eq = capital
        peak = eq
        mdd = 0.0
        curve = [eq]

        for r in sample:
            eq = max(0.0, eq + eq * risk_pct * r)
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak if peak > 0 else 1.0
            if dd > mdd:
                mdd = dd
            if i < 20:
                curve.append(eq)

        final_eq.append(eq)
        max_dds.append(mdd * 100.0)
        if i < 20:
            sample_curves[f"Sim {i+1}"] = curve

    fe = np.array(final_eq)
    dd_arr = np.array(max_dds)

    return {
        "med_eq": float(np.median(fe)),
        "p05_eq": float(np.percentile(fe, 5)),
        "p95_eq": float(np.percentile(fe, 95)),
        "med_dd": float(np.median(dd_arr)),
        "p95_dd": float(np.percentile(dd_arr, 95)),
        "prob_profit": float(np.mean(fe > capital) * 100.0),
        "curves_df": pd.DataFrame(sample_curves),
    }


# ================= INTERFAZ PRINCIPAL =================
vista = st.radio(
    "Sección:",
    ["🎯 Laboratorio Francotirador", "🐋 Flujo Acumulado"],
    horizontal=True,
    label_visibility="collapsed",
)

if vista == "🎯 Laboratorio Francotirador":
    st.title("🎯 Laboratorio Francotirador")
    st.caption("Audita cualquier Acción (Regla #1 + 2H ATR x2.0) o Cripto (4H Donchian + EMA 200) bajo demanda.")

    col_a, col_b, col_c = st.columns([2, 1, 1])
    with col_a:
        ticker_in = st.text_input("Ticker (ej. FIX, PLTR, SLV, BTCUSDT, SOL)", value="FIX")
    with col_b:
        mode_in = st.selectbox("Tipo de activo", ["Auto-detectar", "Acción", "Cripto"])
    with col_c:
        capital_in = st.number_input("Capital base ($ USD)", min_value=1000.0, value=10000.0, step=1000.0)

    if st.button("🚀 Correr Auditoría Completa", type="primary", use_container_width=True):
        asset_type, clean_sym = detect_asset_type(ticker_in, mode_in)
        with st.spinner(f"Analizando {clean_sym} ({'Acción 2H' if asset_type == 'STOCK' else 'Cripto 4H'}) + 1,000 corridas Monte Carlo..."):
            if asset_type == "STOCK":
                res = run_stock_pipeline(clean_sym, capital_in, 1000)
            else:
                res = run_crypto_pipeline(clean_sym, capital_in, 1000)

        if res is None:
            st.error(f"No se pudieron obtener suficientes datos o trades para `{clean_sym}`. Revisa el ticker.")
        else:
            st.session_state["last_result"] = res

    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        mc = res["mc"]
        live = res["live"]

        st.divider()
        st.subheader(f"{res['symbol']} — Veredicto: {res['verdict']}")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Trades", res["trades"], f"WinRate {res['win_rate']:.1f}%")
        c2.metric("Profit Factor", f"{res['pf']:.2f}", f"Total {res['total_r']:+.2f}R")
        c3.metric("Capital Real", f"${res['eq_real']:,.0f}", f"MC Med ${mc['med_eq']:,.0f}")
        c4.metric("Peor 5% (P05)", f"${mc['p05_eq']:,.0f}", f"Prob+ {mc['prob_profit']:.1f}%")
        c5.metric("DD Peor 5%", f"-{mc['p95_dd']:.1f}%", f"Peor R {res['worst_r']:.2f}R")

        if res["tipo"] == "STOCK" and res["regla1"]:
            r1 = res["regla1"]
            st.markdown("### 📊 Fundamental — Regla #1")
            f1, f2, f3, f4 = st.columns(4)
            f1.metric("Score Regla #1", f"{r1['Score']}/5", r1["Estado"])
            f2.metric(r1["Tipo"], f"{r1['Ret%']}%" if r1["Ret%"] is not None else "N/A", r1["Sector"])
            f3.metric("Precio vs Sticker", f"${r1['Precio']}", f"Sticker ${r1['Sticker']}" if r1["Sticker"] else "N/A")
            f4.metric("MOS (50%)", f"${r1['MOS']}" if r1["MOS"] else "N/A", f"{r1['vsStick%']}%" if r1["vsStick%"] is not None else "")

        st.markdown("### 📡 Estado en Vivo (Última vela cerrada)")
        l1, l2, l3, l4 = st.columns(4)
        l1.metric("Señal Actual", live["senal"], live["tendencia"])
        l2.metric("Precio Vivo", f"${live['precio_vivo']:,.2f}", f"EMA200 ${live['ema200']:,.2f}")
        l3.metric("Techo / Piso Donchian", f"${live['techo']:,.2f}", f"Piso ${live['piso']:,.2f}")
        l4.metric("Stop / Tamaño 1%", f"${live['stop_atr']:,.2f}", f"{live['qty']:.4f} uds (~${live['monto']:,.0f})")

        st.markdown("### 🎲 Monte Carlo Bootstrap (20 curvas de muestra de 1,000 corridas)")
        st.line_chart(mc["curves_df"], height=300)

        if st.button("📤 Guardar resumen en Discord"):
            fecha = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            r1_txt = ""
            if res["regla1"]:
                r1 = res["regla1"]
                r1_txt = f"\n• **Regla #1:** `{r1['Score']}/5` | {r1['Tipo']} `{r1['Ret%']}%` | {r1['Estado']} (Sticker `${r1['Sticker']}`)"
            msg = (
                f"🎯 **LABORATORIO FRANCOTIRADOR — {res['symbol']}** (`{fecha}`)\n"
                f"• **Veredicto:** {res['verdict']}\n"
                f"• **Backtest:** `{res['trades']} trades` | WR `{res['win_rate']:.1f}%` | PF `{res['pf']:.2f}` | `{res['total_r']:+.2f}R` | Gaps `{res['gaps']}`\n"
                f"• **Monte Carlo (1,000):** Med `${mc['med_eq']:,.0f}` | P05 `${mc['p05_eq']:,.0f}` | DD P95 `-{mc['p95_dd']:.1f}%` | Prob+ `{mc['prob_profit']:.1f}%`"
                f"{r1_txt}\n"
                f"• **En vivo:** {live['senal']} ({live['tendencia']}) | Precio `${live['precio_vivo']:,.2f}` | Stop `${live['stop_atr']:,.2f}`"
            )
            ok, info_msg = send_discord(msg)
            if ok:
                st.success(info_msg)
            else:
                st.warning(info_msg)
else:
    render_whales_tab()
