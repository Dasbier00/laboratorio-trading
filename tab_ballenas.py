from datetime import date, datetime, time as dt_time, timezone
import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

BINANCE_URL = "https://data-api.binance.vision/api/v3/klines"
CRYPTO_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
STOCK_WATCHLIST = [
    "GOOGL", "IBKR", "FIX", "NVDA", "TSM", "AVGO", "MSFT", "META", "AAPL", "PLTR",
    "AVAV", "GE", "KTOS", "HWM", "RTX", "MU",
]


def _fmt_usd(val: float) -> str:
    sign = "+" if val >= 0 else "-"
    av = abs(val)
    if av >= 1_000_000_000:
        return f"{sign}${av / 1_000_000_000:.2f}B"
    if av >= 1_000_000:
        return f"{sign}${av / 1_000_000:.2f}M"
    if av >= 1_000:
        return f"{sign}${av / 1_000:.1f}k"
    return f"{sign}${av:,.0f}"


@st.cache_data(ttl=300, show_spinner=False)
def fetch_crypto_cvd(symbol: str, start_date: date) -> pd.DataFrame:
    """Descarga velas 1H de Binance y calcula el CVD (Flujo Neto Acumulado en USD)."""
    start_dt = datetime.combine(start_date, dt_time.min, tzinfo=timezone.utc)
    start_ms = int(start_dt.timestamp() * 1000)
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    rows = []
    cur_ms = start_ms
    for _ in range(10):  # Hasta ~10,000 horas (~1 año)
        r = requests.get(
            BINANCE_URL,
            params={"symbol": symbol, "interval": "1h", "startTime": cur_ms, "limit": 1000},
            timeout=15,
        )
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        last_open_ms = int(batch[-1][0])
        if len(batch) < 1000 or last_open_ms >= now_ms - 3_600_000:
            break
        cur_ms = last_open_ms + 3_600_000

    if not rows:
        return pd.DataFrame()

    records = []
    for k in rows:
        quote_vol = float(k[7])        # Volumen total USD
        taker_buy = float(k[10])       # Compras agresivas USD
        net_delta = (2.0 * taker_buy) - quote_vol
        records.append({
            "Fecha": pd.to_datetime(int(k[0]), unit="ms", utc=True),
            "Precio": float(k[4]),
            "Delta_USD": net_delta,
        })

    df = pd.DataFrame(records).drop_duplicates(subset=["Fecha"]).sort_values("Fecha")
    df["CVD_USD"] = df["Delta_USD"].cumsum()
    df["CVD_M"] = df["CVD_USD"] / 1_000_000.0
    df["Activo"] = symbol
    return df


@st.cache_data(ttl=900, show_spinner=False)
def fetch_stock_institutional_flow(tickers: list[str], insider_days: int) -> pd.DataFrame:
    """Calcula CMF (20 días) y balance neto de Insiders (Form 4) por ticker."""
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=insider_days)
    summary = []

    for sym in tickers:
        cmf_val = np.nan
        buy_usd, sell_usd = 0.0, 0.0
        try:
            tk = yf.Ticker(sym)

            # 1. Chaikin Money Flow (20 días)
            hist = tk.history(period="3mo", interval="1d", auto_adjust=True)
            if hist is not None and len(hist) >= 20:
                hl = (hist["High"] - hist["Low"]).replace(0, np.nan)
                mfm = ((hist["Close"] - hist["Low"]) - (hist["High"] - hist["Close"])) / hl
                mfv = mfm.fillna(0.0) * hist["Volume"]
                vol_20 = hist["Volume"].rolling(20).sum()
                cmf_series = mfv.rolling(20).sum() / vol_20.replace(0, np.nan)
                if pd.notna(cmf_series.iloc[-1]):
                    cmf_val = float(cmf_series.iloc[-1])

            # 2. Balance acumulado de Insiders (Form 4)
            ins = tk.insider_transactions
            if ins is not None and not ins.empty and "Start Date" in ins.columns:
                df_i = ins.copy()
                df_i["Start Date"] = pd.to_datetime(df_i["Start Date"], errors="coerce").dt.tz_localize(None)
                df_i = df_i[df_i["Start Date"] >= cutoff]

                for _, row in df_i.iterrows():
                    desc = f"{row.get('Transaction', '')} {row.get('Text', '')}".lower()
                    if any(skip in desc for skip in ["gift", "award", "grant", "option", "conversion"]):
                        continue
                    val = row.get("Value", 0)
                    val = float(val) if pd.notna(val) else 0.0
                    if val <= 0:
                        continue
                    if "purchase" in desc or "buy" in desc:
                        buy_usd += val
                    elif "sale" in desc or "sell" in desc:
                        sell_usd += val
        except Exception:
            pass

        if pd.isna(cmf_val):
            estado_cmf = "Sin datos"
        elif cmf_val >= 0.05:
            estado_cmf = "🟢 Acumulación"
        elif cmf_val <= -0.05:
            estado_cmf = "🔴 Distribución"
        else:
            estado_cmf = "⚪ Neutral"

        summary.append({
            "Ticker": sym,
            "CMF (20d)": round(cmf_val, 3) if pd.notna(cmf_val) else None,
            "Sesgo CMF": estado_cmf,
            "Insiders Compras ($)": round(buy_usd, 0),
            "Insiders Ventas ($)": round(sell_usd, 0),
            "Insiders Neto ($)": round(buy_usd - sell_usd, 0),
        })

    return pd.DataFrame(summary).sort_values(by="CMF (20d)", ascending=False, na_position="last")


def render_whales_tab() -> None:
    st.subheader("🐋 Flujo Acumulado de Capital (Cripto CVD + Institucional Acciones)")

    # ==================== BLOQUE 1: CRIPTO CVD ====================
    col_d, col_btn = st.columns([2, 1])
    with col_d:
        start_date = st.date_input(
            "Fecha de inicio del acumulado (Cripto CVD)",
            value=date(2026, 12, 12),
            max_value=date.today(),
        )
    with col_btn:
        st.write("")
        st.write("")
        if st.button("🔄 Actualizar datos", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    dfs = {}
    with st.spinner("Descargando flujo histórico (CVD) desde Binance..."):
        for sym in CRYPTO_SYMBOLS:
            try:
                df_sym = fetch_crypto_cvd(sym, start_date)
                if not df_sym.empty:
                    dfs[sym] = df_sym
            except Exception as e:
                st.warning(f"No se pudo cargar {sym}: {e}")

    if dfs:
        # Métricas principales
        m_cols = st.columns(len(dfs))
        for idx, (sym, df_s) in enumerate(dfs.items()):
            tot_cvd = float(df_s["CVD_USD"].iloc[-1])
            cvd_24h = float(df_s["Delta_USD"].tail(24).sum())
            with m_cols[idx]:
                st.metric(
                    label=f"{sym} (Desde {start_date.strftime('%d-%b')})",
                    value=_fmt_usd(tot_cvd),
                    delta=f"{_fmt_usd(cvd_24h)} (24h)",
                )

        # Gráfica comparativa de las 3 monedas
        combined = pd.concat(dfs.values(), ignore_index=True)
        st.markdown("#### 📈 Comparativa de Flujo Neto Acumulado (Millones de USD)")
        base_chart = (
            alt.Chart(combined)
            .mark_line(strokeWidth=2.2)
            .encode(
                x=alt.X("Fecha:T", title="Fecha (UTC)"),
                y=alt.Y("CVD_M:Q", title="CVD Acumulado ($M USD)"),
                color=alt.Color("Activo:N", title="Activo"),
                tooltip=[
                    alt.Tooltip("Fecha:T", format="%Y-%m-%d %H:%M"),
                    "Activo:N",
                    alt.Tooltip("CVD_M:Q", title="CVD ($M)", format="+.2f"),
                    alt.Tooltip("Precio:Q", title="Precio ($)", format=",.2f"),
                ],
            )
            .properties(height=340)
            .interactive()
        )
        zero_line = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q")
        st.altair_chart(base_chart + zero_line, use_container_width=True)

        # Vista detallada: Precio vs CVD para detectar divergencias
        st.markdown("#### 🔍 Detalle Individual: Precio vs. Flujo Neto (CVD)")
        selected_coin = st.selectbox("Selecciona activo para revisar divergencias:", list(dfs.keys()))
        df_sel = dfs[selected_coin]

        c_price = (
            alt.Chart(df_sel)
            .mark_line(color="#4C9AFF", strokeWidth=2)
            .encode(
                x=alt.X("Fecha:T", title=""),
                y=alt.Y("Precio:Q", title="Precio (USD)", scale=alt.Scale(zero=False)),
                tooltip=[
                    alt.Tooltip("Fecha:T", format="%Y-%m-%d %H:%M"),
                    alt.Tooltip("Precio:Q", format=",.2f"),
                ],
            )
            .properties(height=210)
            .interactive()
        )
        c_cvd = (
            alt.Chart(df_sel)
            .mark_area(opacity=0.35, line={"color": "#00C896"}, color="#00C896")
            .encode(
                x=alt.X("Fecha:T", title="Fecha (UTC)"),
                y=alt.Y("CVD_M:Q", title="CVD ($M USD)"),
                tooltip=[
                    alt.Tooltip("Fecha:T", format="%Y-%m-%d %H:%M"),
                    alt.Tooltip("CVD_M:Q", title="CVD ($M)", format="+.2f"),
                ],
            )
            .properties(height=210)
            .interactive()
        )
        st.altair_chart(alt.vconcat(c_price, c_cvd).resolve_scale(x="shared"), use_container_width=True)

    st.divider()

    # ==================== BLOQUE 2: ACCIONES ====================
    st.markdown("### 🏛️ Acciones: Flujo Institucional (CMF 20d) y Balance de Insiders (Form 4)")
    insider_days = st.radio(
        "Ventana acumulada de Insiders (Form 4):",
        options=[30, 60, 90],
        index=0,
        horizontal=True,
    )

    if st.button("🚀 Calcular Flujo de Acciones (16 tickers)"):
        with st.spinner("Consultando CMF (20d) y Form 4 de tus 16 acciones..."):
            df_stocks = fetch_stock_institutional_flow(STOCK_WATCHLIST, insider_days)

        st.dataframe(
            df_stocks,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Insiders Compras ($)": st.column_config.NumberColumn(format="$%d"),
                "Insiders Ventas ($)": st.column_config.NumberColumn(format="$%d"),
                "Insiders Neto ($)": st.column_config.NumberColumn(format="$%d"),
            },
        )

        df_plot = df_stocks.dropna(subset=["CMF (20d)"])
        if not df_plot.empty:
            st.markdown("#### 📊 Chaikin Money Flow (20 días) — Acumulación vs. Distribución")
            cmf_chart = (
                alt.Chart(df_plot)
                .mark_bar()
                .encode(
                    x=alt.X("CMF (20d):Q", title="CMF (Positivo = Acumulación | Negativo = Distribución)"),
                    y=alt.Y("Ticker:N", sort="-x", title=""),
                    color=alt.condition(
                        alt.datum["CMF (20d)"] >= 0,
                        alt.value("#00C896"),
                        alt.value("#FF4B4B"),
                    ),
                    tooltip=["Ticker", "CMF (20d)", "Sesgo CMF"],
                )
                .properties(height=380)
            )
            st.altair_chart(cmf_chart, use_container_width=True)
