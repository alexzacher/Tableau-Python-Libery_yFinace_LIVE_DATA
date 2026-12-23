import math
from pathlib import Path
import time
import numpy as np
import pandas as pd
import yfinance as yf

BENCHMARK = "SPY"

COMPANIES = {
    # América do Norte (base + Alphabet, GM, Netflix, Utilities, Real Estate)
    "AAPL": "Technology",
    "MSFT": "Technology",
    "NVDA": "Technology",
    "GOOGL": "Communication Services",
    "META": "Communication Services",
    "NFLX": "Communication Services",
    "AMZN": "Consumer Discretionary",
    "GM": "Consumer Discretionary",
    "JPM": "Financials",
    "V": "Financials",
    "JNJ": "Health Care",
    "XOM": "Energy",
    "PG": "Consumer Staples",
    "COST": "Consumer Staples",
    "NEE": "Utilities",
    "PLD": "Real Estate",
    # América do Norte — Mineração & Defesa
    "NEM": "Basic Materials",
    "FCX": "Basic Materials",
    "RTX": "Industrials",
    "LMT": "Industrials",
    "GD": "Industrials",
    "NOC": "Industrials",
    # Europa — Irlanda, Reino Unido e Continente
    "RYAAY": "Industrials",
    "CRH": "Basic Materials",
    "ACN": "Technology",
    "SHEL": "Energy",
    "AZN": "Health Care",
    "BA.L": "Industrials",
    "RIO": "Basic Materials",
    "GLEN.L": "Basic Materials",
    "ASML": "Technology",
    "SAP": "Technology",
    "RHM.DE": "Industrials",
    "NESN.SW": "Consumer Staples",
    "MC.PA": "Consumer Discretionary",
    # Ásia
    "TSM": "Technology",
    "TM": "Consumer Discretionary",
    "005930.KS": "Technology",
    "0700.HK": "Communication Services",
    # Oceania
    "BHP": "Basic Materials",
    "CBA.AX": "Financials",
    "CSL.AX": "Health Care",
    # América do Sul
    "VALE": "Basic Materials",
    "PBR": "Energy",
    "ITUB": "Financials",
    "NU": "Financials",
}

INDEX_MEMBERSHIP = {
    "SPY": "S&P 500 ETF",
    "AAPL": "S&P 500; Nasdaq 100",
    "MSFT": "S&P 500; Nasdaq 100",
    "NVDA": "S&P 500; Nasdaq 100",
    "GOOGL": "S&P 500; Nasdaq 100",
    "AMZN": "S&P 500; Nasdaq 100",
    "META": "S&P 500; Nasdaq 100",
    "NFLX": "S&P 500; Nasdaq 100",
    "GM": "S&P 500",
    "JPM": "S&P 500",
    "V": "S&P 500",
    "JNJ": "S&P 500",
    "XOM": "S&P 500",
    "PG": "S&P 500",
    "COST": "S&P 500; Nasdaq 100",
    "NEE": "S&P 500",
    "PLD": "S&P 500",
    "NEM": "S&P 500",
    "FCX": "S&P 500",
    "RTX": "S&P 500",
    "LMT": "S&P 500",
    "GD": "S&P 500",
    "NOC": "S&P 500",
    "RYAAY": "ADR / Stoxx Europe",
    "CRH": "S&P 500; FTSE Global",
    "ACN": "S&P 500",
    "SHEL": "FTSE 100; ADR",
    "AZN": "FTSE 100; Nasdaq ADR",
    "BA.L": "FTSE 100",
    "RIO": "FTSE 100; ADR",
    "GLEN.L": "FTSE 100",
    "ASML": "AEX; Nasdaq 100 ADR",
    "SAP": "DAX; ADR",
    "RHM.DE": "DAX; Stoxx Europe",
    "NESN.SW": "SMI",
    "MC.PA": "CAC 40",
    "TSM": "TWSE; ADR",
    "TM": "TOPIX; ADR",
    "005930.KS": "KOSPI",
    "0700.HK": "Hang Seng",
    "BHP": "ASX 200; ADR",
    "CBA.AX": "ASX 200",
    "CSL.AX": "ASX 200",
    "VALE": "ADR / Global Mining",
    "PBR": "ADR / Global Energy",
    "ITUB": "ADR / LatAm Financials",
    "NU": "NYSE / Global Financials",
}

COUNTRY_TO_REGION = {
    "United States": "North America",
    "Canada": "North America",
    "Mexico": "North America",
    "United Kingdom": "Europe",
    "Ireland": "Europe",
    "France": "Europe",
    "Germany": "Europe",
    "Switzerland": "Europe",
    "Netherlands": "Europe",
    "Brazil": "South America",
    "Cayman Islands": "South America",
    "Japan": "Asia-Pacific",
    "China": "Asia-Pacific",
    "Hong Kong": "Asia-Pacific",
    "Taiwan": "Asia-Pacific",
    "South Korea": "Asia-Pacific",
    "India": "Asia-Pacific",
    "Australia": "Oceania",
    "New Zealand": "Oceania",
}

ALL_TICKERS = [BENCHMARK, *COMPANIES.keys()]
OUT_DIR = Path(__file__).resolve().parent / "data" / "processed"

PRICE_2DEC_COLS = [
    "close",
    "high",
    "low",
    "open",
    "daily_return",
    "intraday_range_pct",
    "volume_ratio_20d",
    "rolling_vol_20d_pct",
    "bench_close",
    "bench_return",
    "indexed_100",
    "relative_strength_100",
]

SNAPSHOT_2DEC_COLS = [
    "current_price",
    "pe_trailing",
    "pe_forward",
    "dividend_yield_pct",
    "market_cap_b",
    "week_52_high",
    "week_52_low",
]


def _safe_float(value: object) -> float:
    """Converte valor para float finito ou retorna NaN."""
    if value is None or pd.isna(value):
        return np.nan
    try:
        num = float(value)
    except (TypeError, ValueError):
        return np.nan
    return num if math.isfinite(num) else np.nan


def _safe_round(value: object, decimals: int = 2) -> float:
    """Arredonda float finito com segurança; retorna NaN para inválidos/Inf."""
    num = _safe_float(value)
    return np.nan if np.isnan(num) else round(num, decimals)


def _infer_region(country: str, is_benchmark: bool) -> str:
    """Mapeia país para região macro para filtros e mapas no Tableau."""
    if is_benchmark:
        return "Benchmark"
    if country in COUNTRY_TO_REGION:
        return COUNTRY_TO_REGION[country]
    return "Other" if country else "Unknown"


def _normalize_dividend_yield_pct(
    raw_yield: object,
    dividend_rate: object = None,
    current_price: object = None,
    trailing_yield: object = None,
) -> float:
    """Normaliza dividendYield do yfinance para percentual (ex.: 0.33 = 0,33%)."""
    val = _safe_float(raw_yield)
    if np.isnan(val):
        return np.nan
    if val == 0.0:
        return 0.0

    # Valida escala usando dividendRate / current_price quando disponível
    rate = _safe_float(dividend_rate)
    price = _safe_float(current_price)
    ref_pct = (
        (rate / price) * 100.0
        if (not np.isnan(rate) and not np.isnan(price) and rate > 0 and price > 0)
        else np.nan
    )

    if np.isnan(ref_pct):
        tr = _safe_float(trailing_yield)
        if not np.isnan(tr) and tr > 0:
            ref_pct = tr * 100.0 if tr < 0.25 else tr

    if not np.isnan(ref_pct) and ref_pct > 0:
        candidates = (val, val * 100.0, val / 100.0)
        best = min(
            candidates,
            key=lambda c: abs(math.log10(c / ref_pct)) if c > 0 else float("inf"),
        )
        return round(best, 2)

    # Sem referência externa: yfinance moderno já retorna dividendYield em percentual
    if val > 25.0:
        val = val / 100.0
    return round(val, 2)


def fetch_prices_5y(tickers: list[str]) -> pd.DataFrame:
    raw = yf.download(
        tickers=tickers,
        period="5y",
        interval="1d",
        auto_adjust=True,
        multi_level_index=True,
        threads=True,
        progress=False,
    )
    if raw.empty:
        raise RuntimeError("Nenhum dado histórico retornado pelo yfinance.")

    stacked = raw.stack(level=-1, future_stack=True).reset_index()
    stacked.columns = [str(c).lower().replace(" ", "_") for c in stacked.columns]

    date_col = "date" if "date" in stacked.columns else stacked.columns[0]
    ticker_col = "ticker" if "ticker" in stacked.columns else stacked.columns[1]

    df = stacked.rename(columns={date_col: "date", ticker_col: "ticker"})
    dates = pd.to_datetime(df["date"])
    if dates.dt.tz is not None:
        dates = dates.dt.tz_convert(None)
    df["date"] = dates
    df = df.dropna(subset=["close"]).sort_values(["ticker", "date"]).reset_index(drop=True)
    return df[df["ticker"].isin(ALL_TICKERS)].copy()


def enrich_prices(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["sector"] = df["ticker"].map(
        lambda t: "Benchmark" if t == BENCHMARK else COMPANIES.get(t, "Other")
    )
    df["asset_type"] = np.where(df["ticker"] == BENCHMARK, "benchmark", "equity")

    daily_ret_decimal = df.groupby("ticker")["close"].pct_change()
    df["daily_return"] = daily_ret_decimal * 100.0
    df["intraday_range_pct"] = ((df["high"] - df["low"]) / df["open"].replace(0, np.nan)) * 100.0

    vol_ma20 = df.groupby("ticker")["volume"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    df["volume_ratio_20d"] = df["volume"] / vol_ma20.replace(0, np.nan)

    rolling_vol = daily_ret_decimal.groupby(df["ticker"]).transform(
        lambda s: s.rolling(20, min_periods=5).std() * math.sqrt(252.0) * 100.0
    )
    df["rolling_vol_20d_pct"] = rolling_vol

    bench_ret = (
        df.loc[df["ticker"] == BENCHMARK, ["date", "close", "daily_return"]]
        .drop_duplicates(subset=["date"])
        .rename(columns={"close": "bench_close", "daily_return": "bench_return"})
    )
    df = df.merge(bench_ret, on="date", how="left")

    first_close = df.groupby("ticker")["close"].transform("first").replace(0, np.nan)
    df["indexed_100"] = (df["close"] / first_close) * 100.0

    rel_ratio = df["close"] / df["bench_close"].replace(0, np.nan)
    rel_base = rel_ratio.groupby(df["ticker"]).transform("first").replace(0, np.nan)
    df["relative_strength_100"] = (rel_ratio / rel_base) * 100.0

    for col in PRICE_2DEC_COLS:
        if col in df.columns:
            df[col] = (
                pd.to_numeric(df[col], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .round(2)
            )

    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0).astype("int64")
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df


def fetch_fundamentals_snapshot(tickers: list[str]) -> pd.DataFrame:
    rows = []
    for ticker in tickers:
        info = {}
        try:
            info = yf.Ticker(ticker).info or {}
        except Exception:
            info = {}

        is_benchmark = ticker == BENCHMARK
        sector = "Benchmark" if is_benchmark else COMPANIES.get(ticker, "Other")
        country = "United States" if is_benchmark else (info.get("country") or "United States")
        region = _infer_region(country, is_benchmark)
        sub_sector = "ETF Benchmark" if is_benchmark else (info.get("sectorDisp") or sector)
        industry = "Index Fund" if is_benchmark else (info.get("industry") or "Unknown")

        market_cap = _safe_float(info.get("marketCap"))
        market_cap_b = round(market_cap / 1e9, 2) if not np.isnan(market_cap) else np.nan

        current_price = info.get("currentPrice")
        if current_price is None:
            current_price = info.get("regularMarketPrice")

        rows.append(
            {
                "ticker": ticker,
                "company_name": info.get("shortName") or info.get("longName") or ticker,
                "sector": sector,
                "country": country,
                "region": region,
                "sub_sector": sub_sector,
                "industry": industry,
                "index_membership": INDEX_MEMBERSHIP.get(ticker, "Other"),
                "currency": info.get("currency") or "USD",
                "exchange": info.get("exchange") or "",
                "current_price": _safe_round(current_price, 2),
                "pe_trailing": _safe_round(info.get("trailingPE"), 2),
                "pe_forward": _safe_round(info.get("forwardPE"), 2),
                "dividend_yield_pct": _normalize_dividend_yield_pct(
                    info.get("dividendYield"),
                    dividend_rate=info.get("dividendRate"),
                    current_price=current_price,
                    trailing_yield=info.get("trailingAnnualDividendYield"),
                ),
                "market_cap_b": market_cap_b,
                "week_52_high": _safe_round(info.get("fiftyTwoWeekHigh"), 2),
                "week_52_low": _safe_round(info.get("fiftyTwoWeekLow"), 2),
                "updated_at_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        time.sleep(0.2)

    df = pd.DataFrame(rows)
    for col in SNAPSHOT_2DEC_COLS:
        if col in df.columns:
            df[col] = (
                pd.to_numeric(df[col], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .round(2)
            )
    return df


def _sanitize_text_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Remove tabs e quebras de linha de colunas de texto para manter TSV íntegro."""
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = (
            out[col]
            .astype("string")
            .str.replace(r"[\t\r\n]+", " ", regex=True)
            .str.strip()
        )
    return out


def export_tableau_tsv(df: pd.DataFrame, path: Path) -> None:
    """Exporta DataFrame em TSV UTF-8 estável para Tableau Desktop (.hyper manual)."""
    clean = _sanitize_text_cols(df)
    clean.to_csv(
        path,
        sep="\t",
        index=False,
        encoding="utf-8",
        float_format="%.2f",
        decimal=",",
        na_rep="",
        lineterminator="\n",
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    prices = enrich_prices(fetch_prices_5y(ALL_TICKERS))
    snapshot = fetch_fundamentals_snapshot(ALL_TICKERS)

    assert not prices.duplicated(subset=["date", "ticker"]).any(), "Duplicata em fact_prices_daily"
    assert (prices["close"] > 0).all(), "Preço <= 0 encontrado"

    prices_path = OUT_DIR / "fact_prices_daily.csv"
    snapshot_path = OUT_DIR / "dim_stocks_snapshot.csv"
    export_tableau_tsv(prices, prices_path)
    export_tableau_tsv(snapshot, snapshot_path)

    print("Arquivos CSV atualizados para Tableau Desktop:")
    print(f" - {prices_path.name}: {len(prices)} linhas | max_date={prices['date'].max()}")
    print(f" - {snapshot_path.name}: {len(snapshot)} empresas")


if __name__ == "__main__":
    main()