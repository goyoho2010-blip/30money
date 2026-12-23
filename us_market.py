"""미국 주식 무료 수집·지표 모듈 (Yahoo Finance / yfinance, API 키 불필요).

- 기본 유니버스 59종목(대표 미국 주식 52 + 주요 ETF 7)을 내장하고, 사용자가 추가 티커를 넣을 수 있다.
- yfinance 일봉(최근 약 90일 ≈ 60거래일)을 배치로 받아 수급 지표·점수를 계산한다.
- Streamlit에 의존하지 않는다. 수집·정규화·지표·점수·링크를 pytest로 검증한다.
- 실패한 티커는 meta['failures']에 남겨 화면에서 '불완전'으로 표시한다(조용히 삼키지 않음).
- 미국 정규장이 아직 진행 중이면 마감되지 않은 당일 봉을 잘라 직전 마감일까지만 사용한다.

자료 출처: Yahoo Finance 무료 공개 일봉(yfinance). 공식 거래소 데이터가 아니며 지연·오류가 있을 수 있다.
"""

from __future__ import annotations

import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeoutError
from datetime import date, datetime, timedelta
from typing import Callable, Sequence
from urllib.parse import quote
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import recommend

SEOUL = ZoneInfo("Asia/Seoul")
NEW_YORK = ZoneInfo("America/New_York")
US_CLOSE_HOUR = 16
US_CLOSE_MINUTE = 5  # ET 16:00 마감 + 데이터 반영 여유 5분

WEEKDAYS_KO = "월화수목금토일"
US_TICKER_PATTERN = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")

NEAR_HIGH20_PCT = -3.0   # 20일 신고가 대비 -3% 이내면 '신고가 근접' 1점
CLOSE_FIRM_POSITION = 0.7  # 당일 고가-저가 범위 상단 30% 안에서 마감하면 '종가 강세' 1점

# 기본 유니버스: (티커, 종목명, 섹터, ETF 여부) — 유동성 높은 대표 미국 주식 52 + 주요 ETF 7 = 59개
UNIVERSE: list[tuple[str, str, str, bool]] = [
    # 빅테크·플랫폼 (8)
    ("AAPL", "Apple", "빅테크", False),
    ("MSFT", "Microsoft", "빅테크", False),
    ("GOOGL", "Alphabet", "빅테크", False),
    ("AMZN", "Amazon", "빅테크", False),
    ("META", "Meta Platforms", "빅테크", False),
    ("NFLX", "Netflix", "빅테크", False),
    ("ORCL", "Oracle", "빅테크", False),
    ("CRM", "Salesforce", "빅테크", False),
    # 반도체·장비 (10)
    ("NVDA", "NVIDIA", "반도체", False),
    ("AVGO", "Broadcom", "반도체", False),
    ("AMD", "Advanced Micro Devices", "반도체", False),
    ("MU", "Micron Technology", "반도체", False),
    ("TSM", "TSMC", "반도체", False),
    ("ASML", "ASML Holding", "반도체", False),
    ("QCOM", "Qualcomm", "반도체", False),
    ("ARM", "Arm Holdings", "반도체", False),
    ("INTC", "Intel", "반도체", False),
    ("AMAT", "Applied Materials", "반도체", False),
    # AI·소프트웨어 (4)
    ("PLTR", "Palantir Technologies", "AI·소프트웨어", False),
    ("NOW", "ServiceNow", "AI·소프트웨어", False),
    ("CRWD", "CrowdStrike", "AI·소프트웨어", False),
    ("PANW", "Palo Alto Networks", "AI·소프트웨어", False),
    # 전기차·성장 (1)
    ("TSLA", "Tesla", "전기차", False),
    # 헬스케어·바이오 (7)
    ("LLY", "Eli Lilly", "헬스케어", False),
    ("UNH", "UnitedHealth Group", "헬스케어", False),
    ("JNJ", "Johnson & Johnson", "헬스케어", False),
    ("ABBV", "AbbVie", "헬스케어", False),
    ("MRK", "Merck", "헬스케어", False),
    ("ISRG", "Intuitive Surgical", "헬스케어", False),
    ("NVO", "Novo Nordisk", "헬스케어", False),
    # 금융 (6)
    ("JPM", "JPMorgan Chase", "금융", False),
    ("GS", "Goldman Sachs", "금융", False),
    ("BRK-B", "Berkshire Hathaway", "금융", False),
    ("V", "Visa", "금융", False),
    ("MA", "Mastercard", "금융", False),
    ("BAC", "Bank of America", "금융", False),
    # 에너지 (4)
    ("XOM", "Exxon Mobil", "에너지", False),
    ("CVX", "Chevron", "에너지", False),
    ("COP", "ConocoPhillips", "에너지", False),
    ("SLB", "SLB", "에너지", False),
    # 소비재·유통 (7)
    ("WMT", "Walmart", "소비재", False),
    ("COST", "Costco Wholesale", "소비재", False),
    ("HD", "Home Depot", "소비재", False),
    ("KO", "Coca-Cola", "소비재", False),
    ("PEP", "PepsiCo", "소비재", False),
    ("MCD", "McDonald's", "소비재", False),
    ("NKE", "Nike", "소비재", False),
    # 산업·방산 (5)
    ("CAT", "Caterpillar", "산업·방산", False),
    ("GE", "GE Aerospace", "산업·방산", False),
    ("LMT", "Lockheed Martin", "산업·방산", False),
    ("RTX", "RTX", "산업·방산", False),
    ("BA", "Boeing", "산업·방산", False),
    # ETF·지수 (7)
    ("SPY", "SPDR S&P 500 ETF", "ETF", True),
    ("QQQ", "Invesco QQQ Trust", "ETF", True),
    ("SOXX", "iShares Semiconductor ETF", "ETF", True),
    ("XLK", "Technology Select Sector SPDR", "ETF", True),
    ("XLF", "Financial Select Sector SPDR", "ETF", True),
    ("XLE", "Energy Select Sector SPDR", "ETF", True),
    ("IWM", "iShares Russell 2000 ETF", "ETF", True),
]

UNIVERSE_COLUMNS = ["ticker", "name", "sector", "is_etf"]
US_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]

PRICE_RENAME = {
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "adj close": "adj_close",
    "adj_close": "adj_close",
    "adjclose": "adj_close",
    "volume": "volume",
}


# ---------------------------------------------------------------------------
# 티커·유니버스
# ---------------------------------------------------------------------------
def normalize_us_ticker(value) -> str:
    """미국 티커 정규화(대문자·공백 제거). 형식이 아니면 빈 문자열."""
    if value is None:
        return ""
    text = str(value).strip().upper().replace(" ", "")
    if not text or text in {"NAN", "NONE", "NULL", "-", "."}:
        return ""
    return text if US_TICKER_PATTERN.match(text) else ""


def parse_custom_tickers(text: str | None) -> list[str]:
    """쉼표·세미콜론·공백으로 구분된 추가 티커 입력을 정규화된 목록으로."""
    if not text:
        return []
    tokens = re.split(r"[\s,;]+", str(text).strip())
    out: list[str] = []
    for token in tokens:
        code = normalize_us_ticker(token)
        if code and code not in out:
            out.append(code)
    return out


def build_universe(custom: Sequence[str] | None = None) -> pd.DataFrame:
    """기본 유니버스 + 사용자 추가 티커 표(ticker, name, sector, is_etf)."""
    base = pd.DataFrame(UNIVERSE, columns=UNIVERSE_COLUMNS)
    if not custom:
        return base.reset_index(drop=True)
    known = set(base["ticker"])
    extras: list[dict] = []
    for raw in custom:
        code = normalize_us_ticker(raw)
        if code and code not in known and all(e["ticker"] != code for e in extras):
            extras.append({"ticker": code, "name": code, "sector": "사용자 추가", "is_etf": False})
    if extras:
        base = pd.concat([base, pd.DataFrame(extras, columns=UNIVERSE_COLUMNS)], ignore_index=True)
    return base.reset_index(drop=True)


def yahoo_finance_url(ticker: str) -> str:
    return f"https://finance.yahoo.com/quote/{normalize_us_ticker(ticker) or str(ticker).upper()}"


def tradingview_url(ticker: str) -> str:
    return f"https://www.tradingview.com/chart/?symbol={quote(str(ticker).upper())}"


# ---------------------------------------------------------------------------
# 기준일(미국 정규장 종가)
# ---------------------------------------------------------------------------
def _to_zone(now: datetime | None, zone) -> datetime:
    current = now or datetime.now(SEOUL)
    if current.tzinfo is None:
        current = current.replace(tzinfo=SEOUL)
    return current.astimezone(zone)


def us_latest_completed_session(now: datetime | None = None) -> date:
    """지금 시점에 '정규장 종가'가 확정된 가장 최근 미국 거래일(주말만 보정).

    미국 정규장 마감은 16:00 ET. 16:05 ET 이전이면 당일 봉은 아직 진행 중(또는 미개장)이므로
    직전 평일을 쓴다. 미국 공휴일은 고려하지 않지만, 그 날 데이터가 없으면 실제 마지막 봉이
    자연스럽게 기준일이 되므로 문제없다.
    """
    now_ny = _to_zone(now, NEW_YORK)
    day = now_ny.date()
    minutes = now_ny.hour * 60 + now_ny.minute
    if minutes < US_CLOSE_HOUR * 60 + US_CLOSE_MINUTE:
        day -= timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def us_basis_badge(session_date) -> str:
    """'기준일 2026-12-22(화) 미국 정규장 종가 · Yahoo Finance 무료 공개 데이터' 문구."""
    day = pd.Timestamp(session_date).date()
    return (
        f"기준일 {day:%Y-%m-%d}({WEEKDAYS_KO[day.weekday()]}) 미국 정규장 종가 · "
        "Yahoo Finance 무료 공개 데이터"
    )


# ---------------------------------------------------------------------------
# yfinance 응답 정규화
# ---------------------------------------------------------------------------
def _melt_sub(sub: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """티커 하나의 yfinance 일봉 표(Open/High/... 열)를 긴 형식으로 바꾼다."""
    frame = sub.copy()
    frame.columns = [
        PRICE_RENAME.get(str(col).strip().lower(), str(col).strip().lower())
        for col in frame.columns
    ]
    frame = frame.loc[:, ~frame.columns.duplicated()]
    for col in ("open", "high", "low", "close", "adj_close", "volume"):
        if col not in frame.columns:
            frame[col] = np.nan
    frame = frame[["open", "high", "low", "close", "adj_close", "volume"]].apply(
        pd.to_numeric, errors="coerce"
    )

    index = pd.to_datetime(frame.index, errors="coerce")
    if isinstance(index, pd.DatetimeIndex) and index.tz is not None:
        index = index.tz_localize(None)
    valid = ~pd.isna(index)
    frame = frame.loc[valid].copy()
    dates = pd.DatetimeIndex(index[valid]).normalize()

    frame["date"] = dates.values
    frame["ticker"] = ticker
    frame = frame.dropna(subset=["close", "volume"])
    frame = frame[frame["volume"] > 0]
    frame = frame.drop_duplicates("date", keep="last").sort_values("date")
    return frame[US_COLUMNS].reset_index(drop=True)


def extract_us_history(
    raw: pd.DataFrame | None,
    tickers: Sequence[str],
) -> tuple[pd.DataFrame, list[str]]:
    """yfinance `yf.download(..., group_by='ticker')` 결과를 긴 형식으로 바꾼다.

    반환: (긴 형식 DataFrame, 데이터를 얻지 못한 티커 목록)
    - 다중 티커 응답은 열이 MultiIndex(티커, 항목)다.
    - 단일 티커 응답이 평평한 열(Open/High/...)로 오는 버전도 함께 지원한다.
    """
    wanted = [normalize_us_ticker(t) for t in tickers]
    wanted = [t for t in dict.fromkeys(wanted) if t]
    columns = US_COLUMNS
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=columns), list(wanted)

    frames: list[pd.DataFrame] = []
    failed: list[str] = []

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = [str(x).upper() for x in raw.columns.get_level_values(0)]
        level1 = [str(x).upper() for x in raw.columns.get_level_values(1)]
        field_names = {"OPEN", "HIGH", "LOW", "CLOSE", "ADJ CLOSE", "ADJ_CLOSE", "VOLUME"}
        ticker_level = 0 if (set(level0) - field_names) else 1
        lookup = {
            str(code).upper(): code
            for code in (raw.columns.get_level_values(ticker_level).unique())
        }
        for ticker in wanted:
            original = lookup.get(ticker)
            if original is None:
                failed.append(ticker)
                continue
            try:
                sub = raw.xs(original, axis=1, level=ticker_level)
            except (KeyError, ValueError):
                failed.append(ticker)
                continue
            if isinstance(sub, pd.Series):
                sub = sub.to_frame().T
            melted = _melt_sub(sub, ticker)
            if melted.empty:
                failed.append(ticker)
            else:
                frames.append(melted)
    else:
        # 평평한 열 = 단일 티커 응답
        if len(wanted) == 1:
            melted = _melt_sub(raw, wanted[0])
            if melted.empty:
                failed.append(wanted[0])
            else:
                frames.append(melted)
        else:
            failed = list(wanted)

    if not frames:
        return pd.DataFrame(columns=columns), failed
    long = pd.concat(frames, ignore_index=True)
    long = long[columns].reset_index(drop=True)
    return long, failed


# ---------------------------------------------------------------------------
# 수집 (yfinance)
# ---------------------------------------------------------------------------
def _default_downloader(tickers: Sequence[str], start: str, end: str) -> pd.DataFrame:
    """yfinance 배치 일봉 다운로드(auto_adjust=False, threads=True)."""
    import yfinance as yf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return yf.download(
            list(tickers),
            start=start,
            end=end,
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            threads=True,
            progress=False,
        )


def fetch_us_history(
    tickers: Sequence[str] | None = None,
    calendar_days: int = 95,
    now: datetime | None = None,
    downloader: Callable[[Sequence[str], str, str], pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """미국 종목 일봉을 yfinance로 무료 수집한다(API 키 불필요).

    - 기본 유니버스(59개) 또는 지정한 티커 목록을 한 번에 배치 조회하고,
      빠지거나 비어 있는 티커는 단건으로 한 번 더 시도한다.
    - 끝내 실패한 티커는 meta['failures']에 남긴다(화면에서 '불완전' 경고).
    - 미국 정규장이 진행 중이면 아직 마감되지 않은 당일 봉을 잘라낸다(meta['trimmed_intraday']).
    - 하나도 얻지 못하면 RuntimeError(실패 사유 포함).
    """
    if tickers is None:
        tickers = [row[0] for row in UNIVERSE]
    wanted = [normalize_us_ticker(t) for t in tickers]
    wanted = [t for t in dict.fromkeys(wanted) if t]
    if not wanted:
        raise RuntimeError("조회할 미국 티커가 없습니다.")

    now_ny = _to_zone(now, NEW_YORK)
    today_ny = now_ny.date()
    start = (today_ny - timedelta(days=calendar_days)).isoformat()
    end = (today_ny + timedelta(days=1)).isoformat()
    download = downloader or _default_downloader

    frames: list[pd.DataFrame] = []
    failures: list[str] = []
    batch_error: str | None = None

    batch_raw = None
    try:
        batch_raw = download(wanted, start, end)
    except Exception as exc:  # 배치 실패 → 티커별 단건 재조회로 넘어간다
        batch_error = f"배치 조회 실패({type(exc).__name__}: {exc})"

    retry: list[str] = list(wanted)
    if batch_raw is not None and len(batch_raw) > 0:
        long, missing = extract_us_history(batch_raw, wanted)
        if not long.empty:
            frames.append(long)
        retry = missing

    for ticker in retry:
        try:
            single = download([ticker], start, end)
        except Exception as exc:
            failures.append(f"{ticker}: 단건 재조회 실패({type(exc).__name__})")
            continue
        if single is None or len(single) == 0:
            failures.append(f"{ticker}: 데이터 없음(티커 확인 필요)")
            continue
        one_long, _ = extract_us_history(single, [ticker])
        if one_long.empty:
            failures.append(f"{ticker}: 데이터 없음(티커 확인 필요)")
        else:
            frames.append(one_long)

    if not frames:
        if failures:
            detail = failures[-3:]
        elif batch_error:
            detail = [batch_error]
        else:
            detail = ["응답이 비어 있습니다."]
        raise RuntimeError(
            "미국 종목 데이터를 가져오지 못했습니다. 네트워크나 Yahoo Finance 응답 상태를 확인해 주세요. "
            f"(실패 사유: {' / '.join(detail)})"
        )

    data = pd.concat(frames, ignore_index=True)
    data = data.drop_duplicates(["date", "ticker"], keep="last")
    data = data.sort_values(["ticker", "date"]).reset_index(drop=True)

    cutoff = us_latest_completed_session(now_ny)
    before_rows = len(data)
    data = data[data["date"].dt.date <= cutoff].reset_index(drop=True)
    trimmed = len(data) < before_rows
    if data.empty:
        raise RuntimeError(
            f"기준일({cutoff:%Y-%m-%d}) 이전의 미국 일봉이 없습니다. "
            f"(실패 사유: {' / '.join(failures[-3:]) if failures else '응답이 비어 있습니다.'})"
        )

    latest_day = data["date"].max().date()
    ok_tickers = set(data["ticker"].unique())

    meta = {
        "latest_day": latest_day.isoformat(),
        "latest_day_badge": us_basis_badge(latest_day),
        "sessions": int(data["date"].nunique()),
        "tickers_requested": len(wanted),
        "tickers_ok": int(len(ok_tickers)),
        "failures": failures,
        "partial": bool(failures),
        "trimmed_intraday": bool(trimmed),
        "requested_at": _to_zone(now, SEOUL).strftime("%Y-%m-%d %H:%M"),
        "source": "Yahoo Finance (yfinance)",
        "calendar_days": int(calendar_days),
    }
    return data, meta


# ---------------------------------------------------------------------------
# 시가총액·종목명 (best-effort)
# ---------------------------------------------------------------------------
def _default_profile_fetcher(ticker: str) -> dict:
    import yfinance as yf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        info = yf.Ticker(ticker).info
    return info if isinstance(info, dict) else {}


def fetch_us_profiles(
    tickers: Sequence[str],
    fetcher: Callable[[str], dict] | None = None,
    max_workers: int = 6,
    max_seconds: float = 8.0,
) -> dict[str, dict]:
    """시가총액·종목명을 best-effort로 모은다. 실패한 티커는 None으로 두고 전체 스캔을 막지 않는다.

    반환: {ticker: {'market_cap': float|None, 'name': str}}
    """
    wanted = [normalize_us_ticker(t) for t in tickers]
    wanted = [t for t in dict.fromkeys(wanted) if t]
    profiles: dict[str, dict] = {}
    if not wanted:
        return profiles
    getter = fetcher or _default_profile_fetcher

    pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)))
    try:
        futures = {pool.submit(getter, ticker): ticker for ticker in wanted}
        deadline = time.monotonic() + max(0.1, float(max_seconds))
        for future in as_completed(futures, timeout=max(0.1, deadline - time.monotonic())):
            ticker = futures[future]
            try:
                info = future.result() or {}
            except Exception:
                info = {}
            if not isinstance(info, dict):
                info = {}
            cap = info.get("marketCap")
            try:
                cap_value = float(cap) if cap is not None and not pd.isna(cap) else None
            except (TypeError, ValueError):
                cap_value = None
            name = info.get("longName") or info.get("shortName") or ""
            profiles[ticker] = {"market_cap": cap_value, "name": str(name).strip()}
    except FuturesTimeoutError:
        # 제한 시간 안에 끝난 것까지만 사용한다(전체 스캔은 계속)
        pass
    except Exception:
        pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    for ticker in wanted:
        profiles.setdefault(ticker, {"market_cap": None, "name": ""})
    return profiles


# ---------------------------------------------------------------------------
# 지표·점수
# ---------------------------------------------------------------------------
def add_us_signals(
    df: pd.DataFrame,
    volume_multiple: float = 2.0,
    min_dollar_volume: float = 50_000_000.0,
) -> pd.DataFrame:
    """미국 일봉에 수급 지표·0~5점 수급 점수·자동 추천 순위 점수를 붙인다.

    수급 점수(0~5) — 한국 v2와 같은 투명 기준
      1) 거래량 급증: 당일 거래량 ≥ 직전 20거래일 평균 × volume_multiple → 2점
      2) 거래대금 기준: 당일 거래대금(종가×거래량) ≥ min_dollar_volume → 1점
      3) 20일 신고가 근접/추세: 종가 ≥ 직전 20거래일 최고가 × (1 - 3%) → 1점
      4) 종가 강세: (종가-저가)/(고가-저가) ≥ 0.7 (당일 범위 상단 30% 안 마감) → 1점
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=US_COLUMNS + ["value"])
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["ticker", "date", "close", "volume"])
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)
    out["value"] = out["close"] * out["volume"]  # 거래대금($) ≈ 종가 × 거래량

    grouped = out.groupby("ticker", sort=False)
    out["avg_volume_20"] = grouped["volume"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).mean()
    )
    out["volume_ratio"] = out["volume"] / out["avg_volume_20"].replace(0, np.nan)
    out["avg_value_20"] = grouped["value"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).mean()
    )
    out["value_ratio_20"] = out["value"] / out["avg_value_20"].replace(0, np.nan)

    out["change_pct"] = grouped["close"].pct_change() * 100
    out["ret_5d"] = grouped["close"].pct_change(5) * 100
    out["ret_20d"] = grouped["close"].pct_change(20) * 100
    out["ma_5"] = grouped["close"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    out["ma_20"] = grouped["close"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    out["high_20"] = grouped["high"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).max())
    out["position_vs_high20"] = (out["close"] / out["high_20"].replace(0, np.nan) - 1) * 100
    out["close_position"] = (out["close"] - out["low"]) / (out["high"] - out["low"]).replace(0, np.nan)

    direction = grouped["close"].diff().fillna(0).apply(np.sign)
    out["obv"] = (direction * out["volume"]).groupby(out["ticker"]).cumsum()
    out["obv_change_5"] = grouped["obv"].diff(5)

    out["vol_signal"] = out["volume_ratio"] >= volume_multiple
    out["value_signal"] = out["value"] >= min_dollar_volume
    out["near_high20"] = out["position_vs_high20"] >= NEAR_HIGH20_PCT
    out["close_firm"] = (out["close_position"] >= CLOSE_FIRM_POSITION) | (
        out["close_position"].isna() & (out["close"] >= out["open"])
    )

    out["score_volume"] = np.where(out["vol_signal"].fillna(False), 2, 0)
    out["score_value"] = np.where(out["value_signal"].fillna(False), 1, 0)
    out["score_trend"] = np.where(out["near_high20"].fillna(False), 1, 0)
    out["score_close"] = np.where(out["close_firm"].fillna(False), 1, 0)
    out["score"] = (
        out["score_volume"] + out["score_value"] + out["score_trend"] + out["score_close"]
    )
    out["signal"] = out["vol_signal"].fillna(False) & out["value_signal"].fillna(False)

    out = recommend.attach_recommend_fields(out)
    return out


def fmt_usd_compact(value) -> str:
    return recommend.usd_compact(value)
