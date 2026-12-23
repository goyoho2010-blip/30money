"""미국 주식 수집·지표 테스트: 티커·유니버스·yfinance 정규화·기준일·실패 처리·점수."""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import recommend
import us_market

SEOUL = ZoneInfo("Asia/Seoul")
NY = ZoneInfo("America/New_York")


def price_frame(dates, base: float = 100.0, base_vol: float = 1_000_000, last_mult: float = 1.0) -> pd.DataFrame:
    """yfinance 일봉처럼 Open/High/Low/Close/Adj Close/Volume 열을 가진 프레임."""
    rows = []
    for i, day in enumerate(dates):
        close = base * (1 + i * 0.002)
        volume = base_vol * (last_mult if i == len(dates) - 1 else 1.0)
        rows.append(
            {
                "Open": close * 0.995,
                "High": close * 1.004,
                "Low": close * 0.99,
                "Close": close,
                "Adj Close": close * 0.99,
                "Volume": volume,
            }
        )
    return pd.DataFrame(rows, index=pd.DatetimeIndex(dates, name="Date"))


def raw_yf(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """{ticker: 프레임} → yfinance(group_by='ticker') MultiIndex 프레임."""
    return pd.concat(frames, axis=1)


def test_normalize_us_ticker_and_custom_parse():
    assert us_market.normalize_us_ticker(" nvda ") == "NVDA"
    assert us_market.normalize_us_ticker("brk-b") == "BRK-B"
    assert us_market.normalize_us_ticker("BRK.B") == "BRK.B"
    assert us_market.normalize_us_ticker("bad ticker!!") == ""
    assert us_market.normalize_us_ticker(None) == ""
    assert us_market.normalize_us_ticker("NAN") == ""

    parsed = us_market.parse_custom_tickers("MRVL, ionq; NVDA  MRVL")
    assert parsed == ["MRVL", "IONQ", "NVDA"]
    assert us_market.parse_custom_tickers("") == []
    assert us_market.parse_custom_tickers("!!!, ??") == []


def test_universe_has_liquid_us_stocks_and_etfs_without_duplicates():
    universe = us_market.build_universe()
    assert len(universe) == len(us_market.UNIVERSE)
    assert 45 <= len(universe) <= 60
    assert universe["ticker"].is_unique
    for ticker in ("AAPL", "MSFT", "NVDA", "AVGO", "AMD", "META", "AMZN", "GOOGL", "TSLA",
                   "PLTR", "MU", "TSM", "ASML", "QCOM", "ARM", "ORCL", "CRM", "NFLX",
                   "JPM", "GS", "BRK-B", "LLY", "UNH", "JNJ", "XOM", "CVX", "WMT", "COST",
                   "HD", "KO", "CAT", "GE", "LMT", "RTX", "V", "MA", "SPY", "QQQ", "SOXX", "XLK"):
        assert ticker in set(universe["ticker"]), ticker
    assert set(universe["sector"]) >= {"빅테크", "반도체", "AI·소프트웨어", "헬스케어", "금융", "에너지", "소비재", "산업·방산", "ETF"}
    assert int(universe["is_etf"].sum()) >= 5


def test_build_universe_adds_custom_tickers_without_duplicating_known():
    base_len = len(us_market.build_universe())
    universe = us_market.build_universe(["MRVL", "ionq", "NVDA", "MRVL", "!!"])
    assert len(universe) == base_len + 2
    custom = universe[universe["sector"] == "사용자 추가"]
    assert custom["ticker"].tolist() == ["MRVL", "IONQ"]
    assert universe["ticker"].is_unique
    assert int((universe["ticker"] == "NVDA").sum()) == 1


def test_us_links():
    assert us_market.yahoo_finance_url("nvda") == "https://finance.yahoo.com/quote/NVDA"
    assert us_market.tradingview_url("nvda") == "https://www.tradingview.com/chart/?symbol=NVDA"


def test_extract_us_history_multiindex_and_missing_tickers():
    dates = pd.bdate_range("2026-11-02", periods=5)
    broken = price_frame(dates)
    broken["Close"] = np.nan
    broken["Volume"] = np.nan
    raw = raw_yf({
        "NVDA": price_frame(dates, 180),
        "AAPL": price_frame(dates, 230),
        "BAD": broken,
    })
    long, failed = us_market.extract_us_history(raw, ["NVDA", "AAPL", "BAD", "MISSING"])

    assert failed == ["BAD", "MISSING"]
    assert set(long["ticker"]) == {"NVDA", "AAPL"}
    assert list(long.columns) == us_market.US_COLUMNS
    assert len(long) == 10
    assert long["date"].max() == pd.Timestamp("2026-11-06")
    assert pd.api.types.is_datetime64_any_dtype(long["date"])
    assert (long["volume"] > 0).all()


def test_extract_us_history_flat_single_ticker_response():
    dates = pd.bdate_range("2026-11-02", periods=3)
    raw = price_frame(dates, 100)
    long, failed = us_market.extract_us_history(raw, ["msft"])
    assert failed == []
    assert long["ticker"].unique().tolist() == ["MSFT"]
    assert len(long) == 3


def test_extract_us_history_handles_empty_input():
    long, failed = us_market.extract_us_history(None, ["NVDA"])
    assert long.empty
    assert failed == ["NVDA"]


def test_us_latest_completed_session():
    # KST 2026-12-24 00:00 = NY 2026-12-23 10:00 (정규장 진행 중) → 직전 평일 2026-12-22
    assert us_market.us_latest_completed_session(datetime(2026, 12, 24, 0, 0, tzinfo=SEOUL)) == date(2026, 12, 22)
    # KST 2026-12-24 06:30 = NY 2026-12-23 16:30 (마감 후) → 2026-12-23
    assert us_market.us_latest_completed_session(datetime(2026, 12, 24, 6, 30, tzinfo=SEOUL)) == date(2026, 12, 23)
    # 토요일 KST 낮 = 금요일 NY 밤(마감 후) → 금요일
    assert us_market.us_latest_completed_session(datetime(2026, 12, 26, 12, 0, tzinfo=SEOUL)) == date(2026, 12, 25)
    # 월요일 NY 오전 → 직전 금요일
    assert us_market.us_latest_completed_session(datetime(2026, 12, 21, 10, 0, tzinfo=NY)) == date(2026, 12, 18)
    # 마감 5분 전 16:04 ET → 아직 당일 종가 아님 → 직전 평일
    assert us_market.us_latest_completed_session(datetime(2026, 12, 23, 16, 4, tzinfo=NY)) == date(2026, 12, 22)


def test_us_basis_badge():
    badge = us_market.us_basis_badge(date(2026, 12, 22))
    assert badge == "기준일 2026-12-22(화) 미국 정규장 종가 · Yahoo Finance 무료 공개 데이터"


def test_fetch_us_history_trims_intraday_bar_and_builds_meta():
    dates = pd.bdate_range(end="2026-12-23", periods=40)

    def fake_downloader(tickers, start, end):
        return raw_yf({t: price_frame(dates, 180, 10_000_000) for t in tickers})

    data, meta = us_market.fetch_us_history(
        ["NVDA", "AAPL"],
        now=datetime(2026, 12, 24, 0, 0, tzinfo=SEOUL),
        downloader=fake_downloader,
    )

    assert data["date"].max() == pd.Timestamp("2026-12-22")  # 진행 중인 12-23 봉 제외
    assert meta["trimmed_intraday"] is True
    assert meta["partial"] is False
    assert meta["failures"] == []
    assert meta["latest_day"] == "2026-12-22"
    assert "미국 정규장 종가" in meta["latest_day_badge"]
    assert "Yahoo Finance" in meta["latest_day_badge"]
    assert meta["tickers_ok"] == 2 and meta["tickers_requested"] == 2
    assert meta["sessions"] == 39
    assert meta["source"] == "Yahoo Finance (yfinance)"


def test_fetch_us_history_keeps_completed_session_after_close():
    dates = pd.bdate_range(end="2026-12-23", periods=10)

    def fake_downloader(tickers, start, end):
        return raw_yf({t: price_frame(dates, 100) for t in tickers})

    data, meta = us_market.fetch_us_history(
        ["NVDA"],
        now=datetime(2026, 12, 24, 6, 30, tzinfo=SEOUL),  # NY 12-23 16:30 마감 후
        downloader=fake_downloader,
    )
    assert data["date"].max() == pd.Timestamp("2026-12-23")
    assert meta["trimmed_intraday"] is False
    assert meta["latest_day"] == "2026-12-23"


def test_fetch_us_history_single_fallback_and_partial_failure():
    dates = pd.bdate_range(end="2026-12-22", periods=30)
    calls: list[list[str]] = []

    def fake_downloader(tickers, start, end):
        calls.append(list(tickers))
        if len(tickers) > 1:
            # 배치 응답에 NVDA만 들어오고 GOOD·ZZZZ는 빠졌다
            return raw_yf({"NVDA": price_frame(dates, 180)})
        ticker = tickers[0]
        if ticker == "GOOD":
            return raw_yf({"GOOD": price_frame(dates, 50)})
        broken = price_frame(dates)
        broken["Close"] = np.nan
        broken["Volume"] = np.nan
        return raw_yf({ticker: broken})

    data, meta = us_market.fetch_us_history(
        ["NVDA", "GOOD", "ZZZZ"],
        now=datetime(2026, 12, 23, 9, 0, tzinfo=SEOUL),
        downloader=fake_downloader,
    )

    assert calls[0] == ["NVDA", "GOOD", "ZZZZ"]
    assert ["GOOD"] in calls[1:]
    assert ["ZZZZ"] in calls[1:]
    assert set(data["ticker"]) == {"NVDA", "GOOD"}
    assert meta["partial"] is True
    assert meta["tickers_ok"] == 2
    assert meta["tickers_requested"] == 3
    assert any(f.startswith("ZZZZ") for f in meta["failures"])
    assert not any(f.startswith("GOOD") for f in meta["failures"])


def test_fetch_us_history_batch_exception_falls_back_to_single():
    dates = pd.bdate_range(end="2026-12-22", periods=10)
    calls: list[list[str]] = []

    def fake_downloader(tickers, start, end):
        calls.append(list(tickers))
        if len(tickers) > 1:
            raise ConnectionError("batch boom")
        return raw_yf({tickers[0]: price_frame(dates, 100)})

    data, meta = us_market.fetch_us_history(
        ["NVDA", "AAPL"],
        now=datetime(2026, 12, 23, 9, 0, tzinfo=SEOUL),
        downloader=fake_downloader,
    )

    assert len(calls) == 3  # 배치 1회 실패 + 단건 2회
    assert meta["partial"] is False
    assert meta["failures"] == []
    assert set(data["ticker"]) == {"NVDA", "AAPL"}


def test_fetch_us_history_raises_when_all_fail():
    def fake_downloader(tickers, start, end):
        raise ConnectionError("offline")

    with pytest.raises(RuntimeError, match="미국 종목 데이터를 가져오지 못했습니다"):
        us_market.fetch_us_history(
            ["NVDA"],
            now=datetime(2026, 12, 23, 9, 0, tzinfo=SEOUL),
            downloader=fake_downloader,
        )


def test_fetch_us_history_rejects_empty_tickers():
    with pytest.raises(RuntimeError):
        us_market.fetch_us_history(["!!!"], now=datetime(2026, 12, 23, 9, 0, tzinfo=SEOUL))


def test_fetch_us_profiles_best_effort():
    def fetcher(ticker):
        if ticker == "BAD":
            raise RuntimeError("rate limit")
        if ticker == "ETF":
            return {"shortName": "ETF Trust", "marketCap": None}
        return {"longName": "NVIDIA Corporation", "marketCap": "3200000000000"}

    profiles = us_market.fetch_us_profiles(["NVDA", "BAD", "ETF"], fetcher=fetcher)
    assert profiles["NVDA"] == {"market_cap": 3.2e12, "name": "NVIDIA Corporation"}
    assert profiles["BAD"] == {"market_cap": None, "name": ""}
    assert profiles["ETF"]["market_cap"] is None
    assert profiles["ETF"]["name"] == "ETF Trust"


def signal_frame(
    ticker: str = "NVDA",
    n: int = 25,
    last_close: float = 110.0,
    last_volume: float = 30_000_000,
    last_high: float | None = None,
    last_low: float = 104.0,
    base_volume: float = 10_000_000,
    base_price: float = 100.0,
) -> pd.DataFrame:
    dates = pd.bdate_range(end="2026-12-22", periods=n)
    rows = []
    for i, day in enumerate(dates):
        if i == n - 1:
            close = last_close
            high = last_close if last_high is None else last_high
            low = last_low
            volume = last_volume
        else:
            close = base_price + i * 0.1
            high = close + 0.5
            low = close - 0.5
            volume = base_volume
        rows.append(
            {
                "date": day,
                "ticker": ticker,
                "open": close - 0.2,
                "high": high,
                "low": low,
                "close": close,
                "adj_close": close,
                "volume": volume,
            }
        )
    return pd.DataFrame(rows)


def test_add_us_signals_full_score_and_rank():
    frame = signal_frame()
    out = us_market.add_us_signals(frame, volume_multiple=2.0, min_dollar_volume=50_000_000)
    last = out.iloc[-1]

    assert last["volume_ratio"] == pytest.approx(3.0)
    assert last["value"] == pytest.approx(110.0 * 30_000_000)
    assert last["value_ratio_20"] == pytest.approx(3.3 / 1.0, rel=0.05)
    assert last["close_position"] == pytest.approx(1.0)
    assert last["position_vs_high20"] > 0  # 직전 20일 고점을 넘어 신고가
    assert bool(last["vol_signal"]) and bool(last["value_signal"])
    assert bool(last["near_high20"]) and bool(last["close_firm"])
    assert bool(last["signal"])
    assert last["score_volume"] == 2
    assert last["score_value"] == 1
    assert last["score_trend"] == 1
    assert last["score_close"] == 1
    assert last["score"] == 5
    assert pytest.approx(last["ret_5d"], rel=0.05) == (110 / 102.0 - 1) * 100

    # 순위 점수 = 5 + 3/5 + 3.3/5 + 1.0*0.5 + 0.5(20일선·5일선 위) - 0
    assert last["rank_score"] > 7.0
    assert bool(last["overheat"]) is False
    assert last["ma20_gap_pct"] > 0
    for col in ("avg_volume_20", "avg_value_20", "ma_5", "ma_20", "high_20", "obv", "obv_change_5", "change_pct", "ret_20d", "trend_bonus"):
        assert col in out.columns


def test_add_us_signals_quiet_day_scores_only_liquidity_point():
    frame = signal_frame(
        last_close=95.0, last_volume=10_000_000, last_high=97.0, last_low=93.5, base_price=100.0
    )
    out = us_market.add_us_signals(frame, volume_multiple=2.0, min_dollar_volume=50_000_000)
    last = out.iloc[-1]

    assert last["close_position"] == pytest.approx((95.0 - 93.5) / (97.0 - 93.5))
    assert last["score_volume"] == 0
    assert last["score_value"] == 1
    assert last["score_trend"] == 0  # 직전 20일 고가 아래
    assert last["score_close"] == 0  # 종가 위치 0.5 < 0.7
    assert last["score"] == 1
    assert last["rank_score"] < 2.0


def test_add_us_signals_overheat_penalty_applied():
    dates = pd.bdate_range(end="2026-12-22", periods=25)
    base = signal_frame(ticker="HOT", last_close=100.0, last_volume=10_000_000, last_high=100.0, last_low=99.5)
    # 5일 전 종가를 낮춰 5일 수익률 +30%로 만든다
    base.loc[19, "close"] = 77.0
    out = us_market.add_us_signals(base, volume_multiple=2.0, min_dollar_volume=50_000_000)
    last = out.iloc[-1]
    assert last["ret_5d"] >= 25
    assert bool(last["overheat"]) is True
    assert last["overheat_penalty"] == 1.0
    assert recommend.signal_badge(last) == recommend.SIGNAL_OVERHEAT


def test_add_us_signals_handles_empty_frame():
    out = us_market.add_us_signals(pd.DataFrame())
    assert out.empty


def test_add_us_signals_multiple_tickers_are_independent():
    frame = pd.concat([signal_frame("NVDA"), signal_frame("QUIET", last_close=95.0, last_volume=10_000_000, last_high=97.0, last_low=93.5)], ignore_index=True)
    out = us_market.add_us_signals(frame, volume_multiple=2.0, min_dollar_volume=50_000_000)
    latest = out[out["date"] == out["date"].max()].set_index("ticker")
    assert latest.loc["NVDA", "score"] == 5
    assert latest.loc["QUIET", "score"] == 1
    assert latest.loc["NVDA", "rank_score"] > latest.loc["QUIET", "rank_score"]


def test_fmt_usd_compact():
    assert us_market.fmt_usd_compact(2_500_000_000) == "$2.50B"
    assert us_market.fmt_usd_compact(None) == "-"
