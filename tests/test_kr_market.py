"""한국 대표 종목 무료 보완(kr_market) 테스트: 유니버스·코드·기준일·yfinance 정규화·실패 처리·점수."""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import kr_market
import recommend
import us_market

SEOUL = ZoneInfo("Asia/Seoul")


def price_frame(dates, base: float = 100_000.0, base_vol: float = 1_000_000, last_mult: float = 1.0) -> pd.DataFrame:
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
    """{yahoo ticker: 프레임} → yfinance(group_by='ticker') MultiIndex 프레임."""
    return pd.concat(frames, axis=1)


# ---------------------------------------------------------------------------
# 유니버스·코드
# ---------------------------------------------------------------------------
def test_universe_has_about_50_kr_stocks_with_kospi_and_kosdaq():
    universe = kr_market.build_universe()
    assert len(universe) == len(kr_market.UNIVERSE) == 50
    assert 40 <= len(universe) <= 50
    assert universe["yahoo"].is_unique
    assert universe["ticker"].is_unique
    assert set(universe["market"]) == {"KOSPI", "KOSDAQ"}
    assert (universe["market"] == "KOSPI").sum() >= 25
    assert (universe["market"] == "KOSDAQ").sum() >= 10
    for sector in ("반도체", "2차전지", "자동차", "바이오", "금융", "플랫폼", "방산", "조선", "원전·에너지"):
        assert sector in set(universe["sector"]), sector
    for yahoo, code in (("005930.KS", "005930"), ("000660.KS", "000660"), ("373220.KS", "373220"),
                        ("012450.KS", "012450"), ("247540.KQ", "247540"), ("196170.KQ", "196170"),
                        ("352820.KQ", "352820")):
        row = universe[universe["yahoo"] == yahoo]
        assert len(row) == 1, yahoo
        assert row.iloc[0]["ticker"] == code
    # 모든 항목이 6자리 코드와 .KS/.KQ 형식이다
    assert universe["ticker"].str.fullmatch(r"\d{6}").all()
    assert universe["yahoo"].str.fullmatch(r"\d{6}\.(KS|KQ)").all()


def test_normalize_kr_code_and_yahoo_ticker():
    assert kr_market.normalize_kr_code("5930") == "005930"
    assert kr_market.normalize_kr_code(" 005930 ") == "005930"
    assert kr_market.normalize_kr_code("005930.0") == "005930"
    assert kr_market.normalize_kr_code("0030R0") == ""   # 영숫자 코드는 제외
    assert kr_market.normalize_kr_code("12345") == "012345"
    assert kr_market.normalize_kr_code("1234567") == ""
    assert kr_market.normalize_kr_code(None) == ""

    assert kr_market.normalize_yahoo_kr_ticker(" 005930.ks ") == "005930.KS"
    assert kr_market.normalize_yahoo_kr_ticker("247540.kq") == "247540.KQ"
    assert kr_market.normalize_yahoo_kr_ticker("005930") == ""
    assert kr_market.normalize_yahoo_kr_ticker("NVDA") == ""
    assert kr_market.normalize_yahoo_kr_ticker(None) == ""


def test_watchlist_codes_keeps_only_six_digit_numeric_codes():
    watchlist = {"005930": "삼성전자", "0030R0": "대신밸류리츠", "123456": "테스트", "005930": "삼성전자"}
    codes = kr_market.watchlist_codes(watchlist)
    assert "0030R0" not in codes
    assert "123456" in codes
    assert len(codes) == len(set(codes))
    assert kr_market.watchlist_codes({}) == []
    assert kr_market.watchlist_codes(None) == []


def test_build_universe_adds_watchlist_code_with_both_suffixes_without_duplicating_known():
    base_len = len(kr_market.build_universe())
    universe = kr_market.build_universe(["123456", "005930", "0030R0", "123456"])
    added = universe[universe["sector"] == "사용자 추가"]
    assert sorted(added["yahoo"].tolist()) == ["123456.KQ", "123456.KS"]
    assert set(added["ticker"]) == {"123456"}
    assert len(universe) == base_len + 2
    assert int((universe["ticker"] == "005930").sum()) == 1


# ---------------------------------------------------------------------------
# 기준일·배지
# ---------------------------------------------------------------------------
def test_kr_latest_completed_session_cutoff_at_1535_kst():
    # 2026-12-31(목) 01:54 KST: 12-30 정규장은 끝났고 12-31 장 시작 전 → 12-30(수)
    assert kr_market.kr_latest_completed_session(datetime(2026, 12, 31, 1, 54, tzinfo=SEOUL)) == date(2026, 12, 30)
    # 2026-12-30(수) 15:20 KST: 아직 정규장 진행 중 → 직전 평일 12-29(화)
    assert kr_market.kr_latest_completed_session(datetime(2026, 12, 30, 15, 20, tzinfo=SEOUL)) == date(2026, 12, 29)
    # 15:34 KST: 여유 시간(5분) 전 → 직전 평일
    assert kr_market.kr_latest_completed_session(datetime(2026, 12, 30, 15, 34, tzinfo=SEOUL)) == date(2026, 12, 29)
    # 15:35 KST: 마감 + 여유 5분 경과 → 당일
    assert kr_market.kr_latest_completed_session(datetime(2026, 12, 30, 15, 35, tzinfo=SEOUL)) == date(2026, 12, 30)
    # 월요일 오전 → 금요일
    assert kr_market.kr_latest_completed_session(datetime(2026, 12, 28, 9, 0, tzinfo=SEOUL)) == date(2026, 12, 25)
    # 토요일 → 금요일
    assert kr_market.kr_latest_completed_session(datetime(2026, 12, 26, 12, 0, tzinfo=SEOUL)) == date(2026, 12, 25)


def test_kr_yahoo_basis_badge_is_honest_about_source():
    badge = kr_market.kr_yahoo_basis_badge(date(2026, 12, 29))
    assert "2026-12-29(화)" in badge
    assert "한국 정규장 종가" in badge
    assert "Yahoo Finance 무료 공개 데이터" in badge
    assert "대표 50종목" in badge
    assert "공식 KRX 아님" in badge

    custom = kr_market.kr_yahoo_basis_badge(date(2026, 12, 29), custom_count=2)
    assert "관심 2종목" in custom


# ---------------------------------------------------------------------------
# yfinance 응답 정규화
# ---------------------------------------------------------------------------
def test_extract_kr_history_multiindex_and_missing_tickers():
    dates = pd.bdate_range("2026-11-02", periods=5)
    broken = price_frame(dates)
    broken["Close"] = np.nan
    broken["Volume"] = np.nan
    raw = raw_yf({
        "005930.KS": price_frame(dates, 70_000),
        "247540.KQ": price_frame(dates, 100_000),
        "999999.KS": broken,
    })
    long, failed = kr_market.extract_kr_history(raw, ["005930.KS", "247540.KQ", "999999.KS", "888888.KQ"])

    assert failed == ["999999.KS", "888888.KQ"]
    assert set(long["ticker"]) == {"005930", "247540"}
    assert set(long["yahoo"]) == {"005930.KS", "247540.KQ"}
    assert list(long.columns) == kr_market.KR_COLUMNS
    assert len(long) == 10
    assert long["date"].max() == pd.Timestamp("2026-11-06")
    assert pd.api.types.is_datetime64_any_dtype(long["date"])
    assert (long["volume"] > 0).all()


def test_extract_kr_history_flat_single_ticker_response():
    dates = pd.bdate_range("2026-11-02", periods=3)
    raw = price_frame(dates, 70_000)
    long, failed = kr_market.extract_kr_history(raw, ["005930.ks"])
    assert failed == []
    assert long["ticker"].unique().tolist() == ["005930"]
    assert long["yahoo"].unique().tolist() == ["005930.KS"]
    assert len(long) == 3


def test_extract_kr_history_handles_empty_input():
    long, failed = kr_market.extract_kr_history(None, ["005930.KS"])
    assert long.empty
    assert failed == ["005930.KS"]


# ---------------------------------------------------------------------------
# 수집 (가짜 downloader)
# ---------------------------------------------------------------------------
def _fake_all_universe(dates, base_mult=1.0):
    """유니버스 전 종목에 합성 일봉을 만들어 주는 downloader 헬퍼."""

    def downloader(tickers, start, end):
        return raw_yf({t: price_frame(dates, 50_000 * base_mult, 1_000_000) for t in tickers})

    return downloader


def test_fetch_kr_history_trims_intraday_bar_and_builds_meta():
    dates = pd.bdate_range(end="2026-12-30", periods=40)
    data, meta = kr_market.fetch_kr_history(
        now=datetime(2026, 12, 30, 10, 0, tzinfo=SEOUL),  # 장중 → 12-30 봉 제외
        downloader=_fake_all_universe(dates),
    )

    assert data["date"].max() == pd.Timestamp("2026-12-29")
    assert meta["trimmed_intraday"] is True
    assert meta["partial"] is False
    assert meta["failures"] == []
    assert meta["latest_day"] == "2026-12-29"
    assert "공식 KRX 아님" in meta["latest_day_badge"]
    assert "Yahoo Finance 무료 공개 데이터" in meta["latest_day_badge"]
    assert meta["tickers_ok"] == 50 and meta["tickers_requested"] == 50
    assert meta["sessions"] == 39
    assert meta["official_krx"] is False
    assert meta["source"].startswith("Yahoo Finance")
    # 종목명·시장·섹터가 유니버스에서 붙는다
    row = data[(data["ticker"] == "005930")].iloc[-1]
    assert row["name"] == "삼성전자"
    assert row["market"] == "KOSPI"
    assert row["sector"] == "반도체"
    assert "name" in data.columns and "market" in data.columns and "sector" in data.columns


def test_fetch_kr_history_keeps_completed_session_after_close():
    dates = pd.bdate_range(end="2026-12-30", periods=10)
    data, meta = kr_market.fetch_kr_history(
        now=datetime(2026, 12, 30, 16, 0, tzinfo=SEOUL),  # 마감 + 여유 후
        downloader=_fake_all_universe(dates),
    )
    assert data["date"].max() == pd.Timestamp("2026-12-30")
    assert meta["trimmed_intraday"] is False
    assert meta["latest_day"] == "2026-12-30"


def test_fetch_kr_history_picks_one_suffix_per_watchlist_code():
    dates = pd.bdate_range(end="2026-12-29", periods=20)
    long_dates = pd.bdate_range(end="2026-12-30", periods=20)

    def downloader(tickers, start, end):
        frames = {t: price_frame(dates, 50_000) for t in tickers if t not in {"123456.KS", "123456.KQ"}}
        if "123456.KS" in tickers:
            frames["123456.KS"] = price_frame(dates, 10_000)
        if "123456.KQ" in tickers:
            frames["123456.KQ"] = price_frame(long_dates, 20_000)  # 더 최근 날짜까지 있는 쪽
        return raw_yf(frames)

    data, meta = kr_market.fetch_kr_history(
        codes=["123456"],
        now=datetime(2026, 12, 31, 1, 54, tzinfo=SEOUL),
        downloader=downloader,
    )
    custom = data[data["ticker"] == "123456"]
    assert custom["yahoo"].unique().tolist() == ["123456.KQ"]
    assert custom["date"].max() == pd.Timestamp("2026-12-30")
    assert meta["tickers_requested"] == 51
    assert meta["tickers_ok"] == 51
    assert meta["custom_codes"] == ["123456"]
    assert "관심 1종목" in meta["latest_day_badge"]


def test_fetch_kr_history_single_fallback_and_partial_failure():
    dates = pd.bdate_range(end="2026-12-29", periods=30)
    calls: list[list[str]] = []

    def downloader(tickers, start, end):
        calls.append(list(tickers))
        if len(tickers) > 1:
            # 배치 응답에 005930만 들어오고 000660·247540은 빠졌다
            return raw_yf({"005930.KS": price_frame(dates, 70_000)})
        ticker = tickers[0]
        if ticker == "000660.KS":
            return raw_yf({ticker: price_frame(dates, 180_000)})
        broken = price_frame(dates)
        broken["Close"] = np.nan
        broken["Volume"] = np.nan
        return raw_yf({ticker: broken})

    data, meta = kr_market.fetch_kr_history(
        now=datetime(2026, 12, 31, 1, 54, tzinfo=SEOUL),
        downloader=downloader,
    )

    assert len(calls[0]) == 50
    assert ["000660.KS"] in calls[1:]
    assert ["247540.KQ"] in calls[1:]
    assert {"005930", "000660"} <= set(data["ticker"])
    assert "247540" not in set(data["ticker"])
    assert meta["partial"] is True
    assert meta["tickers_ok"] == 2
    assert meta["tickers_requested"] == 50
    assert len(meta["failures"]) == 48
    assert any(f.startswith("247540") for f in meta["failures"])
    assert not any(f.startswith("005930") for f in meta["failures"])
    assert not any(f.startswith("000660") for f in meta["failures"])


def test_fetch_kr_history_batch_exception_falls_back_to_single():
    dates = pd.bdate_range(end="2026-12-29", periods=10)
    calls: list[list[str]] = []

    def downloader(tickers, start, end):
        calls.append(list(tickers))
        if len(tickers) > 1:
            raise ConnectionError("batch boom")
        return raw_yf({tickers[0]: price_frame(dates, 70_000)})

    data, meta = kr_market.fetch_kr_history(
        now=datetime(2026, 12, 31, 1, 54, tzinfo=SEOUL),
        downloader=downloader,
    )
    assert len(calls) == 51  # 배치 1회 실패 + 단건 50회
    assert meta["partial"] is False
    assert meta["failures"] == []
    assert meta["tickers_ok"] == 50


def test_fetch_kr_history_raises_when_all_fail():
    def downloader(tickers, start, end):
        raise ConnectionError("offline")

    with pytest.raises(RuntimeError, match="한국 대표 종목 데이터를 가져오지 못했습니다"):
        kr_market.fetch_kr_history(
            now=datetime(2026, 12, 31, 1, 54, tzinfo=SEOUL),
            downloader=downloader,
        )


# ---------------------------------------------------------------------------
# 지표·점수
# ---------------------------------------------------------------------------
def _kr_signal_frame(last_mult: float = 3.0) -> pd.DataFrame:
    dates = pd.bdate_range(end="2026-12-29", periods=30)
    rows = []
    for i, day in enumerate(dates):
        close = 100_000 * (1 + i * 0.001)
        if i == len(dates) - 1:
            close = 100_000 * 1.03 * (1 + 20 * 0.001)  # 20일 신고가 경신
        volume = 1_000_000 * (last_mult if i == len(dates) - 1 else 1.0)
        rows.append(
            {
                "date": day,
                "ticker": "005930",
                "yahoo": "005930.KS",
                "name": "삼성전자",
                "market": "KOSPI",
                "sector": "반도체",
                "open": close * 0.99,
                "high": close * 1.005,
                "low": close * 0.98,
                "close": close,
                "adj_close": close,
                "volume": volume,
            }
        )
    return pd.DataFrame(rows)


def test_add_kr_signals_uses_same_formula_as_us_market():
    frame = _kr_signal_frame(last_mult=3.0)
    out = kr_market.add_kr_signals(frame, volume_multiple=2.0, min_value_won=1_000_000_000)
    last = out.iloc[-1]

    assert last["score_volume"] == 2
    assert last["score_value"] == 1
    assert last["score_trend"] == 1
    assert last["score_close"] == 1
    assert last["score"] == 5
    assert bool(last["vol_signal"]) is True

    expected = us_market.add_us_signals(frame, 2.0, 1_000_000_000).iloc[-1]
    assert abs(last["rank_score"] - expected["rank_score"]) < 1e-9
    assert last["trend_bonus"] == expected["trend_bonus"]

    badge = recommend.signal_badge(last)
    assert badge in {recommend.SIGNAL_WATCH, recommend.SIGNAL_OVERHEAT, recommend.SIGNAL_WAIT}


def test_add_kr_signals_respects_value_threshold_and_empty_input():
    frame = _kr_signal_frame(last_mult=3.0)
    out = kr_market.add_kr_signals(frame, volume_multiple=2.0, min_value_won=10 ** 18)
    assert out.iloc[-1]["score_value"] == 0
    assert out.iloc[-1]["score"] == 4

    empty = kr_market.add_kr_signals(pd.DataFrame())
    assert empty.empty


def test_top_picks_work_on_kr_signals():
    frame = _kr_signal_frame(last_mult=3.0)
    out = kr_market.add_kr_signals(frame, volume_multiple=2.0, min_value_won=1_000_000_000)
    latest = out[out["date"] == out["date"].max()]
    top = recommend.build_top_picks(latest, n=5, market="KR", min_value=500_000_000)

    assert len(top) == 1
    row = top.iloc[0]
    assert row["ticker"] == "005930"
    assert row["rank"] == 1
    assert "거래대금" in row["reason"] and "억" in row["reason"]
    assert row["warning"]


def test_naver_finance_url():
    assert kr_market.naver_finance_url("005930") == "https://finance.naver.com/item/main.naver?code=005930"
