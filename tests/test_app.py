"""AppTest 화면 렌더링 테스트: 어떤 경로에서도 예외 0건."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import core
import kr_market
import us_market

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")

EXPECTED_TABS = [
    "⭐ 오늘의 자동 포착 Top 5 (한국·미국)",
    "종목 레이더 (한국)",
    "종목별 차트 (한국)",
    "보유종목 매도 점검 (전일 종가 기준)",
    "미국 종목 레이더",
    "미국 종목 차트",
]


def sample_data() -> pd.DataFrame:
    """8거래일 × 4종목 합성 한국 데이터(마지막 날 거래량 급증 포함)."""
    dates = pd.bdate_range("2026-11-11", periods=8)
    specs = [
        ("005930", "삼성전자", "KOSPI", "유가증권시장", 70_000, 5_969_782_550, 100_000, 200_000),
        ("020150", "롯데에너지머티리얼즈", "KOSPI", "유가증권시장", 25_000, 10_000_000, 100_000, 600_000),
        ("0030R0", "대신밸류리츠", "KOSPI", "부동산투자회사", 4_150, 48_000_000, 50_000, 300_000),
        ("400000", "미래에셋스팩1호", "KOSDAQ", "코스닥시장", 2_100, 5_000_000, 20_000, 20_000),
    ]
    rows = []
    for index, (ticker, name, market, sector, base, shares, volume, last_volume) in enumerate(specs):
        for step, day in enumerate(dates):
            close = base + step * 50
            vol = last_volume if step == len(dates) - 1 else volume
            rows.append(
                {
                    "date": day,
                    "ticker": ticker,
                    "name": name,
                    "market": market,
                    "sector": sector,
                    "open": close - 30,
                    "high": close + 120,
                    "low": close - 150,
                    "close": close,
                    "volume": vol,
                    "value": close * vol,
                    "change_pct": 1.5,
                    "market_cap": close * shares,
                    "listed_shares": shares,
                }
            )
    frame = pd.DataFrame(rows)
    frame = core.attach_turnover(frame)
    frame = core.attach_universe_flags(frame)
    return frame


META = {
    "latest_day": "2026-11-20",
    "latest_day_badge": core.basis_badge(date(2026, 11, 20)),
    "published_at": "2026-11-23 08:00",
    "sessions": 8,
    "markets": ["KOSPI", "KOSDAQ"],
    "failures": [],
    "partial": False,
    "requested_at": "2026-11-21 10:00",
}


def sample_us_data() -> pd.DataFrame:
    """30거래일 × 5종목 합성 미국 일봉(마지막 날 거래량 급증 포함)."""
    dates = pd.bdate_range("2026-11-05", periods=30)
    specs = [
        ("NVDA", 180.0, 40_000_000, 3.0),
        ("AAPL", 230.0, 50_000_000, 1.0),
        ("MSFT", 450.0, 20_000_000, 1.2),
        ("AVGO", 250.0, 10_000_000, 2.5),
        ("SPY", 600.0, 70_000_000, 1.1),
    ]
    rows = []
    for ticker, base, base_vol, last_mult in specs:
        for step, day in enumerate(dates):
            close = base * (1 + step * 0.001)
            volume = base_vol * (last_mult if step == len(dates) - 1 else 1.0)
            rows.append(
                {
                    "date": day,
                    "ticker": ticker,
                    "open": close * 0.995,
                    "high": close * 1.004,
                    "low": close * 0.99,
                    "close": close,
                    "adj_close": close,
                    "volume": volume,
                }
            )
    return pd.DataFrame(rows)


US_META = {
    "latest_day": "2026-12-22",
    "latest_day_badge": us_market.us_basis_badge(date(2026, 12, 22)),
    "sessions": 30,
    "tickers_requested": 59,
    "tickers_ok": 5,
    "failures": [],
    "partial": False,
    "trimmed_intraday": True,
    "requested_at": "2026-12-24 00:10",
    "source": "Yahoo Finance (yfinance)",
}

US_PROFILES = {
    "NVDA": {"market_cap": 3.2e12, "name": "NVIDIA Corporation"},
    "AAPL": {"market_cap": 4.9e12, "name": "Apple Inc."},
    "MSFT": {"market_cap": 3.4e12, "name": "Microsoft Corporation"},
    "AVGO": {"market_cap": 1.2e12, "name": "Broadcom Inc."},
    "SPY": {"market_cap": None, "name": "SPDR S&P 500 ETF Trust"},
}


KR_FALLBACK_SPECS = [
    ("005930", "삼성전자", "KOSPI", "반도체", 70_000.0, 12_000_000, 2.4),
    ("000660", "SK하이닉스", "KOSPI", "반도체", 250_000.0, 3_000_000, 2.2),
    ("012450", "한화에어로스페이스", "KOSPI", "방산", 700_000.0, 300_000, 2.0),
    ("373220", "LG에너지솔루션", "KOSPI", "2차전지", 350_000.0, 500_000, 1.0),
    ("247540", "에코프로비엠", "KOSDAQ", "2차전지", 100_000.0, 400_000, 1.5),
]


def sample_kr_yahoo() -> pd.DataFrame:
    """30거래일 × 5종목 합성 한국 Yahoo 일봉(마지막 날 거래량 급증 포함)."""
    dates = pd.bdate_range(end="2026-12-29", periods=30)
    rows = []
    for ticker, name, market, sector, base, base_vol, last_mult in KR_FALLBACK_SPECS:
        for step, day in enumerate(dates):
            close = base * (1 + step * 0.001)
            volume = base_vol * (last_mult if step == len(dates) - 1 else 1.0)
            rows.append(
                {
                    "date": day,
                    "ticker": ticker,
                    "name": name,
                    "market": market,
                    "sector": sector,
                    "open": close * 0.995,
                    "high": close * 1.004,
                    "low": close * 0.99,
                    "close": close,
                    "adj_close": close,
                    "volume": volume,
                    "yahoo": f"{ticker}.{'KQ' if market == 'KOSDAQ' else 'KS'}",
                }
            )
    return pd.DataFrame(rows)


KR_YAHOO_META = {
    "latest_day": "2026-12-29",
    "latest_day_badge": kr_market.kr_yahoo_basis_badge(date(2026, 12, 29)),
    "sessions": 30,
    "tickers_requested": 5,
    "tickers_ok": 5,
    "base_universe_size": 50,
    "custom_codes": [],
    "failures": [],
    "partial": False,
    "trimmed_intraday": False,
    "requested_at": "2026-12-31 01:55",
    "source": "Yahoo Finance (yfinance) · 한국 대표 종목",
    "official_krx": False,
    "calendar_days": 120,
}


@pytest.fixture(autouse=True)
def _clear_streamlit_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture
def fake_us(monkeypatch):
    """미국·한국 보완 yfinance 수집을 합성 데이터로 대체한다(테스트가 실네트워크에 의존하지 않게)."""
    calls: dict = {}

    def fake_fetch(tickers=None, calendar_days=95, now=None, downloader=None):
        calls["tickers"] = tuple(tickers or [])
        return sample_us_data(), dict(US_META)

    def fake_profiles(tickers, fetcher=None, max_workers=6, max_seconds=8.0):
        return {t: US_PROFILES.get(t, {"market_cap": None, "name": ""}) for t in tickers}

    kr_codes: dict = {}

    def fake_kr_fetch(codes=None, calendar_days=120, now=None, downloader=None):
        kr_codes["last"] = tuple(codes or [])
        return sample_kr_yahoo(), dict(KR_YAHOO_META)

    monkeypatch.setattr(us_market, "fetch_us_history", fake_fetch)
    monkeypatch.setattr(us_market, "fetch_us_profiles", fake_profiles)
    monkeypatch.setattr(kr_market, "fetch_kr_history", fake_kr_fetch)
    calls["kr_codes"] = kr_codes
    return calls


def make_app(authenticated: bool = True) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.secrets["APP_PASSWORD"] = "test-password"
    if authenticated:
        at.session_state["app_authenticated"] = True
    return at


def all_markdown(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


def all_captions(at: AppTest) -> str:
    return " ".join(c.value for c in at.caption)


def all_subheaders(at: AppTest) -> str:
    return " ".join(s.value for s in at.subheader)


def test_app_requires_password_without_secret():
    if (Path(APP_PATH).parent / ".streamlit" / "secrets.toml").exists():
        pytest.skip("로컬 .streamlit/secrets.toml이 있으면 앱이 정상적으로 비밀번호 게이트를 그립니다")
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    assert not at.exception
    assert any("비밀번호" in error.value for error in at.error)


def test_app_shows_login_form_when_not_authenticated():
    at = make_app(authenticated=False)
    at.run()
    assert not at.exception
    assert any("로그인" in title.value for title in at.title)


def test_app_warns_without_krx_key_but_renders_us_top5(fake_us):
    at = make_app()
    at.run()
    assert not at.exception
    warnings = " ".join(w.value for w in at.warning)
    assert "인증키" in warnings

    subheaders = all_subheaders(at)
    assert "미국 Top 5" in subheaders
    assert "한국 Top 5" in subheaders

    markdown = all_markdown(at)
    assert "NVDA" in markdown
    assert "미국(US)" in markdown
    assert "한국(KR)" in markdown
    assert "왜 뽑혔나" in markdown
    assert "주의 포인트" in markdown
    assert "Yahoo Finance" in markdown
    assert "TradingView" in markdown
    assert "투자 자문" in markdown


def test_app_kr_yahoo_fallback_fills_korean_top5_and_summary_table(fake_us):
    at = make_app()
    at.run()
    assert not at.exception

    markdown = all_markdown(at)
    # 요약 표가 맨 위에 있고 한국·미국 종목이 함께 들어간다
    assert "한눈에 보기" in markdown
    assert "<table" in markdown
    for header in ("종목", "시장", "종가", "등락", "수급", "배지", "거래량", "20일선"):
        assert header in markdown, header
    assert "삼성전자" in markdown and "005930" in markdown
    assert "NVDA" in markdown

    captions = all_captions(at)
    assert "공식 KRX 아님" in captions
    assert "Yahoo Finance 무료 공개 데이터" in captions
    assert "수집 5/5종목(실패 0건)" in captions
    assert "✅" not in captions

    # 한국 Top 5 카드가 Yahoo 보완 스캔으로 채워진다
    assert "한국(KR)" in markdown
    assert "네이버 금융" in markdown
    assert "DART 공시" in markdown
    fallback_note = next(c.value for c in at.caption if "KRX 인증키 없이" in c.value)
    assert "공식 KRX 데이터가 아니" in fallback_note


def test_app_summary_table_comes_before_detail_cards(fake_us):
    at = make_app()
    at.run()
    assert not at.exception
    mds = [m.value for m in at.markdown]
    table_idx = next(i for i, value in enumerate(mds) if "<table" in value)
    card_idx = next(i for i, value in enumerate(mds) if "#### 1위" in value)
    assert table_idx < card_idx
    # 요약 표 바로 아래에 한국·미국 기준일·출처 캡션이 온다
    captions = [c.value for c in at.caption]
    assert any(value.startswith("🇰🇷 기준일") and "공식 KRX 아님" in value for value in captions)
    assert any(value.startswith("🇺🇸 기준일") for value in captions)


def test_app_header_is_compact_and_watchlist_form_is_collapsed_below_tabs(fake_us):
    at = make_app()
    at.run()
    assert not at.exception

    children = list(at.main.children.values())
    child_types = [type(child).__name__ for child in children]
    # 맨 위에는 제목·짧은 안내 캡션·접힘 안내만 두고, 큰 입력 폼이 첫 화면을 가리지 않는다
    assert child_types[:4] == ["Title", "Caption", "Caption", "Expander"]
    top_expander = children[3]
    assert "자료 시점 안내" in top_expander.label
    assert top_expander.proto.expanded is False

    block_idx = next(i for i, child in enumerate(children) if type(child).__name__ == "Block")
    wl_idx = next(
        i
        for i, child in enumerate(children)
        if type(child).__name__ == "Expander" and "관심 종목 (한국) 관리" in child.label
    )
    assert wl_idx > block_idx  # 관심 종목 폼은 탭(추천 결과) 아래 접힘 구역에 있다
    assert children[wl_idx].proto.expanded is False
    # 관심 종목 입력 폼은 접힘 구역 안에 있다
    assert any(field.label == "종목코드" for field in children[wl_idx].text_input)


def test_app_without_krx_key_has_no_pre_tab_badge_block(fake_us):
    at = make_app()
    at.run()
    assert not at.exception
    children = list(at.main.children.values())
    child_types = [type(child).__name__ for child in children]
    assert "Info" not in child_types[:5]


def test_app_renders_market_view_without_exception(fake_us, monkeypatch):
    monkeypatch.setattr(core, "fetch_krx_history", lambda days, api_key: (sample_data(), dict(META)))

    at = make_app()
    at.secrets["KRX_API_KEY"] = "dummy-key"
    at.run()

    assert not at.exception
    labels = [tab.label for tab in at.tabs]
    assert labels == EXPECTED_TABS

    captions = all_captions(at)
    assert "출처: 한국거래소(KRX) 통계정보" in captions
    assert "정규장 종가" in captions
    assert "Yahoo Finance" in captions

    # 회전율·시가총액 안내와 한국 Top 5 카드가 화면에 노출된다
    markdown_text = all_markdown(at)
    assert "회전율" in markdown_text
    assert "한국(KR)" in markdown_text
    assert "네이버 금융" in markdown_text


def test_app_renders_position_review_tab_without_exception(fake_us, monkeypatch):
    monkeypatch.setattr(core, "fetch_krx_history", lambda days, api_key: (sample_data(), dict(META)))

    at = make_app()
    at.secrets["KRX_API_KEY"] = "dummy-key"
    at.session_state["eod_positions"] = [
        {"ticker": "020150", "name": "롯데에너지머티리얼즈", "quantity": 10, "avg_cost": 24_000}
    ]
    at.run()

    assert not at.exception
    assert any("보유종목 매도 점검" in block.value for block in at.subheader)
    body_text = all_captions(at)
    assert "전일 정규장 종가" in body_text or "정규장 종가" in body_text


def test_app_us_only_renders_us_tabs_without_krx(fake_us):
    at = make_app()
    at.run()
    assert not at.exception
    # 미국 종목 레이더 표·상세 표·차트 표 등 데이터프레임이 렌더링된다
    assert len(at.dataframe) >= 2
    assert "미국 Top 5" in all_subheaders(at)
    captions = all_captions(at)
    assert "Yahoo Finance" in captions
    assert "미국 정규장 종가" in captions


def test_app_survives_us_fetch_failure(fake_us, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("Yahoo Finance 응답 없음")

    monkeypatch.setattr(us_market, "fetch_us_history", boom)

    at = make_app()
    at.run()
    assert not at.exception
    warnings = " ".join(w.value for w in at.warning)
    assert "미국 종목 데이터를 불러오지 못했습니다" in warnings


def test_app_custom_us_tickers_are_scanned(fake_us):
    at = make_app()
    at.run()
    assert not at.exception
    assert "MRVL" not in fake_us["tickers"]

    field = next(t for t in at.sidebar.text_input if t.label == "추가할 미국 티커 (쉼표 구분)")
    field.set_value("MRVL, IONQ")
    at.run()

    assert not at.exception
    assert "MRVL" in fake_us["tickers"]
    assert "IONQ" in fake_us["tickers"]
    assert "NVDA" in fake_us["tickers"]
