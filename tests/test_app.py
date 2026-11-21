"""AppTest 화면 렌더링 테스트: 어떤 경로에서도 예외 0건."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import core

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def sample_data() -> pd.DataFrame:
    """8거래일 × 4종목 합성 데이터(마지막 날 거래량 급증 포함)."""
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


def make_app(authenticated: bool = True) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.secrets["APP_PASSWORD"] = "test-password"
    if authenticated:
        at.session_state["app_authenticated"] = True
    return at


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


def test_app_warns_without_krx_key():
    at = make_app()
    at.run()
    assert not at.exception
    assert any("인증키" in warning.value for warning in at.warning)


def test_app_renders_market_view_without_exception(monkeypatch):
    monkeypatch.setattr(core, "fetch_krx_history", lambda days, api_key: (sample_data(), dict(META)))

    at = make_app()
    at.secrets["KRX_API_KEY"] = "dummy-key"
    at.run()

    assert not at.exception
    labels = [tab.label for tab in at.tabs]
    assert labels == ["종목 레이더", "종목별 차트", "보유종목 매도 점검 (전일 종가 기준)"]
    captions = " ".join(caption.value for caption in at.caption)
    assert "출처: 한국거래소(KRX) 통계정보" in captions
    assert "정규장 종가" in captions
    # 회전율·시가총액 안내가 화면에 노출된다
    markdown_text = " ".join(m.value for m in at.markdown)
    assert "회전율" in markdown_text


def test_app_renders_position_review_tab_without_exception(monkeypatch):
    monkeypatch.setattr(core, "fetch_krx_history", lambda days, api_key: (sample_data(), dict(META)))

    at = make_app()
    at.secrets["KRX_API_KEY"] = "dummy-key"
    at.session_state["eod_positions"] = [
        {"ticker": "020150", "name": "롯데에너지머티리얼즈", "quantity": 10, "avg_cost": 24_000}
    ]
    at.run()

    assert not at.exception
    assert any("보유종목 매도 점검" in block.value for block in at.subheader)
    body_text = " ".join(capture.value for capture in at.caption)
    assert "전일 정규장 종가" in body_text or "정규장 종가" in body_text
