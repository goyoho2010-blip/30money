"""core.py 단위 테스트: 회전율·영숫자 코드·KRX 파싱/필터·기준일 시각."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

import core

SEOUL = core.SEOUL


def krx_record(**overrides) -> dict:
    base = {
        "ISU_CD": "005930",
        "ISU_NM": "삼성전자",
        "MKT_NM": "KOSPI",
        "SECT_TP_NM": "유가증권시장",
        "TDD_CLSPRC": "71,000",
        "TDD_OPNPRC": "70,000",
        "TDD_HGPRC": "71,500",
        "TDD_LWPRC": "69,800",
        "ACC_TRDVOL": "12,345,678",
        "ACC_TRDVAL": "876,543,210,000",
        "FLUC_RT": "1.43",
        "MKTCAP": "4,239,000,000,000,000",
        "LIST_SHRS": "5,969,782,550",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# 1. 회전율·시가총액 계산
# ---------------------------------------------------------------------------
def test_turnover_and_market_cap_from_krx_fields():
    records = [krx_record(LIST_SHRS="10,000,000", ACC_TRDVOL="500,000", MKTCAP="300,000,000,000")]
    frame = core.normalize_krx_records(records, "KOSPI", "20261120")

    row = frame.iloc[0]
    assert row["turnover_pct"] == pytest.approx(5.0)
    assert row["market_cap"] == pytest.approx(300_000_000_000)
    assert row["listed_shares"] == pytest.approx(10_000_000)
    assert row["sector"] == "유가증권시장"


def test_market_cap_falls_back_to_close_times_listed_shares():
    records = [krx_record(MKTCAP="", LIST_SHRS="1,000,000", TDD_CLSPRC="5,000")]
    frame = core.normalize_krx_records(records, "KOSPI", "20261120")
    assert frame.iloc[0]["market_cap"] == pytest.approx(5_000_000_000)


def test_turnover_is_nan_when_listed_shares_missing():
    records = [krx_record(LIST_SHRS="")]
    frame = core.normalize_krx_records(records, "KOSPI", "20261120")
    assert pd.isna(frame.iloc[0]["turnover_pct"])


def test_turnover_columns_used_in_signal_and_filters():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-11-20"]),
            "ticker": ["005930"],
            "name": ["삼성전자"],
            "market": ["KOSPI"],
            "sector": ["유가증권시장"],
            "open": [70_000],
            "high": [71_500],
            "low": [69_800],
            "close": [71_000],
            "volume": [500_000],
            "value": [35_500_000_000],
            "change_pct": [1.43],
            "market_cap": [300_000_000_000],
            "listed_shares": [10_000_000],
        }
    )
    frame = core.attach_turnover(frame)
    frame = core.attach_universe_flags(frame)
    signals = core.add_signals(frame, volume_multiple=2.0, min_value=10_000_000_000, turnover_threshold=3.0)
    row = signals.iloc[0]
    assert row["turnover_pct"] == pytest.approx(5.0)
    assert bool(row["turnover_signal"]) is True
    assert row["score_turnover"] == 1


# ---------------------------------------------------------------------------
# 2. 영숫자 종목코드 (0030R0)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("0030R0", "0030R0"),
        ("0030r0", "0030R0"),
        (" 0030R0 ", "0030R0"),
        ("020150", "020150"),
        (20150, "020150"),
        ("20150.0", "020150"),
        ("5930", "005930"),
        ("", ""),
        ("ABCDEF", "ABCDEF"),
        ("0030R", ""),
        ("0030R00", ""),
        ("00-30R0", ""),
    ],
)
def test_normalize_ticker_accepts_alphanumeric(raw, expected):
    assert core.normalize_ticker(raw) == expected


def test_alnum_ticker_survives_parse_and_universe_flags():
    records = [
        krx_record(ISU_CD="0030R0", ISU_NM="대신밸류리츠", SECT_TP_NM="부동산투자회사",
                   TDD_CLSPRC="4,150", TDD_OPNPRC="4,140", TDD_HGPRC="4,170", TDD_LWPRC="4,120",
                   ACC_TRDVOL="300,000", ACC_TRDVAL="1,245,000,000", MKTCAP="200,000,000,000",
                   LIST_SHRS="48,000,000", FLUC_RT="0.24"),
        krx_record(ISU_CD="005930", ISU_NM="삼성전자"),
    ]
    frame = core.normalize_krx_records(records, "KOSPI", "20261120")
    assert "0030R0" in set(frame["ticker"])
    reit = frame[frame["ticker"] == "0030R0"].iloc[0]
    assert reit["turnover_pct"] == pytest.approx(0.625)
    assert bool(reit["is_reit"]) is True
    # 영숫자 코드는 우선주 코드 규칙(끝자리 숫자)에 걸리지 않는다
    assert bool(reit["is_preferred"]) is False


def test_alnum_ticker_is_searchable_and_watch_kept():
    records = [
        krx_record(ISU_CD="0030R0", ISU_NM="대신밸류리츠", SECT_TP_NM="부동산투자회사"),
        krx_record(ISU_CD="005930", ISU_NM="삼성전자"),
    ]
    frame = core.normalize_krx_records(records, "KOSPI", "20261120")
    frame["is_watch"] = frame["ticker"].eq("0030R0")

    found = core.apply_view_filters(frame, query="0030R0")
    assert set(found["ticker"]) == {"0030R0"}

    # 특수종목(리츠)은 기본 제외 대상이지만 관심 종목이면 남는다
    common_only = frame[frame["is_common"] | frame["is_watch"]]
    assert "0030R0" in set(common_only["ticker"])
    assert "005930" in set(common_only["ticker"])


# ---------------------------------------------------------------------------
# 3. KRX 파싱·유니버스 필터
# ---------------------------------------------------------------------------
def test_krx_parse_keeps_official_fields_and_types():
    frame = core.normalize_krx_records([krx_record()], "KOSPI", "20261120")
    for column in ("market_cap", "listed_shares", "turnover_pct", "sector", "value", "change_pct"):
        assert column in frame.columns
    row = frame.iloc[0]
    assert row["value"] == pytest.approx(876_543_210_000)
    assert row["change_pct"] == pytest.approx(1.43)
    assert isinstance(row["date"], pd.Timestamp)
    assert row["date"] == pd.Timestamp("2026-11-20")


def test_universe_flags_mark_special_issues():
    records = [
        krx_record(ISU_CD="005930", ISU_NM="삼성전자"),
        krx_record(ISU_CD="330590", ISU_NM="롯데리츠", SECT_TP_NM="부동산투자회사"),
        krx_record(ISU_CD="400000", ISU_NM="미래에셋스팩1호"),
        krx_record(ISU_CD="005935", ISU_NM="삼성전자우"),
        krx_record(ISU_CD="123456", ISU_NM="거래정지종목", TDD_CLSPRC="0", TDD_OPNPRC="0",
                   TDD_HGPRC="0", TDD_LWPRC="0", ACC_TRDVOL="0", ACC_TRDVAL="0"),
    ]
    frame = core.normalize_krx_records(records, "KOSPI", "20261120").set_index("ticker")

    assert bool(frame.loc["005930", "is_common"]) is True
    assert bool(frame.loc["330590", "is_reit"]) is True
    assert bool(frame.loc["400000", "is_spac"]) is True
    assert bool(frame.loc["005935", "is_preferred"]) is True
    assert bool(frame.loc["123456", "is_suspended"]) is True
    for code in ("330590", "400000", "005935", "123456"):
        assert bool(frame.loc[code, "is_common"]) is False


def test_apply_view_filters_price_cap_sector_and_watch_exception():
    records = [
        krx_record(ISU_CD="005930", ISU_NM="삼성전자", TDD_CLSPRC="71,000", MKTCAP="4,200,000,000,000,000"),
        krx_record(ISU_CD="020150", ISU_NM="롯데에너지머티리얼즈", TDD_CLSPRC="25,000", MKTCAP="900,000,000,000",
                   SECT_TP_NM="코스피"),
        krx_record(ISU_CD="0030R0", ISU_NM="대신밸류리츠", TDD_CLSPRC="4,150", MKTCAP="50,000,000,000",
                   SECT_TP_NM="부동산투자회사"),
    ]
    frame = core.normalize_krx_records(records, "KOSPI", "20261120")
    frame["is_watch"] = frame["ticker"].eq("005930")

    under_10k = core.apply_view_filters(frame, price_band="1만 원 이하")
    assert set(under_10k["ticker"]) == {"0030R0", "005930"}  # 삼성전자는 관심 종목이라 유지

    small_cap = core.apply_view_filters(frame, price_band="전체", cap_band="1,000억 미만",
                                        always_keep=frame["is_watch"])
    assert set(small_cap["ticker"]) == {"0030R0", "005930"}

    realestate = core.apply_view_filters(frame, price_band="전체", sectors=["부동산투자회사"])
    # 소속부 필터에서도 관심 종목(삼성전자)은 유지된다
    assert set(realestate["ticker"]) == {"0030R0", "005930"}

    no_watch = frame.assign(is_watch=False)
    realestate_only = core.apply_view_filters(no_watch, price_band="전체", sectors=["부동산투자회사"])
    assert set(realestate_only["ticker"]) == {"0030R0"}


# ---------------------------------------------------------------------------
# 4. 데이터 시점(전일 자료 · 다음 영업일 08:00 공개)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "now,expected",
    [
        (datetime(2026, 11, 20, 7, 59, tzinfo=SEOUL), date(2026, 11, 18)),   # 금 08:00 전 → 수(목 자료 미공개)
        (datetime(2026, 11, 20, 8, 0, tzinfo=SEOUL), date(2026, 11, 19)),    # 금 08:00 → 목(금 자료는 월 공개)
        (datetime(2026, 11, 20, 16, 30, tzinfo=SEOUL), date(2026, 11, 19)),
        (datetime(2026, 11, 21, 10, 0, tzinfo=SEOUL), date(2026, 11, 19)),   # 토 → 목(금 자료는 월 공개)
        (datetime(2026, 11, 23, 7, 30, tzinfo=SEOUL), date(2026, 11, 19)),   # 월 08:00 전 → 목
        (datetime(2026, 11, 23, 8, 5, tzinfo=SEOUL), date(2026, 11, 20)),    # 월 08:00 후 → 금
        (datetime(2026, 11, 25, 9, 0, tzinfo=SEOUL), date(2026, 11, 24)),    # 수 → 화
    ],
)
def test_latest_available_session(now, expected):
    assert core.latest_available_session(now) == expected


def test_publish_datetime_and_badge():
    published = core.krx_publish_datetime(date(2026, 11, 20))  # 금 → 월 08:00
    assert published == datetime(2026, 11, 23, 8, 0, tzinfo=SEOUL)
    badge = core.basis_badge(date(2026, 11, 20))
    assert "2026-11-20(금)" in badge
    assert "정규장 종가" in badge
    assert "2026-11-23(월) 08:00" in badge


# ---------------------------------------------------------------------------
# 5. 수집(모의 응답)
# ---------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise core.requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def test_fetch_krx_history_collects_fields_and_meta(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None):
        day = params["basDd"]
        if day != "20261120":
            return FakeResponse({"OutBlock_1": []})
        code = "005930" if url.endswith("stk_bydd_trd") else "0030R0"
        return FakeResponse({"OutBlock_1": [krx_record(ISU_CD=code, ISU_NM="테스트종목")]})

    monkeypatch.setattr(core.requests, "get", fake_get)
    data, meta = core.fetch_krx_history(
        1, "dummy", now=datetime(2026, 11, 21, 10, 0, tzinfo=SEOUL), pause=0
    )
    assert meta["latest_day"] == "2026-11-20"
    assert meta["partial"] is False
    assert meta["published_at"] == "2026-11-23 08:00"
    assert set(meta["markets"]) == {"KOSPI", "KOSDAQ"}
    assert {"market_cap", "listed_shares", "turnover_pct", "sector"} <= set(data.columns)
    assert set(data["ticker"]) == {"005930", "0030R0"}


def test_fetch_krx_history_records_market_failure(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None):
        if url.endswith("ksq_bydd_trd"):
            return FakeResponse({"OutBlock_1": []}, status_code=500)
        if params["basDd"] == "20261120":
            return FakeResponse({"OutBlock_1": [krx_record()]})
        return FakeResponse({"OutBlock_1": []})

    monkeypatch.setattr(core.requests, "get", fake_get)
    data, meta = core.fetch_krx_history(
        1, "dummy", now=datetime(2026, 11, 21, 10, 0, tzinfo=SEOUL), pause=0
    )
    assert meta["partial"] is True
    assert any("KOSDAQ" in failure for failure in meta["failures"])
    assert not data.empty


def test_fetch_krx_history_raises_auth_error(monkeypatch):
    monkeypatch.setattr(core.requests, "get", lambda *a, **k: FakeResponse({}, status_code=401))
    with pytest.raises(core.KrxAuthError):
        core.fetch_krx_history(1, "dummy", now=datetime(2026, 11, 21, 10, 0, tzinfo=SEOUL), pause=0)


def test_fetch_krx_history_requires_key():
    with pytest.raises(core.KrxAuthError):
        core.fetch_krx_history(1, "")


# ---------------------------------------------------------------------------
# 6. 점수·설명
# ---------------------------------------------------------------------------
def test_score_breakdown_sums_to_score_and_reason_mentions_turnover():
    records = [krx_record()]
    frame = core.normalize_krx_records(records, "KOSPI", "20261120")
    signals = core.add_signals(frame, 2.0, 10_000_000_000, 3.0)
    row = signals.iloc[0]
    breakdown = core.score_breakdown(row)
    assert int(breakdown["획득"].sum()) == int(row["score"])
    assert int(breakdown["배점"].sum()) == 5
    assert "회전율 0.2%" in core.describe_signal(row)


def test_upload_normalizer_accepts_alnum_code_and_turnover_columns():
    upload = pd.DataFrame(
        {
            "날짜": ["2026-11-20", "2026-11-20"],
            "종목코드": ["0030r0", "005930"],
            "종목명": ["대신밸류리츠", "삼성전자"],
            "시가": ["4,140", "70,000"],
            "고가": ["4,170", "71,500"],
            "저가": ["4,120", "69,800"],
            "종가": ["4,150", "71,000"],
            "거래량": ["300,000", "12,345,678"],
            "상장주식수": ["48,000,000", "5,969,782,550"],
        }
    )
    frame = core.normalize_upload(upload).set_index("ticker")
    assert frame.loc["0030R0", "turnover_pct"] == pytest.approx(0.625)
    assert frame.loc["005930", "turnover_pct"] == pytest.approx(12_345_678 / 5_969_782_550 * 100)
    # 등락률 열이 없으면 전일 종가 대비로 계산한다(첫날은 결측)
    assert "change_pct" in frame.columns
