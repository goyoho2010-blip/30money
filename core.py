"""수급 흔적 레이더 v2 계산·수집 코어.

화면(app.py)과 분리된 순수 로직 모음입니다. 여기 있는 함수는 Streamlit에 의존하지 않으므로
pytest에서 그대로 검증할 수 있습니다.

데이터 원칙 (2026-11 기준 확인):
- KRX Open API 일별매매정보는 **전일 자료를 다음 영업일 오전 8시**에 공개합니다.
  따라서 앱이 볼 수 있는 가장 최근 자료는 "전일 정규장 종가"입니다.
- 응답에는 시가총액(MKTCAP)·상장주식수(LIST_SHRS)·소속부(SECT_TP_NM)가 들어 있습니다.
  v1은 이 세 필드를 버렸고, v2는 회전율·시가총액 계산에 사용합니다.
- 종목코드는 숫자 6자리가 아닐 수 있습니다. 실측 응답에 `0030R0`(대신밸류리츠) 같은
  영숫자 코드가 있으므로 6자리 영숫자(0-9, A-Z)를 그대로 다룹니다.
- KRX 자료는 비상업 목적 개인 사용만 허용되며 제3자 제공·재배포가 금지됩니다.
  이 모듈은 원천 데이터를 파일로 저장하거나 배포하지 않습니다.
"""

from __future__ import annotations

import re
import time
from datetime import date, datetime, time as dtime, timedelta
from urllib.parse import quote
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

SEOUL = ZoneInfo("Asia/Seoul")
KRX_PUBLISH_TIME = dtime(8, 0)  # 전일 자료 공개 시각(다음 영업일 08:00)
KRX_BASE_URL = "https://data-dbg.krx.co.kr/svc/apis/sto"
KRX_MARKETS = (("KOSPI", "stk_bydd_trd"), ("KOSDAQ", "ksq_bydd_trd"))
TICKER_PATTERN = re.compile(r"^[0-9A-Z]{6}$")

# 시가총액 구간 (원)
CAP_BANDS = {
    "전체": (0, float("inf")),
    "1,000억 미만": (0, 1_000 * 1e8),
    "1,000억 ~ 5,000억": (1_000 * 1e8, 5_000 * 1e8),
    "5,000억 ~ 2조": (5_000 * 1e8, 20_000 * 1e8),
    "2조 이상": (20_000 * 1e8, float("inf")),
}


class KrxAuthError(RuntimeError):
    """KRX 인증키 미승인·오류. 재시도로 해결되지 않으므로 즉시 화면에 알립니다."""


# ---------------------------------------------------------------------------
# 종목코드 정규화 (영숫자 6자리)
# ---------------------------------------------------------------------------
def normalize_ticker(value) -> str:
    """입력값을 6자리 영숫자 종목코드로 정규화한다. 형식이 아니면 빈 문자열."""
    if value is None:
        return ""
    text = str(value).strip().upper()
    if not text or text in {"NAN", "NONE", "NULL"}:
        return ""
    # 엑셀·CSV에서 숫자로 읽혀 5930.0 처럼 들어온 경우
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".")[0]
    text = re.sub(r"\s+", "", text)
    if text.isdigit() and len(text) < 6:
        text = text.zfill(6)
    return text if TICKER_PATTERN.match(text) else ""


def is_valid_ticker(value) -> bool:
    return bool(normalize_ticker(value))


def normalize_ticker_series(values: pd.Series) -> pd.Series:
    """시리즈 전체를 종목코드 형식으로 맞춘다(형식 위반은 원문 유지)."""
    def _one(raw) -> str:
        code = normalize_ticker(raw)
        if code:
            return code
        text = str(raw).strip()
        return text[:-2] if re.fullmatch(r"\d+\.0+", text) else text

    return values.map(_one)


def ticker_kind(code: str) -> str:
    """코드 형식 분류: 'numeric'(6자리 숫자) 또는 'alnum'(영문 포함 6자리)."""
    code = normalize_ticker(code)
    return "numeric" if code.isdigit() else "alnum"


# ---------------------------------------------------------------------------
# 숫자 파싱·파생 필드
# ---------------------------------------------------------------------------
def _to_num(series: pd.Series) -> pd.Series:
    if series is None:
        return pd.Series(dtype="float64")
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.strip()
        .replace({"": None, "-": None, "nan": None, "None": None, "NaN": None})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def attach_turnover(df: pd.DataFrame) -> pd.DataFrame:
    """시가총액(MKTCAP)과 회전율(거래량/상장주식수)을 붙인다.

    - market_cap: KRX가 준 시가총액(MKTCAP, 원). 없으면 종가×상장주식수로 계산.
    - listed_shares: 상장주식수(LIST_SHRS).
    - turnover_pct: 상장주식수 대비 당일 거래량(%).
    """
    out = df.copy()
    for column in ("market_cap", "listed_shares", "close", "volume"):
        if column not in out.columns:
            out[column] = np.nan
        out[column] = pd.to_numeric(out[column], errors="coerce")

    fallback_cap = out["close"] * out["listed_shares"]
    out["market_cap"] = out["market_cap"].where(out["market_cap"] > 0, fallback_cap)

    shares = out["listed_shares"].replace(0, np.nan)
    out["turnover_pct"] = (out["volume"] / shares * 100).replace([np.inf, -np.inf], np.nan)
    return out


def attach_universe_flags(df: pd.DataFrame) -> pd.DataFrame:
    """리츠·인프라펀드·스팩·우선주·거래정지·관리종목 플래그와 소속부를 붙인다.

    기본 화면은 `is_common`이 True인 종목만 보여 주고, 관심·보유 종목은 플래그와
    무관하게 항상 표시한다.
    """
    out = df.copy()
    if "name" not in out.columns:
        out["name"] = out.get("ticker", pd.Series(dtype=str))
    if "sector" not in out.columns:
        out["sector"] = ""
    if "ticker" not in out.columns:
        out["ticker"] = ""

    name = out["name"].fillna("").astype(str)
    sector = out["sector"].fillna("").astype(str)
    ticker = normalize_ticker_series(out["ticker"].astype(str))
    out["ticker"] = ticker

    for column in ("open", "high", "low", "close", "volume"):
        if column not in out.columns:
            out[column] = np.nan
        out[column] = pd.to_numeric(out[column], errors="coerce")

    out["is_reit"] = name.str.contains("리츠", na=False) | sector.str.contains("부동산", na=False)
    out["is_infra_fund"] = name.str.contains("인프라", na=False) & ~out["is_reit"]
    out["is_spac"] = name.str.contains("스팩", na=False) | name.str.contains("기업인수목적", na=False)
    preferred_name = name.str.contains(r"우(?:B|C|D)?$", regex=True, na=False)
    preferred_code = ticker.str.fullmatch(r"\d{6}").fillna(False) & ~ticker.str.endswith("0")
    out["is_preferred"] = preferred_name | preferred_code
    out["is_suspended"] = (
        (out["volume"].fillna(0) <= 0)
        | ((out["high"].fillna(0) <= 0) & (out["low"].fillna(0) <= 0))
        | ((out["open"].fillna(0) <= 0) & (out["close"].fillna(0) <= 0))
    )
    out["is_managed"] = sector.str.contains("관리", na=False)
    out["is_etf_like"] = name.str.contains(r"ETF|ETN|레버리지|인버스", regex=True, na=False)

    flagged = [
        "is_reit", "is_infra_fund", "is_spac", "is_preferred",
        "is_suspended", "is_managed", "is_etf_like",
    ]
    out["special_flags"] = out[flagged].apply(
        lambda row: ", ".join(
            label
            for label, flag in zip(
                ("리츠", "인프라펀드", "스팩", "우선주", "거래정지", "관리종목", "ETF/ETN"),
                row.values,
            )
            if bool(flag)
        ),
        axis=1,
    )
    out["is_common"] = ~out[flagged].fillna(False).astype(bool).any(axis=1)
    return out


# ---------------------------------------------------------------------------
# KRX 응답 정규화
# ---------------------------------------------------------------------------
KRX_RENAME = {
    "ISU_CD": "ticker", "ISU_NM": "name", "MKT_NM": "raw_market",
    "TDD_CLSPRC": "close", "TDD_OPNPRC": "open",
    "TDD_HGPRC": "high", "TDD_LWPRC": "low",
    "ACC_TRDVOL": "volume", "ACC_TRDVAL": "value", "FLUC_RT": "change_pct",
    "MKTCAP": "market_cap", "LIST_SHRS": "listed_shares", "SECT_TP_NM": "sector",
}

BASE_COLUMNS = [
    "date", "ticker", "name", "market", "sector", "open", "high", "low", "close",
    "volume", "value", "change_pct", "market_cap", "listed_shares", "turnover_pct",
]


def normalize_krx_records(records: list[dict], market: str, day: str) -> pd.DataFrame:
    """KRX Open API `OutBlock_1` 레코드를 분석용 표로 바꾼다.

    v1이 버리던 MKTCAP·LIST_SHRS·SECT_TP_NM을 그대로 살린다.
    """
    if not records:
        return pd.DataFrame(columns=BASE_COLUMNS)
    raw = pd.DataFrame(records).rename(columns=KRX_RENAME)
    if "ticker" not in raw.columns:
        return pd.DataFrame(columns=BASE_COLUMNS)

    out = pd.DataFrame(index=raw.index)
    out["ticker"] = normalize_ticker_series(raw["ticker"].astype(str))
    out["name"] = raw["name"].astype(str).str.strip() if "name" in raw else out["ticker"]
    out["market"] = market
    out["sector"] = raw["sector"].astype(str).str.strip() if "sector" in raw else ""
    for source, target in (
        ("open", "open"), ("high", "high"), ("low", "low"), ("close", "close"),
        ("volume", "volume"), ("value", "value"), ("change_pct", "change_pct"),
        ("market_cap", "market_cap"), ("listed_shares", "listed_shares"),
    ):
        out[target] = _to_num(raw[source]) if source in raw else np.nan
    out["date"] = pd.to_datetime(day, format="%Y%m%d", errors="coerce")
    out = out[out["ticker"] != ""]
    out = attach_turnover(out)
    out = attach_universe_flags(out)
    return out.reset_index(drop=True)


def normalize_upload(upload: pd.DataFrame) -> pd.DataFrame:
    """업로드 CSV/XLSX(한글·영문 헤더)를 분석 표로 바꾼다."""
    aliases = {
        "날짜": "date", "일자": "date", "기준일": "date", "기준일자": "date",
        "date": "date", "일시": "date",
        "종목코드": "ticker", "티커": "ticker", "코드": "ticker", "종목번호": "ticker",
        "ticker": "ticker", "code": "ticker", "단축코드": "ticker",
        "종목명": "name", "name": "name",
        "시장": "market", "market": "market",
        "소속부": "sector", "sector": "sector", "시장구분": "sector",
        "시가": "open", "open": "open", "고가": "high", "high": "high",
        "저가": "low", "low": "low", "종가": "close", "close": "close",
        "현재가": "close",
        "거래량": "volume", "volume": "volume",
        "거래대금": "value", "value": "value",
        "등락률": "change_pct", "change_pct": "change_pct",
        "상장주식수": "listed_shares", "상장주식수(주)": "listed_shares",
        "listed_shares": "listed_shares",
        "시가총액": "market_cap", "시가총액(원)": "market_cap", "market_cap": "market_cap",
    }
    df = upload.rename(
        columns={c: aliases.get(str(c).strip(), str(c).strip().lower()) for c in upload.columns}
    ).copy()
    needed = {"date", "ticker", "open", "high", "low", "close", "volume"}
    if not needed.issubset(df.columns):
        raise ValueError("필수 열은 날짜, 종목코드, 시가, 고가, 저가, 종가, 거래량입니다. 종목명·시장·소속부·상장주식수·시가총액은 선택입니다.")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["ticker"] = normalize_ticker_series(df["ticker"].astype(str))
    if "market" not in df:
        df["market"] = "업로드"
    if "name" not in df:
        df["name"] = df["ticker"]
    else:
        df["name"] = df["name"].fillna(df["ticker"]).astype(str)
    for column in ("open", "high", "low", "close", "volume", "value", "change_pct",
                   "market_cap", "listed_shares"):
        df[column] = _to_num(df[column]) if column in df else np.nan
    if df["value"].isna().all():
        df["value"] = df["close"] * df["volume"]

    df = df.dropna(subset=["date", "close", "volume"]).sort_values(["ticker", "date"])
    if df["change_pct"].isna().all():
        # 등락률 열이 없으면 종목별 전일 종가 대비로 계산한다
        df["change_pct"] = df.groupby("ticker")["close"].pct_change() * 100
    df = attach_turnover(df)
    df = attach_universe_flags(df)
    return df.reset_index(drop=True)


def normalize_investor_upload(upload: pd.DataFrame) -> pd.DataFrame:
    """선택 업로드: 종목별 기관·외국인 순매수 자료(공식 API 미제공 항목의 수동 보완)."""
    aliases = {
        "날짜": "date", "일자": "date", "기준일자": "date", "date": "date",
        "종목코드": "ticker", "단축코드": "ticker", "티커": "ticker", "ticker": "ticker",
        "기관순매수": "institution_net", "기관계순매수": "institution_net", "기관합계순매수": "institution_net",
        "외국인순매수": "foreign_net", "외국인순매수량": "foreign_net",
        "외국인합계순매수": "foreign_net", "외국인계순매수": "foreign_net",
    }
    frame = upload.rename(
        columns={c: aliases.get(str(c).strip().replace(" ", ""), str(c).strip().lower()) for c in upload.columns}
    ).copy()
    if "ticker" not in frame or not ({"institution_net", "foreign_net"} & set(frame.columns)):
        raise ValueError("필수 열은 종목코드와 기관순매수 또는 외국인순매수입니다. 날짜 열은 선택입니다.")
    frame["ticker"] = normalize_ticker_series(frame["ticker"].astype(str))
    for column in ("institution_net", "foreign_net"):
        if column in frame:
            frame[column] = _to_num(frame[column])
    if "date" in frame:
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    return frame


# ---------------------------------------------------------------------------
# 기준일·공개 시각
# ---------------------------------------------------------------------------
def _prev_weekday(day: date) -> date:
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def latest_available_session(now: datetime | None = None) -> date:
    """지금 시점에 KRX Open API로 받을 수 있는 가장 최근 거래일(영업일 기준).

    KRX는 각 거래일 자료를 **다음 영업일 08:00**에 공개한다. 따라서
    `공개시각(session) <= now`를 만족하는 가장 최근 영업일이 실제 조회 가능한 날이다.
    예) 금요일 08:00 이전 → 수요일, 금요일 08:00 이후 → 목요일,
        토요일(금요일 자료는 월요일 08:00 공개) → 목요일.
    공휴일은 고려하지 않으므로 실제 조회는 응답이 빈 날을 건너뛰며 처리한다.
    """
    now = now or datetime.now(SEOUL)
    if now.tzinfo is None:
        now = now.replace(tzinfo=SEOUL)
    else:
        now = now.astimezone(SEOUL)
    session = _prev_weekday(now.date() - timedelta(days=1))
    if krx_publish_datetime(session) > now:
        session = _prev_weekday(session - timedelta(days=1))
    return session


def krx_publish_datetime(session_date: date | datetime) -> datetime:
    """해당 거래일 자료가 공개되는 시각(다음 영업일 08:00, 주말만 보정)."""
    day = session_date.date() if isinstance(session_date, datetime) else session_date
    nxt = day + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return datetime.combine(nxt, KRX_PUBLISH_TIME, tzinfo=SEOUL)


WEEKDAYS_KO = "월화수목금토일"


def basis_badge(session_date, market_label: str = "KOSPI·KOSDAQ") -> str:
    """'기준일 2026-11-20(금) 정규장 종가 · 거래소 공개 2026-11-23(월) 08:00' 문구."""
    day = pd.Timestamp(session_date).date()
    published = krx_publish_datetime(day)
    return (
        f"기준일 {day:%Y-%m-%d}({WEEKDAYS_KO[day.weekday()]}) 정규장 종가 · "
        f"{market_label} · 거래소 공개 {published:%Y-%m-%d}({WEEKDAYS_KO[published.weekday()]}) {published:%H:%M}"
    )


# ---------------------------------------------------------------------------
# 수집
# ---------------------------------------------------------------------------
def fetch_krx_day(market: str, api_id: str, day_str: str, api_key: str,
                  session: requests.Session | None = None) -> pd.DataFrame:
    """하루치 한 시장 자료를 받는다. 인증 오류는 KrxAuthError로 구분한다."""
    url = f"{KRX_BASE_URL}/{api_id}"
    getter = session.get if session is not None else requests.get
    try:
        response = getter(
            url, params={"basDd": day_str}, headers={"AUTH_KEY": api_key}, timeout=20
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"통신 오류: {exc}") from exc

    if response.status_code in {401, 403}:
        raise KrxAuthError("KRX API 인증키가 유효하지 않거나 해당 API 사용 승인이 완료되지 않았습니다.")
    try:
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"HTTP {response.status_code}: {exc}") from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError("응답이 JSON이 아닙니다(점검 페이지일 수 있음).") from exc

    resp_code = str(payload.get("respCode") or "")
    if resp_code and resp_code not in {"0", "200"}:
        message = str(payload.get("respMsg") or "KRX API 응답 오류")
        if resp_code in {"401", "403"}:
            raise KrxAuthError(message)
        raise RuntimeError(message)

    return normalize_krx_records(payload.get("OutBlock_1", []), market, day_str)


def fetch_krx_history(
    days: int,
    api_key: str,
    now: datetime | None = None,
    pause: float = 0.08,
) -> tuple[pd.DataFrame, dict]:
    """최근 `days` 거래일의 KOSPI·KOSDAQ 일별매매정보를 모은다.

    반환: (데이터프레임, 메타정보)
    메타정보에는 실제 기준일, 공개 시각, 실패한 시장·날짜 목록이 담긴다.
    실패를 조용히 삼키지 않고 meta['failures']에 남겨 화면에서 '불완전' 표시에 쓴다.
    """
    if not str(api_key or "").strip():
        raise KrxAuthError("KRX Open API 인증키가 없습니다.")

    now = now or datetime.now(SEOUL)
    # 공개 시각을 앞질러 시작해도 빈 응답으로 건너뛰므로, 전 영업일부터 넉넉히 조회한다.
    # (휴장일·공개 지연이 있어도 실제 데이터가 있는 날까지 거슬러 올라간다.)
    cursor = _prev_weekday(now.date() - timedelta(days=1))
    rows: list[pd.DataFrame] = []
    failures: list[str] = []
    fetched_sessions = 0
    calendar_days = 0
    latest_day: date | None = None
    markets_seen: set[str] = set()

    while fetched_sessions < days and calendar_days < 150:
        if cursor.weekday() < 5:
            day_str = cursor.strftime("%Y%m%d")
            got_data = False
            for market, api_id in KRX_MARKETS:
                try:
                    frame = fetch_krx_day(market, api_id, day_str, str(api_key))
                except KrxAuthError:
                    raise
                except Exception as exc:  # 시장별 실패는 기록하고 다음 시장으로
                    failures.append(f"{cursor:%Y-%m-%d} {market}: {exc}")
                    continue
                if not frame.empty:
                    rows.append(frame)
                    markets_seen.add(market)
                    got_data = True
            if got_data:
                fetched_sessions += 1
                if latest_day is None:
                    latest_day = cursor
        cursor -= timedelta(days=1)
        calendar_days += 1
        if pause:
            time.sleep(pause)

    if not rows:
        detail = failures[-3:] if failures else ["응답이 비어 있습니다."]
        raise RuntimeError(
            "시장 데이터를 가져오지 못했습니다. 인증키 승인 상태와 네트워크를 확인하거나 "
            f"CSV 업로드를 이용해 주세요. (실패 사유: {' / '.join(detail)})"
        )

    data = pd.concat(rows, ignore_index=True)
    data = data.drop_duplicates(["date", "ticker", "market"])
    if latest_day is None:
        latest_day = pd.Timestamp(data["date"].max()).date()

    published = krx_publish_datetime(latest_day)
    meta = {
        "latest_day": latest_day.isoformat(),
        "latest_day_badge": basis_badge(latest_day),
        "published_at": published.strftime("%Y-%m-%d %H:%M"),
        "sessions": fetched_sessions,
        "markets": sorted(markets_seen),
        "failures": failures,
        "partial": bool(failures),
        "requested_at": now.strftime("%Y-%m-%d %H:%M"),
    }
    return data, meta


# ---------------------------------------------------------------------------
# 지표·점수
# ---------------------------------------------------------------------------
def add_signals(
    df: pd.DataFrame,
    volume_multiple: float,
    min_value: int,
    turnover_threshold: float = 3.0,
) -> pd.DataFrame:
    """거래량·거래대금·회전율·가격 흐름 지표와 설명 가능한 점수를 계산한다."""
    out = df.sort_values(["ticker", "date"]).copy()
    grouped = out.groupby("ticker", sort=False)

    out["avg_volume_20"] = grouped["volume"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).mean()
    )
    out["volume_ratio"] = out["volume"] / out["avg_volume_20"].replace(0, np.nan)
    out["avg_value_20"] = grouped["value"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).mean()
    )
    out["value_ratio_20"] = out["value"] / out["avg_value_20"].replace(0, np.nan)
    out["avg_turnover_20"] = grouped["turnover_pct"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).mean()
    )
    out["turnover_ratio"] = out["turnover_pct"] / out["avg_turnover_20"].replace(0, np.nan)

    out["ret_5d"] = grouped["close"].pct_change(5) * 100
    out["ret_20d"] = grouped["close"].pct_change(20) * 100
    out["ma_5"] = grouped["close"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    out["ma_20"] = grouped["close"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    out["high_20"] = grouped["high"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).max())
    out["position_vs_high20"] = (out["close"] / out["high_20"].replace(0, np.nan) - 1) * 100
    out["close_position"] = (out["close"] - out["low"]) / (out["high"] - out["low"]).replace(0, np.nan)

    price_direction = grouped["close"].diff().fillna(0).apply(np.sign)
    out["obv"] = (price_direction * out["volume"]).groupby(out["ticker"]).cumsum()
    out["obv_change_5"] = grouped["obv"].diff(5)

    out["vol_signal"] = out["volume_ratio"] >= volume_multiple
    out["value_signal"] = out["value"] >= min_value
    out["turnover_signal"] = out["turnover_pct"] >= turnover_threshold
    out["turnover_spike"] = out["turnover_ratio"] >= 2.0
    out["value_spike"] = out["value_ratio_20"] >= 2.0
    out["close_firm"] = out["close"] >= out["open"]

    # 항목별 기여도를 그대로 보여 주는 참고 점수(0~5). 5일 수익률 조건은 뺐다
    # (하락 후 조용한 매집 후보를 배제하던 v1의 문제).
    out["score_volume"] = np.where(out["vol_signal"].fillna(False), 2, 0)
    out["score_value"] = np.where(out["value_signal"].fillna(False), 1, 0)
    out["score_turnover"] = np.where(out["turnover_signal"].fillna(False), 1, 0)
    out["score_close"] = np.where(out["close_firm"].fillna(False), 1, 0)
    out["score"] = (
        out["score_volume"] + out["score_value"] + out["score_turnover"] + out["score_close"]
    )
    out["signal"] = out["vol_signal"].fillna(False) & out["value_signal"].fillna(False)

    # 전일 종가 기준 보유종목 점검용 플래그(매도 신호가 아니라 점검 항목 수)
    out["below_ma5"] = out["close"] < out["ma_5"]
    out["weak_close_spike"] = (out["volume_ratio"] >= 1.5) & (out["close"] < out["open"])
    out["weak_close_range"] = out["close_position"] <= 0.30
    out["obv_falling_5d"] = out["obv_change_5"] < 0
    review_cols = ["below_ma5", "weak_close_spike", "weak_close_range", "obv_falling_5d"]
    out["review_count"] = out[review_cols].fillna(False).astype(int).sum(axis=1)
    out["review_level"] = np.select(
        [out["review_count"] >= 2, out["review_count"] == 1],
        ["점검 항목 2개 이상", "점검 항목 1개"],
        default="점검 항목 없음",
    )
    return out


def score_breakdown(row: pd.Series) -> pd.DataFrame:
    """한 종목의 점수 구성을 항목별로 돌려준다(화면 표시용)."""
    def flag(value) -> bool:
        return bool(value) if value is not None and not pd.isna(value) else False

    return pd.DataFrame(
        [
            {"항목": "거래량 급증", "조건": "20일 평균 대비 2배 이상(설정값)",
             "배점": 2, "획득": int(row.get("score_volume", 0) or 0)},
            {"항목": "거래대금 기준", "조건": "최소 거래대금 이상",
             "배점": 1, "획득": int(row.get("score_value", 0) or 0)},
            {"항목": "회전율 기준", "조건": "상장주식수 대비 거래량 기준 이상",
             "배점": 1, "획득": int(row.get("score_turnover", 0) or 0)},
            {"항목": "종가 강세", "조건": "종가 ≥ 시가",
             "배점": 1, "획득": int(row.get("score_close", 0) or 0)},
        ]
    ).assign(**{"충족": lambda d: d["획득"] > 0})


def describe_signal(row: pd.Series) -> str:
    """'왜 눈에 띄는지' 한 줄 설명."""
    parts: list[str] = []
    ratio = row.get("volume_ratio")
    if pd.notna(ratio) and ratio >= 1.0:
        parts.append(f"거래량 {ratio:.1f}배")
    turnover = row.get("turnover_pct")
    if pd.notna(turnover):
        parts.append(f"회전율 {turnover:.1f}%")
    if not parts:
        value = row.get("value")
        if pd.notna(value) and value > 0:
            parts.append(f"거래대금 {value / 1e8:,.0f}억")
    position = row.get("close_position")
    if pd.notna(position) and position >= 0.7:
        parts.append("고가 부근 마감")
    if not parts:
        return "뚜렷한 이상 징후 없음"
    return " · ".join(parts)


# ---------------------------------------------------------------------------
# 필터·정렬·링크
# ---------------------------------------------------------------------------
def apply_view_filters(
    df: pd.DataFrame,
    *,
    price_band: str = "전체",
    max_price: float = 30_000,
    low_price: float = 10_000,
    cap_band: str = "전체",
    sectors: list[str] | None = None,
    query: str = "",
    always_keep: pd.Series | None = None,
) -> pd.DataFrame:
    """가격 구간·시가총액 구간·소속부·검색어 필터. 관심·보유 종목은 항상 남긴다."""
    if df.empty:
        return df
    keep = df.get("is_watch", pd.Series(False, index=df.index)).fillna(False).astype(bool)
    if always_keep is not None:
        keep = keep | always_keep.reindex(df.index).fillna(False).astype(bool)

    mask = pd.Series(True, index=df.index)
    if price_band == "1만 원 이하":
        mask &= df["close"] <= low_price
    elif price_band == "1만~3만 원":
        mask &= (df["close"] > low_price) & (df["close"] <= max_price)
    elif price_band == "관심 종목":
        mask &= keep
    else:
        mask &= df["close"] <= max_price

    low_cap, high_cap = CAP_BANDS.get(cap_band, CAP_BANDS["전체"])
    if cap_band != "전체":
        cap = pd.to_numeric(df.get("market_cap"), errors="coerce")
        mask &= (cap >= low_cap) & (cap < high_cap)

    if sectors:
        mask &= df.get("sector", pd.Series("", index=df.index)).fillna("").isin(sectors)

    if query:
        text = str(query).strip().upper()
        name_hit = df.get("name", pd.Series("", index=df.index)).fillna("").astype(str).str.contains(text, case=False, na=False)
        code_hit = df["ticker"].astype(str).str.upper().str.contains(text, na=False)
        mask &= name_hit | code_hit

    return df[mask | keep].copy()


def naver_finance_url(code: str) -> str:
    return f"https://finance.naver.com/item/main.naver?code={normalize_ticker(code) or code}"


def dart_search_url(name: str) -> str:
    return "https://dart.fss.or.kr/dsab007/main.do?option=corp&textCrpNm=" + quote(str(name or ""))


def krx_investor_url() -> str:
    """KRX 정보데이터시스템 투자자별 거래실적(수동 조회·CSV 내려받기용 고정 화면)."""
    return "https://data.krx.co.kr/contents/MDC/MDI/mdiLoader/index.cmd?menuId=MDC0201030108"


def krx_disclosure_url() -> str:
    return "https://kind.krx.co.kr/disclosure/todaydisclosure.do"


def fmt_int(value) -> str:
    try:
        if value is None or pd.isna(value):
            return "-"
        return f"{int(float(value)):,}"
    except (ValueError, TypeError):
        return "-"


def fmt_eok(value) -> str:
    """원 → 억 원 표기."""
    try:
        if value is None or pd.isna(value):
            return "-"
        return f"{float(value) / 1e8:,.0f}"
    except (ValueError, TypeError):
        return "-"
