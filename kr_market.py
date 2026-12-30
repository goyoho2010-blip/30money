"""한국 대표 종목 무료 공개 데이터 보완 (Yahoo Finance / yfinance, API 키 불필요).

KRX Open API 인증키(`KRX_API_KEY`)나 업로드 파일이 없을 때도 **한국 Top 5**를 볼 수 있도록,
대표 한국 유동성 종목(코스피 `.KS` + 코스닥 `.KQ` 약 50종목)과 `watchlist.json`에 등록된
6자리 숫자 종목코드의 최근 약 60거래일 일봉을 Yahoo Finance 무료 공개 데이터로 받는다.

- KRX 공식 데이터가 **아니다**. 공식 KRX 데이터와 혼동하지 않도록 화면에 출처를 항상 표시한다.
- 수급·추세 지표 산식은 미국 모듈(`us_market.add_us_signals`)과 같은 함수를 그대로 쓴다
  (거래량 급증 2점·거래대금 기준 1점·20일 신고가 근접 1점·종가 강세 1점, 20일선 추세·과열 감점은
  `recommend.attach_recommend_fields`). 다만 Yahoo 일봉에는 상장주식수가 없어 회전율은 계산하지 않는다.
- 한국 정규장(15:30 KST)이 아직 진행 중이면 마감되지 않은 당일 봉을 잘라 직전 마감일까지만 사용한다.
- 실패한 종목은 meta['failures']에 남겨 화면에서 '불완전'으로 표시한다(조용히 삼키지 않음).

자료 출처: Yahoo Finance 무료 공개 일봉(yfinance). 공식 거래소 데이터가 아니며 지연·오류가 있을 수 있다.
"""

from __future__ import annotations

import re
import warnings
from datetime import date, datetime, timedelta
from typing import Callable, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import us_market

SEOUL = ZoneInfo("Asia/Seoul")
KR_CLOSE_HOUR = 15
KR_CLOSE_MINUTE = 35  # 한국 정규장 15:30 마감 + 데이터 반영 여유 5분
WEEKDAYS_KO = "월화수목금토일"

KR_YAHOO_PATTERN = re.compile(r"^(\d{6})\.(KS|KQ)$")
KR_CODE_PATTERN = re.compile(r"^\d{6}$")

# 기본 유니버스: (야후 티커, 6자리 종목코드, 종목명, 시장, 섹터) — 코스피 34 + 코스닥 16 = 50종목
UNIVERSE: list[tuple[str, str, str, str, str]] = [
    # 반도체·전자 (코스피)
    ("005930.KS", "005930", "삼성전자", "KOSPI", "반도체"),
    ("000660.KS", "000660", "SK하이닉스", "KOSPI", "반도체"),
    ("066570.KS", "066570", "LG전자", "KOSPI", "전자"),
    ("011070.KS", "011070", "LG이노텍", "KOSPI", "전자부품"),
    # 2차전지·화학 (코스피)
    ("373220.KS", "373220", "LG에너지솔루션", "KOSPI", "2차전지"),
    ("006400.KS", "006400", "삼성SDI", "KOSPI", "2차전지"),
    ("051910.KS", "051910", "LG화학", "KOSPI", "2차전지"),
    ("003670.KS", "003670", "포스코퓨처엠", "KOSPI", "2차전지"),
    # 바이오 (코스피)
    ("207940.KS", "207940", "삼성바이오로직스", "KOSPI", "바이오"),
    ("068270.KS", "068270", "셀트리온", "KOSPI", "바이오"),
    # 자동차 (코스피)
    ("005380.KS", "005380", "현대차", "KOSPI", "자동차"),
    ("000270.KS", "000270", "기아", "KOSPI", "자동차"),
    ("012330.KS", "012330", "현대모비스", "KOSPI", "자동차"),
    # 플랫폼·게임 (코스피)
    ("035420.KS", "035420", "NAVER", "KOSPI", "플랫폼"),
    ("035720.KS", "035720", "카카오", "KOSPI", "플랫폼"),
    ("259960.KS", "259960", "크래프톤", "KOSPI", "게임"),
    # 금융 (코스피)
    ("105560.KS", "105560", "KB금융", "KOSPI", "금융"),
    ("055550.KS", "055550", "신한지주", "KOSPI", "금융"),
    ("086790.KS", "086790", "하나금융지주", "KOSPI", "금융"),
    # 조선·방산·원전 (코스피)
    ("009540.KS", "009540", "HD한국조선해양", "KOSPI", "조선"),
    ("042660.KS", "042660", "한화오션", "KOSPI", "조선"),
    ("012450.KS", "012450", "한화에어로스페이스", "KOSPI", "방산"),
    ("047810.KS", "047810", "한국항공우주", "KOSPI", "방산"),
    ("064350.KS", "064350", "현대로템", "KOSPI", "방산"),
    ("034020.KS", "034020", "두산에너빌리티", "KOSPI", "원전·에너지"),
    # 소재·에너지·운송·지주 (코스피)
    ("005490.KS", "005490", "POSCO홀딩스", "KOSPI", "철강"),
    ("010130.KS", "010130", "고려아연", "KOSPI", "비철금속"),
    ("096770.KS", "096770", "SK이노베이션", "KOSPI", "에너지"),
    ("010950.KS", "010950", "S-Oil", "KOSPI", "에너지"),
    ("015760.KS", "015760", "한국전력", "KOSPI", "유틸리티"),
    ("011200.KS", "011200", "HMM", "KOSPI", "해운"),
    ("028260.KS", "028260", "삼성물산", "KOSPI", "지주·건설"),
    ("017670.KS", "017670", "SK텔레콤", "KOSPI", "통신"),
    ("033780.KS", "033780", "KT&G", "KOSPI", "소비재"),
    # 코스닥 — 2차전지·바이오
    ("247540.KQ", "247540", "에코프로비엠", "KOSDAQ", "2차전지"),
    ("086520.KQ", "086520", "에코프로", "KOSDAQ", "2차전지"),
    ("196170.KQ", "196170", "알테오젠", "KOSDAQ", "바이오"),
    ("028300.KQ", "028300", "HLB", "KOSDAQ", "바이오"),
    ("214450.KQ", "214450", "파마리서치", "KOSDAQ", "바이오"),
    # 코스닥 — 엔터·게임·소프트웨어
    ("352820.KQ", "352820", "하이브", "KOSDAQ", "엔터"),
    ("041510.KQ", "041510", "에스엠", "KOSDAQ", "엔터"),
    ("035900.KQ", "035900", "JYP Ent.", "KOSDAQ", "엔터"),
    ("122870.KQ", "122870", "와이지엔터테인먼트", "KOSDAQ", "엔터"),
    ("263750.KQ", "263750", "펄어비스", "KOSDAQ", "게임"),
    ("293490.KQ", "293490", "카카오게임즈", "KOSDAQ", "게임"),
    ("030520.KQ", "030520", "한글과컴퓨터", "KOSDAQ", "소프트웨어"),
    # 코스닥 — 반도체 장비·부품
    ("357780.KQ", "357780", "솔브레인", "KOSDAQ", "반도체"),
    ("058470.KQ", "058470", "리노공업", "KOSDAQ", "반도체"),
    ("403870.KQ", "403870", "HPSP", "KOSDAQ", "반도체"),
    ("042700.KQ", "042700", "한미반도체", "KOSDAQ", "반도체"),
]

UNIVERSE_COLUMNS = ["yahoo", "ticker", "name", "market", "sector"]
KR_COLUMNS = ["date", "ticker", "yahoo", "open", "high", "low", "close", "adj_close", "volume"]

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
# 종목코드·유니버스
# ---------------------------------------------------------------------------
def normalize_kr_code(value) -> str:
    """6자리 숫자 종목코드로 정규화한다. 숫자 6자리가 아니면 빈 문자열."""
    if value is None:
        return ""
    text = str(value).strip().upper()
    if not text or text in {"NAN", "NONE", "NULL"}:
        return ""
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".")[0]
    text = re.sub(r"\s+", "", text)
    if text.isdigit() and len(text) < 6:
        text = text.zfill(6)
    return text if KR_CODE_PATTERN.match(text) else ""


def normalize_yahoo_kr_ticker(value) -> str:
    """'005930.ks' → '005930.KS'. 형식이 아니면 빈 문자열."""
    if value is None:
        return ""
    text = str(value).strip().upper().replace(" ", "")
    match = KR_YAHOO_PATTERN.match(text)
    return f"{match.group(1)}.{match.group(2)}" if match else ""


def watchlist_codes(watchlist: dict | None) -> list[str]:
    """관심 종목(watchlist.json)에서 6자리 숫자 종목코드만 뽑는다(영숫자 코드 제외)."""
    if not watchlist:
        return []
    out: list[str] = []
    for key in watchlist:
        code = normalize_kr_code(key)
        if code and code not in out:
            out.append(code)
    return out


def build_universe(codes: Sequence[str] | None = None) -> pd.DataFrame:
    """기본 대표 50종목 + 관심 종목 숫자 코드(코스피 .KS·코스닥 .KQ 둘 다 시도)."""
    base = pd.DataFrame(UNIVERSE, columns=UNIVERSE_COLUMNS)
    known = set(base["ticker"])
    extras: list[dict] = []
    for raw in codes or []:
        code = normalize_kr_code(raw)
        if not code or code in known or any(e["ticker"] == code for e in extras):
            continue
        for suffix in ("KS", "KQ"):
            extras.append(
                {
                    "yahoo": f"{code}.{suffix}",
                    "ticker": code,
                    "name": code,
                    "market": "사용자 추가",
                    "sector": "사용자 추가",
                }
            )
    if extras:
        base = pd.concat([base, pd.DataFrame(extras, columns=UNIVERSE_COLUMNS)], ignore_index=True)
    return base.reset_index(drop=True)


def base_universe_size() -> int:
    return len(UNIVERSE)


def naver_finance_url(code: str) -> str:
    return f"https://finance.naver.com/item/main.naver?code={normalize_kr_code(code) or code}"


# ---------------------------------------------------------------------------
# 기준일(한국 정규장 종가)
# ---------------------------------------------------------------------------
def _to_seoul(now: datetime | None) -> datetime:
    current = now or datetime.now(SEOUL)
    if current.tzinfo is None:
        current = current.replace(tzinfo=SEOUL)
    return current.astimezone(SEOUL)


def kr_latest_completed_session(now: datetime | None = None) -> date:
    """지금 시점에 '정규장 종가'가 확정된 가장 최근 한국 거래일(주말만 보정).

    한국 정규장 마감은 15:30 KST. 15:35 KST 이전이면 당일 봉은 아직 진행 중(또는 미개장)이므로
    직전 평일을 쓴다. 공휴일은 고려하지 않지만, 그 날 데이터가 없으면 실제 마지막 봉이
    자연스럽게 기준일이 된다.
    """
    now_kr = _to_seoul(now)
    day = now_kr.date()
    minutes = now_kr.hour * 60 + now_kr.minute
    if minutes < KR_CLOSE_HOUR * 60 + KR_CLOSE_MINUTE:
        day -= timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def kr_yahoo_basis_badge(
    session_date,
    base_count: int | None = None,
    custom_count: int = 0,
) -> str:
    """'기준일 2026-12-29(화) 한국 정규장 종가 · Yahoo Finance 무료 공개 데이터 · 대표 50종목 스캔 · 공식 KRX 아님'."""
    day = pd.Timestamp(session_date).date()
    base_count = base_universe_size() if base_count is None else int(base_count)
    extra = f" + 관심 {int(custom_count)}종목" if custom_count else ""
    return (
        f"기준일 {day:%Y-%m-%d}({WEEKDAYS_KO[day.weekday()]}) 한국 정규장 종가 · "
        f"Yahoo Finance 무료 공개 데이터 · 대표 {base_count}종목{extra} 스캔 · 공식 KRX 아님"
    )


# ---------------------------------------------------------------------------
# yfinance 응답 정규화
# ---------------------------------------------------------------------------
def _melt_sub(sub: pd.DataFrame, code: str, yahoo: str) -> pd.DataFrame:
    """티커 하나의 yfinance 일봉 표를 긴 형식으로 바꾼다."""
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
    frame["ticker"] = code
    frame["yahoo"] = yahoo
    frame = frame.dropna(subset=["close", "volume"])
    frame = frame[frame["volume"] > 0]
    frame = frame.drop_duplicates("date", keep="last").sort_values("date")
    return frame[KR_COLUMNS].reset_index(drop=True)


def extract_kr_history(
    raw: pd.DataFrame | None,
    yahoo_tickers: Sequence[str],
) -> tuple[pd.DataFrame, list[str]]:
    """yfinance `yf.download(..., group_by='ticker')` 결과를 긴 형식으로 바꾼다.

    반환: (긴 형식 DataFrame, 데이터를 얻지 못한 야후 티커 목록)
    - 다중 티커 응답은 열이 MultiIndex(티커, 항목)다.
    - 단일 티커 응답이 평평한 열(Open/High/...)로 오는 버전도 함께 지원한다.
    """
    wanted = [normalize_yahoo_kr_ticker(t) for t in yahoo_tickers]
    wanted = [t for t in dict.fromkeys(wanted) if t]
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=KR_COLUMNS), list(wanted)

    frames: list[pd.DataFrame] = []
    failed: list[str] = []

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = [str(x).upper() for x in raw.columns.get_level_values(0)]
        level1 = [str(x).upper() for x in raw.columns.get_level_values(1)]
        field_names = {"OPEN", "HIGH", "LOW", "CLOSE", "ADJ CLOSE", "ADJ_CLOSE", "VOLUME"}
        ticker_level = 0 if (set(level0) - field_names) else 1
        lookup = {
            str(code).upper(): code
            for code in raw.columns.get_level_values(ticker_level).unique()
        }
        for yahoo in wanted:
            original = lookup.get(yahoo)
            if original is None:
                failed.append(yahoo)
                continue
            try:
                sub = raw.xs(original, axis=1, level=ticker_level)
            except (KeyError, ValueError):
                failed.append(yahoo)
                continue
            if isinstance(sub, pd.Series):
                sub = sub.to_frame().T
            code = yahoo.split(".")[0]
            melted = _melt_sub(sub, code, yahoo)
            if melted.empty:
                failed.append(yahoo)
            else:
                frames.append(melted)
    else:
        if len(wanted) == 1:
            code = wanted[0].split(".")[0]
            melted = _melt_sub(raw, code, wanted[0])
            if melted.empty:
                failed.append(wanted[0])
            else:
                frames.append(melted)
        else:
            failed = list(wanted)

    if not frames:
        return pd.DataFrame(columns=KR_COLUMNS), failed
    long = pd.concat(frames, ignore_index=True)
    return long[KR_COLUMNS].reset_index(drop=True), failed


# ---------------------------------------------------------------------------
# 수집 (yfinance)
# ---------------------------------------------------------------------------
def _default_downloader(tickers: Sequence[str], start: str, end: str) -> pd.DataFrame:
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


def _select_primary(listing: pd.DataFrame) -> pd.DataFrame:
    """관심 종목은 .KS·.KQ 둘 다 조회하므로, 종목코드마다 데이터가 있는 쪽 하나만 남긴다.

    더 최근 날짜까지 데이터가 있는 쪽을 고르고, 같으면 코스피(.KS)를 우선한다.
    """
    if listing.empty:
        return listing
    score = listing.groupby(["ticker", "yahoo"], as_index=False)["date"].max()
    score["_pri"] = np.where(score["yahoo"].str.endswith(".KS"), 0, 1)
    score = score.sort_values(["ticker", "date", "_pri"], ascending=[True, False, True])
    chosen = score.drop_duplicates("ticker")[["ticker", "yahoo"]]
    return listing.merge(chosen, on=["ticker", "yahoo"], how="inner")


def fetch_kr_history(
    codes: Sequence[str] | None = None,
    calendar_days: int = 120,
    now: datetime | None = None,
    downloader: Callable[[Sequence[str], str, str], pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """한국 대표 종목·관심 종목 일봉을 yfinance로 무료 수집한다(API 키 불필요).

    - 기본 유니버스(50종목) + 관심 종목 6자리 숫자 코드를 한 번에 배치 조회하고,
      빠지거나 비어 있는 티커는 단건으로 한 번 더 시도한다.
    - 끝내 데이터를 얻지 못한 종목코드는 meta['failures']에 남긴다(화면에서 '불완전' 경고).
    - 한국 정규장이 진행 중이면 아직 마감되지 않은 당일 봉을 잘라낸다(meta['trimmed_intraday']).
    - 하나도 얻지 못하면 RuntimeError(실패 사유 포함).
    """
    universe = build_universe(codes)
    wanted = [normalize_yahoo_kr_ticker(t) for t in universe["yahoo"].tolist()]
    wanted = [t for t in dict.fromkeys(wanted) if t]
    if not wanted:
        raise RuntimeError("조회할 한국 종목이 없습니다.")

    now_kr = _to_seoul(now)
    today_kr = now_kr.date()
    start = (today_kr - timedelta(days=calendar_days)).isoformat()
    end = (today_kr + timedelta(days=1)).isoformat()
    download = downloader or _default_downloader

    frames: list[pd.DataFrame] = []
    yahoo_failures: list[str] = []
    batch_error: str | None = None

    batch_raw = None
    try:
        batch_raw = download(wanted, start, end)
    except Exception as exc:  # 배치 실패 → 티커별 단건 재조회로 넘어간다
        batch_error = f"배치 조회 실패({type(exc).__name__}: {exc})"

    retry: list[str] = list(wanted)
    if batch_raw is not None and len(batch_raw) > 0:
        long, missing = extract_kr_history(batch_raw, wanted)
        if not long.empty:
            frames.append(long)
        retry = missing

    for yahoo in retry:
        try:
            single = download([yahoo], start, end)
        except Exception as exc:
            yahoo_failures.append(f"{yahoo}: 단건 재조회 실패({type(exc).__name__})")
            continue
        if single is None or len(single) == 0:
            yahoo_failures.append(f"{yahoo}: 데이터 없음")
            continue
        one_long, _ = extract_kr_history(single, [yahoo])
        if one_long.empty:
            yahoo_failures.append(f"{yahoo}: 데이터 없음")
        else:
            frames.append(one_long)

    if not frames:
        if yahoo_failures:
            detail = yahoo_failures[-3:]
        elif batch_error:
            detail = [batch_error]
        else:
            detail = ["응답이 비어 있습니다."]
        raise RuntimeError(
            "한국 대표 종목 데이터를 가져오지 못했습니다. 네트워크나 Yahoo Finance 응답 상태를 확인해 주세요. "
            f"(실패 사유: {' / '.join(detail)})"
        )

    data = pd.concat(frames, ignore_index=True)
    data = data.drop_duplicates(["date", "ticker", "yahoo"], keep="last")

    cutoff = kr_latest_completed_session(now_kr)
    before_rows = len(data)
    data = data[data["date"].dt.date <= cutoff].reset_index(drop=True)
    trimmed = len(data) < before_rows
    if data.empty:
        raise RuntimeError(
            f"기준일({cutoff:%Y-%m-%d}) 이전의 한국 일봉이 없습니다. "
            f"(실패 사유: {' / '.join(yahoo_failures[-3:]) if yahoo_failures else '응답이 비어 있습니다.'})"
        )

    data = _select_primary(data)
    data = data.sort_values(["ticker", "date"]).reset_index(drop=True)

    # 종목명·시장·섹터는 유니버스 기준(관심 종목은 종목명을 앱에서 watchlist로 덮어쓴다)
    meta_map = universe.drop_duplicates("ticker").set_index("ticker")[["name", "market", "sector"]]
    data = data.merge(meta_map, left_on="ticker", right_index=True, how="left")
    data["name"] = data["name"].fillna(data["ticker"])
    data["market"] = data["market"].fillna("")
    data["sector"] = data["sector"].fillna("")

    ordered_cols = [
        "date", "ticker", "name", "market", "sector",
        "open", "high", "low", "close", "adj_close", "volume", "yahoo",
    ]
    data = data[ordered_cols].reset_index(drop=True)

    all_codes = [normalize_kr_code(c) for c in universe["ticker"].tolist()]
    requested_codes = list(dict.fromkeys(c for c in all_codes if c))
    ok_codes = set(data["ticker"].unique())
    failures = [f"{code}: 데이터 없음(야후 티커 확인 필요)" for code in requested_codes if code not in ok_codes]
    for item in yahoo_failures:
        yahoo = item.split(":")[0]
        code = yahoo.split(".")[0]
        if code not in ok_codes and not any(f.startswith(f"{code}:") for f in failures):
            failures.append(item)

    latest_day = data["date"].max().date()
    base_count = base_universe_size()
    custom_count = len([c for c in requested_codes if c not in set(UNIVERSE_TICKERS)])

    meta = {
        "latest_day": latest_day.isoformat(),
        "latest_day_badge": kr_yahoo_basis_badge(latest_day, base_count, custom_count),
        "sessions": int(data["date"].nunique()),
        "tickers_requested": len(requested_codes),
        "tickers_ok": int(len(ok_codes)),
        "base_universe_size": base_count,
        "custom_codes": [c for c in requested_codes if c not in set(UNIVERSE_TICKERS)],
        "failures": failures,
        "partial": bool(failures),
        "trimmed_intraday": bool(trimmed),
        "requested_at": now_kr.strftime("%Y-%m-%d %H:%M"),
        "source": "Yahoo Finance (yfinance) · 한국 대표 종목",
        "official_krx": False,
        "calendar_days": int(calendar_days),
    }
    return data, meta


UNIVERSE_TICKERS = tuple(row[1] for row in UNIVERSE)


# ---------------------------------------------------------------------------
# 지표·점수 (미국 모듈과 같은 산식 — KRW 기준 금액만 다름)
# ---------------------------------------------------------------------------
def add_kr_signals(
    df: pd.DataFrame,
    volume_multiple: float = 2.0,
    min_value_won: float = 1_000_000_000.0,
) -> pd.DataFrame:
    """한국 Yahoo 일봉에 수급 지표·0~5점 수급 점수·자동 추천 순위 점수를 붙인다.

    `us_market.add_us_signals`와 같은 함수를 그대로 쓴다.
      1) 거래량 급증: 당일 거래량 ≥ 직전 20거래일 평균 × volume_multiple → 2점
      2) 거래대금 기준: 당일 거래대금(종가×거래량) ≥ min_value_won → 1점
      3) 20일 신고가 근접: 종가 ≥ 직전 20거래일 최고가 × (1 - 3%) → 1점
      4) 종가 강세: (종가-저가)/(고가-저가) ≥ 0.7 → 1점
    상장주식수가 없어 회전율 항목은 계산하지 않는다(화면에 명시).
    """
    return us_market.add_us_signals(df, volume_multiple, min_value_won)


def footer_source_note() -> str:
    return "Yahoo Finance 무료 공개 데이터 · 공식 KRX 아님"
