from __future__ import annotations

import hmac
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import core as radar
import kr_market
import recommend
import us_market


APP_DIR = Path(__file__).resolve().parent
WATCHLIST_PATH = APP_DIR / "watchlist.json"
FLOW_TEMPLATE_PATH = APP_DIR / "장마감_수급업로드_양식.csv"
MAX_PRICE = 30_000
LOW_PRICE_CEILING = 10_000
KR_PICK_MIN_VALUE = 500_000_000   # 자동 추천 후보 최소 거래대금 5억 원
US_PICK_MIN_VALUE = 5_000_000     # 자동 추천 후보 최소 거래대금 $5M

BADGE_ICON = {
    recommend.SIGNAL_WATCH: "🟢",
    recommend.SIGNAL_OVERHEAT: "🔥",
    recommend.SIGNAL_WAIT: "🟡",
}

st.set_page_config(page_title="수급 흔적 레이더 v3.1 (한국·미국 통합)", page_icon="🔎", layout="wide")


def read_secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, "") or "")
    except Exception:
        return ""


def require_app_password() -> None:
    """Require the owner-configured password before rendering app content."""
    expected_password = read_secret("APP_PASSWORD")
    if not expected_password:
        st.title("🔒 수급 흔적 레이더")
        st.error("앱 비밀번호가 아직 설정되지 않았습니다. Streamlit 앱 설정 → Secrets에 APP_PASSWORD를 등록해 주세요.")
        st.code('APP_PASSWORD = "원하는_비밀번호"', language="toml")
        st.stop()

    if st.session_state.get("app_authenticated"):
        return

    st.title("🔒 수급 흔적 레이더 로그인")
    st.caption("앱 비밀번호를 입력하면 계속할 수 있습니다.")
    with st.form("app_password_login"):
        entered_password = st.text_input("앱 비밀번호", type="password")
        submitted = st.form_submit_button("로그인", type="primary", use_container_width=True)
    if submitted:
        if hmac.compare_digest(entered_password, expected_password):
            st.session_state["app_authenticated"] = True
            st.rerun()
        st.error("비밀번호가 맞지 않습니다.")
    st.stop()


require_app_password()


def load_watchlist() -> dict[str, str]:
    if WATCHLIST_PATH.exists():
        try:
            data = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
            out: dict[str, str] = {}
            for key, value in data.items():
                code = radar.normalize_ticker(key) or str(key)
                out[code] = str(value)
            return out
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def save_watchlist(data: dict[str, str]) -> None:
    WATCHLIST_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


@st.cache_data(ttl=1800, show_spinner=False)
def load_krx_data(days: int, api_key: str) -> tuple[pd.DataFrame, dict]:
    """KRX 자동 조회 결과를 30분 캐시한다(Streamlit 재실행마다 재호출 방지)."""
    return radar.fetch_krx_history(days, api_key)


@st.cache_data(ttl=1800, show_spinner=False)
def load_us_data(tickers: tuple[str, ...]) -> tuple[pd.DataFrame, dict]:
    """미국 종목 일봉(yfinance 무료)을 30분 캐시한다."""
    return us_market.fetch_us_history(list(tickers))


@st.cache_data(ttl=1800, show_spinner=False)
def load_us_profiles(tickers: tuple[str, ...]) -> dict:
    """미국 종목 시가총액·종목명(best-effort)을 30분 캐시한다."""
    return us_market.fetch_us_profiles(list(tickers))


@st.cache_data(ttl=1800, show_spinner=False)
def load_kr_yahoo_data(codes: tuple[str, ...]) -> tuple[pd.DataFrame, dict]:
    """한국 대표 종목 일봉(Yahoo Finance 무료, KRX 키 없을 때 보완)을 30분 캐시한다."""
    return kr_market.fetch_kr_history(list(codes) if codes else None)


st.title("🔎 수급 흔적 레이더 v3.1")
st.caption(
    "한국·미국 거래량·거래대금 흐름에서 오늘 눈에 띄는 후보 Top 5를 자동으로 고릅니다. 투자 자문이 아닙니다."
)
st.caption("🕗 한국 전일 정규장(15:30) · 미국 정규장 종가 기준")
with st.expander("🕗 자료 시점 안내 (자세히)", expanded=False):
    st.markdown(
        "- **한국(KRX)**: KRX Open API 일별매매정보는 **전일 자료를 다음 영업일 오전 8시**에 공개되어 "
        "**전일 정규장(15:30) 종가** 기준입니다. 앱에 KRX 인증키가 없거나 업로드 파일이 없으면 "
        "**Yahoo Finance 무료 공개 데이터**로 대표 50종목(코스피·코스닥)과 관심 종목만 스캔한 결과를 보여 주며, 이는 공식 KRX가 아닙니다.\n"
        "- **미국**: **Yahoo Finance 무료 공개 데이터**의 **미국 정규장 종가** 기준이며, "
        "미국 장이 열려 있는 동안에는 아직 마감되지 않은 당일 봉을 빼고 직전 마감일까지를 사용합니다."
    )

# 모바일 첫 화면을 아끼기 위한 최소한의 여백·제목 크기 조정(추천 표가 바로 들어오게)
st.markdown(
    """
<style>
  .block-container { padding-top: 4.2rem; padding-bottom: 2rem; }
  h1 { font-size: 1.7rem !important; padding: 0 !important; line-height: 1.2 !important; }
  @media (max-width: 640px) {
    .block-container { padding-top: 3.9rem; padding-left: 0.9rem; padding-right: 0.9rem; }
    h1 { font-size: 1.45rem !important; }
  }
</style>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    if st.button("로그아웃", use_container_width=True):
        st.session_state.pop("app_authenticated", None)
        st.rerun()

    st.header("검색 조건")
    source = st.radio(
        "한국 데이터 입력",
        ["시장 자동 조회", "CSV/XLSX 업로드"],
        help="자동 조회는 KRX Open API 인증키가 있으면 한국 전 종목을, 없으면 Yahoo Finance 무료 공개 데이터로 대표 50종목을 스캔합니다. 미국 데이터는 인증키 없이 자동으로 불러옵니다.",
    )
    lookback = st.slider("차트·검색 기간(거래일)", 30, 90, 60, 5)
    volume_multiple = st.slider(
        "거래량 급증 기준(20일 평균 대비)",
        1.5,
        5.0,
        2.0,
        0.5,
        help="한국·미국 수급 점수(거래량 급증 2점)에 공통으로 적용됩니다.",
    )
    min_value_eok = st.number_input("최소 거래대금(억 원)", min_value=0, max_value=1000, value=10, step=5)
    turnover_threshold = st.number_input(
        "회전율 기준(상장주식수 대비, %)",
        min_value=0.1,
        max_value=50.0,
        value=3.0,
        step=0.5,
        help="거래량 ÷ 상장주식수. 같은 거래량이라도 주식 수가 적은 종목의 회전이 얼마나 활발한지 보여 줍니다.",
    )
    max_price = st.number_input("기본 검색 상한(원)", min_value=1000, max_value=1_000_000, value=MAX_PRICE, step=1000)

    saved_api_key = read_secret("KRX_API_KEY")
    api_key = (
        st.text_input(
            "KRX API 인증키",
            value=saved_api_key,
            type="password",
            help="키는 이 앱 입력창에서만 사용합니다. 배포 시에는 앱 설정의 Secrets에 KRX_API_KEY로 저장하세요.",
        )
        if source == "시장 자동 조회"
        else ""
    )

    uploaded = None
    if source == "CSV/XLSX 업로드":
        uploaded = st.file_uploader("일봉 데이터 파일", type=["csv", "xlsx"])

    st.header("미국 종목 설정")
    us_custom_text = st.text_input(
        "추가할 미국 티커 (쉼표 구분)",
        placeholder="예: MRVL, IONQ",
        help="기본 유니버스 59종목(대표 미국 주식 52 + 주요 ETF 7)에 더해 스캔·차트에 포함합니다. Yahoo Finance 티커 형식(예: BRK-B).",
    )
    us_min_value_musd = st.number_input(
        "미국 최소 거래대금(백만 달러)",
        min_value=0,
        max_value=5000,
        value=50,
        step=10,
        help="미국 종목 '거래대금 기준' 1점의 기준입니다. 자동 추천 후보는 이와 별개로 최소 $5M 이상만 고려합니다.",
    )

    if st.button("🔄 데이터 새로고침", use_container_width=True):
        load_krx_data.clear()
        load_us_data.clear()
        load_us_profiles.clear()
        load_kr_yahoo_data.clear()
        st.session_state.pop("krx_meta", None)
        st.rerun()

    with st.expander("자료 시점·약관 안내", expanded=False):
        st.markdown(
            """
            - **한국(KRX)**: KRX Open API 일별매매정보는 **전일 자료를 다음 영업일 08:00**에 공개합니다.
              그 전에 앱을 열면 그보다 하루 전 자료가 기준이 됩니다.
            - 2026-09-14부터 KRX 애프터마켓(16~20시)이 운영되지만, 이 앱의 '종가'는 **정규장 15:30 종가**입니다.
            - 호출 한도는 인증키당 1일 10,000회이며, 앱은 필요한 날짜만 조회합니다.
            - KRX 자료는 **비상업 목적 개인 사용**만 허용되고 **제3자 제공·재배포가 금지**됩니다.
              받은 원천 데이터를 저장소나 공개 화면에 그대로 올리지 마세요.
            - **미국(Yahoo Finance)**: `yfinance`로 무료 공개 일봉(최근 약 3개월)을 받습니다. API 키가 필요 없고,
              공식 거래소 데이터가 아니므로 지연·누락이 있을 수 있습니다. 미국 정규장이 진행 중이면 아직 마감되지 않은
              당일 봉은 제외합니다. 투자 자문·수익 보장이 아닙니다.
            - **한국 보완(Yahoo Finance)**: KRX 인증키·업로드 파일이 없을 때는 `yfinance`로 한국 대표 50종목(코스피 `.KS`·코스닥 `.KQ`)과
              관심 종목 6자리 숫자 코드의 일봉을 받아 한국 Top 5를 채웁니다. 공식 KRX 데이터가 아니며 지연·누락이 있을 수 있습니다.
            """
        )

watchlist = load_watchlist()


# ---------------------------------------------------------------------------
# 미국 데이터 (API 키 불필요 · 항상 자동 로드)
# ---------------------------------------------------------------------------
us_custom = us_market.parse_custom_tickers(us_custom_text)
if us_custom_text.strip() and not us_custom:
    st.caption("추가 미국 티커를 해석하지 못했습니다. 쉼표로 구분한 영문 티커(예: MRVL, IONQ)를 입력해 주세요.")
us_universe = us_market.build_universe(us_custom)
us_tickers = tuple(us_universe["ticker"].tolist())

us_data = pd.DataFrame()
us_latest = pd.DataFrame()
us_meta: dict = {}
us_profiles: dict = {}
us_error = ""
us_ready = False
us_latest_date = None

try:
    with st.spinner("미국 종목 데이터를 불러오는 중입니다(최초 1회, 이후 30분 캐시)..."):
        us_raw, us_meta = load_us_data(us_tickers)
    try:
        us_profiles = load_us_profiles(us_tickers) or {}
    except Exception:
        us_profiles = {}
    us_data = us_market.add_us_signals(
        us_raw, float(volume_multiple), float(us_min_value_musd) * 1_000_000
    )
    if us_data.empty:
        us_error = "수집된 미국 일봉이 비어 있습니다."
    else:
        name_map = {t: str((p or {}).get("name") or "").strip() for t, p in us_profiles.items()}
        us_universe["name"] = us_universe.apply(
            lambda r: name_map.get(r["ticker"]) if (r["name"] == r["ticker"] and name_map.get(r["ticker"])) else r["name"],
            axis=1,
        )
        us_data = us_data.merge(us_universe[["ticker", "name", "sector", "is_etf"]], on="ticker", how="left")
        us_data["name"] = us_data["name"].fillna(us_data["ticker"])
        us_data["sector"] = us_data["sector"].fillna("사용자 추가")
        us_latest_date = us_data["date"].max()
        us_latest = us_data[us_data["date"] == us_latest_date].copy()
        us_latest["market_cap"] = us_latest["ticker"].map(
            lambda t: (us_profiles.get(t) or {}).get("market_cap")
        )
        us_latest["yahoo_url"] = us_latest["ticker"].map(us_market.yahoo_finance_url)
        us_latest["tradingview_url"] = us_latest["ticker"].map(us_market.tradingview_url)
        us_latest["why"] = us_latest.apply(lambda r: recommend.pick_reason(r, market="US"), axis=1)
        us_ready = True
except Exception as us_exc:
    us_error = str(us_exc)
    us_ready = False

us_top = (
    recommend.build_top_picks(us_latest, n=5, market="US", min_value=US_PICK_MIN_VALUE)
    if us_ready
    else pd.DataFrame()
)


# ---------------------------------------------------------------------------
# 한국 데이터 (KRX 자동 조회 또는 CSV/XLSX 업로드)
# ---------------------------------------------------------------------------
kr_data = pd.DataFrame()
kr_meta: dict = {}
kr_status_message = ""

if source == "시장 자동 조회":
    if not api_key:
        kr_status_message = (
            "자동 전 종목 조회에는 KRX Open API 인증키가 필요합니다. KRX Data Marketplace에서 인증키와 "
            "‘유가증권 일별매매정보’, ‘코스닥 일별매매정보’ API 사용 승인을 먼저 받아 주세요. "
            "신청 전에도 CSV/XLSX 업로드 분석은 사용할 수 있습니다."
        )
    else:
        try:
            with st.spinner("한국 전일까지의 시장 데이터를 가져오는 중입니다. 첫 조회는 시간이 걸릴 수 있습니다."):
                kr_data, kr_meta = load_krx_data(lookback, api_key)
        except Exception as kr_exc:
            kr_status_message = (
                f"한국 시장 데이터를 불러오지 못했습니다: {kr_exc}. "
                "자동 조회가 막히면 CSV/XLSX 업로드로 분석할 수 있습니다. 인증키가 미승인 상태라면 KRX 승인 후 다시 시도해 주세요."
            )
else:
    if uploaded is None:
        kr_status_message = (
            "CSV 또는 XLSX 파일을 올려 주세요. 필수 열은 날짜·종목코드·시가·고가·저가·종가·거래량이고, "
            "소속부·상장주식수·시가총액 열이 있으면 회전율과 시가총액도 계산합니다."
        )
    else:
        try:
            if uploaded.name.lower().endswith(".xlsx"):
                kr_data = radar.normalize_upload(pd.read_excel(uploaded))
            else:
                kr_data = radar.normalize_upload(pd.read_csv(uploaded))
            kr_meta = {"source": "upload", "filename": uploaded.name}
        except Exception as kr_exc:
            kr_status_message = f"업로드 파일을 읽지 못했습니다: {kr_exc}"

kr_ready = False
latest = pd.DataFrame()
last_date = None
kr_top = pd.DataFrame()

if kr_data is not None and not kr_data.empty:
    kr_data = radar.add_signals(
        kr_data, float(volume_multiple), int(min_value_eok * 100_000_000), float(turnover_threshold)
    )
    kr_data = recommend.attach_recommend_fields(kr_data)
    last_date = kr_data["date"].max()
    latest = kr_data[kr_data["date"] == last_date].copy()
    if "name" not in latest:
        latest["name"] = latest["ticker"].map(watchlist).fillna(latest["ticker"])
    else:
        latest["name"] = latest["name"].fillna(latest["ticker"])
        latest["name"] = latest.apply(lambda row: watchlist.get(row["ticker"], row["name"]), axis=1)
    if "sector" not in latest:
        latest["sector"] = ""
    held_codes = {p["ticker"] for p in st.session_state.get("eod_positions", [])}
    latest["is_watch"] = latest["ticker"].isin(set(watchlist) | held_codes)
    latest["why"] = latest.apply(radar.describe_signal, axis=1)
    latest["naver_url"] = latest["ticker"].map(radar.naver_finance_url)
    latest["dart_url"] = latest["name"].map(radar.dart_search_url)
    latest["turnover_band"] = pd.cut(
        latest["turnover_pct"],
        bins=[-0.01, 1, 3, 5, 10, np.inf],
        labels=["1% 미만", "1~3%", "3~5%", "5~10%", "10% 이상"],
    ).astype(str)
    kr_ready = True

    kr_pool = latest[latest["is_common"] | latest["is_watch"]]
    kr_top = recommend.build_top_picks(kr_pool, n=5, market="KR", min_value=KR_PICK_MIN_VALUE)
elif not kr_status_message and source == "시장 자동 조회" and api_key:
    kr_status_message = "표시할 한국 데이터가 없습니다."


# ---------------------------------------------------------------------------
# 한국 Top 5 보완: KRX 키·업로드 파일이 없을 때 Yahoo Finance 대표 종목 스캔
# ---------------------------------------------------------------------------
kr_fallback_ready = False
kr_fallback_top = pd.DataFrame()
kr_fallback_meta: dict = {}
kr_fallback_error = ""

if not kr_ready and source == "시장 자동 조회":
    kr_watch_codes = tuple(kr_market.watchlist_codes(watchlist))
    try:
        with st.spinner("한국 대표 종목 데이터를 Yahoo Finance에서 불러오는 중입니다(최초 1회, 이후 30분 캐시)..."):
            kr_yh_raw, kr_fallback_meta = load_kr_yahoo_data(kr_watch_codes)
        kr_yh_data = kr_market.add_kr_signals(
            kr_yh_raw, float(volume_multiple), float(min_value_eok) * 100_000_000
        )
        kr_yh_data["name"] = kr_yh_data.apply(
            lambda row: watchlist.get(row["ticker"], row["name"]), axis=1
        )
        kr_yh_data["naver_url"] = kr_yh_data["ticker"].map(radar.naver_finance_url)
        kr_yh_data["dart_url"] = kr_yh_data["name"].map(radar.dart_search_url)
        kr_yh_latest_date = kr_yh_data["date"].max()
        kr_yh_latest = kr_yh_data[kr_yh_data["date"] == kr_yh_latest_date].copy()
        kr_fallback_top = recommend.build_top_picks(
            kr_yh_latest, n=5, market="KR", min_value=KR_PICK_MIN_VALUE
        )
        kr_fallback_ready = not kr_yh_latest.empty
    except Exception as kr_yh_exc:
        kr_fallback_error = str(kr_yh_exc)
        kr_fallback_ready = False


# ---------------------------------------------------------------------------
# 자동 추천 카드·산식
# ---------------------------------------------------------------------------
def render_pick_card(rank: int, row: pd.Series, market: str) -> None:
    """자동 포착 Top 5 후보 카드 하나."""
    if market == "US":
        market_label = "미국(US)"
        close_text = f"${float(row['close']):,.2f}"
        value_text = us_market.fmt_usd_compact(row.get("value"))
        links = (
            f"[Yahoo Finance]({row.get('yahoo_url', us_market.yahoo_finance_url(row['ticker']))}) · "
            f"[TradingView]({row.get('tradingview_url', us_market.tradingview_url(row['ticker']))})"
        )
    else:
        market_label = "한국(KR)"
        close_text = f"{float(row['close']):,.0f}원"
        value_text = f"{radar.fmt_eok(row.get('value'))}억 원"
        links = (
            f"[네이버 금융]({row.get('naver_url', radar.naver_finance_url(row['ticker']))}) · "
            f"[DART 공시]({row.get('dart_url', radar.dart_search_url(row.get('name', row['ticker'])))})"
        )

    change = row.get("change_pct")
    change_text = f"{float(change):+.2f}%" if pd.notna(change) else None
    ratio = row.get("volume_ratio")
    ratio_text = f"{float(ratio):.2f}배" if pd.notna(ratio) else "-"
    badge = row.get("badge") or recommend.signal_badge(row)
    icon = BADGE_ICON.get(badge, "⚪")
    day = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
    score = int(row["score"]) if pd.notna(row.get("score")) else 0

    with st.container(border=True):
        st.markdown(f"#### {rank}위 · {row['name']} (`{row['ticker']}`) · {market_label} · {icon} **{badge}**")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"기준일 종가 ({day})", close_text, change_text)
        m2.metric("수급 점수", f"{score}/5")
        m3.metric("거래량 배수(20일 평균 대비)", ratio_text)
        m4.metric("거래대금", value_text)
        st.markdown(f"**왜 뽑혔나** · {row.get('reason', '')}")
        st.markdown(f"**주의 포인트** · {row.get('warning', '')}")
        st.markdown(links)


SUMMARY_COLUMNS = ["종목", "시장", "종가", "등락", "수급점수", "배지", "거래량 배수", "20일선 이격"]


def pick_summary_frame(kr_picks: pd.DataFrame | None, us_picks: pd.DataFrame | None) -> pd.DataFrame:
    """한국 Top 5 + 미국 Top 5를 한 표로 합친 요약(모바일 한눈에 비교용)."""
    rows: list[dict] = []
    for market_label, picks in (("한국", kr_picks), ("미국", us_picks)):
        if picks is None or picks.empty:
            continue
        for _, row in picks.iterrows():
            close = pd.to_numeric(pd.Series([row.get("close")]), errors="coerce").iloc[0]
            change = pd.to_numeric(pd.Series([row.get("change_pct")]), errors="coerce").iloc[0]
            ratio = pd.to_numeric(pd.Series([row.get("volume_ratio")]), errors="coerce").iloc[0]
            gap = pd.to_numeric(pd.Series([row.get("ma20_gap_pct")]), errors="coerce").iloc[0]
            score = pd.to_numeric(pd.Series([row.get("score")]), errors="coerce").iloc[0]
            badge = row.get("badge") or recommend.signal_badge(row)
            icon = BADGE_ICON.get(badge, "⚪")
            if market_label == "미국":
                close_text = f"${close:,.2f}" if pd.notna(close) else "-"
            else:
                close_text = f"{close:,.0f}원" if pd.notna(close) else "-"
            rows.append(
                {
                    "종목": str(row.get("name", row.get("ticker", ""))),
                    "_ticker": str(row.get("ticker", "")),
                    "시장": market_label,
                    "종가": close_text,
                    "등락": f"{change:+.2f}%" if pd.notna(change) else "-",
                    "수급점수": f"{int(score)}/5" if pd.notna(score) else "-",
                    "배지": f"{icon} {badge}",
                    "거래량 배수": f"{ratio:.2f}배" if pd.notna(ratio) else "-",
                    "20일선 이격": f"{gap:+.1f}%" if pd.notna(gap) else "-",
                }
            )
    return pd.DataFrame(rows)


def pick_summary_html(frame: pd.DataFrame) -> str:
    """요약 표를 모바일 폭(390px)에서도 한눈에 들어오는 작은 HTML 표로 그린다."""
    if frame is None or frame.empty:
        return ""
    th_base = (
        "padding:3px 2px;border-bottom:2px solid #94a3b8;font-weight:700;"
        "font-size:0.60rem;color:#475569;vertical-align:bottom;line-height:1.15;white-space:nowrap"
    )
    headers = [
        ("종목", "left", "25%"), ("시장", "center", "6%"), ("종가", "right", "13%"),
        ("등락", "right", "10%"), ("수급<br>점수", "right", "6%"), ("배지", "left", "20%"),
        ("거래량<br>배수", "right", "10%"), ("20일선<br>이격", "right", "10%"),
    ]
    colgroup = "<colgroup>" + "".join(f'<col style="width:{width}">' for _, _, width in headers) + "</colgroup>"
    head_cells = "".join(
        f'<th style="{th_base};text-align:{align}">{label}</th>' for label, align, _ in headers
    )
    body_rows: list[str] = []
    prev_market = None
    for _, row in frame.iterrows():
        top_border = "border-top:2px solid #cbd5e1;" if (prev_market is not None and row["시장"] != prev_market) else ""
        prev_market = row["시장"]
        td_base = (
            f"padding:3px 2px;border-bottom:1px solid #e2e8f0;font-size:0.64rem;"
            f"line-height:1.2;vertical-align:middle;{top_border}"
        )
        cells = [
            f'<td style="{td_base}text-align:left;font-weight:600">{html.escape(str(row["종목"]))}</td>',
            f'<td style="{td_base}text-align:center;white-space:nowrap">{html.escape(str(row["시장"]))}</td>',
            f'<td style="{td_base}text-align:right;white-space:nowrap">{html.escape(str(row["종가"]))}</td>',
            f'<td style="{td_base}text-align:right;white-space:nowrap">{html.escape(str(row["등락"]))}</td>',
            f'<td style="{td_base}text-align:right;white-space:nowrap">{html.escape(str(row["수급점수"]))}</td>',
            f'<td style="{td_base}text-align:left">{html.escape(str(row["배지"]))}</td>',
            f'<td style="{td_base}text-align:right;white-space:nowrap">{html.escape(str(row["거래량 배수"]))}</td>',
            f'<td style="{td_base}text-align:right;white-space:nowrap">{html.escape(str(row["20일선 이격"]))}</td>',
        ]
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<div style="overflow-x:auto;margin:0 0 4px 0">'
        '<table style="width:100%;max-width:920px;border-collapse:collapse;table-layout:fixed;font-size:0.64rem;margin:0">'
        f'{colgroup}'
        f'<thead><tr>{head_cells}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody>'
        "</table></div>"
    )


RULES_MARKDOWN = f"""
**수급 점수 (0~5점) — 한국·미국 공통 투명 기준**

| 항목 | 조건 | 배점 |
| --- | --- | --- |
| 거래량 급증 | 당일 거래량 ≥ 직전 20거래일 평균 × **{volume_multiple:.1f}배** | 2점 |
| 거래대금 기준 | 당일 거래대금 ≥ 한국 **{min_value_eok}억 원** / 미국 **${us_min_value_musd}M** | 1점 |
| 20일 신고가 근접 | 종가가 직전 20거래일 최고가 대비 **−3% 이내**(신고가 경신 포함) | 1점 |
| 종가 강세 | 미국·한국 Yahoo 보완 스캔: 당일 고가–저가 범위 상단 30% 안 마감(위치 ≥ 0.7) / 한국 KRX·업로드: 종가 ≥ 시가 | 1점 |

**자동 추천 순위 점수** = 수급 점수 + 거래량 급증 폭(최대 +1) + 거래대금 급증 폭(최대 +1) + 종가 강세 위치(최대 +0.5)
+ 20일선 추세(20일선 위 +0.25, 5일선도 위면 +0.5) − 단기 과열 감점(5일 +15% 또는 20일선 대비 +20% 이상 −0.5, 5일 +25% 또는 20일선 대비 +30% 이상 −1)

**시그널 배지 (규칙 기반)**
- 🔥 **단기 과열 주의**: 5일 수익률 +15% 이상 또는 20일선 대비 +20% 이상
- 🟢 **관심·분할 검토**: 수급 점수 3점 이상 + 20일선 위 + 종가 위치 0.5 이상 (과열 아님)
- 🟡 **추세 확인 대기**: 위 조건에 해당하지 않음

**자동 추천 후보 조건**: 당일 거래대금 한국 5억 원·미국 $5M 이상, 20일 평균 거래량이 계산되는 종목.
한국은 리츠·스팩·우선주·거래정지·관리종목·ETF를 제외합니다(관심 종목은 포함). 미국 ETF는 그대로 포함됩니다.

**한국 Yahoo 보완 스캔**(KRX 인증키·업로드 파일이 없을 때)은 상장주식수(회전율)를 제공하지 않아, 회전율 대신 **20일 신고가 근접(−3% 이내)**과 **종가 강세(종가 위치 ≥ 0.7)** 기준으로 점수를 매깁니다.
KRX 인증키 또는 업로드 데이터가 있으면 기존 KRX 기준(회전율 1점·종가 ≥ 시가 1점)을 그대로 씁니다.
"""


KR_FALLBACK_NOTE = "Yahoo Finance 무료 공개 데이터 · 대표 50종목 스캔 · 공식 KRX 아님"


# ---------------------------------------------------------------------------
# 탭
# ---------------------------------------------------------------------------
tab_top, tab_kr_radar, tab_kr_chart, tab_eod, tab_us_radar, tab_us_chart = st.tabs(
    [
        "⭐ 오늘의 자동 포착 Top 5 (한국·미국)",
        "종목 레이더 (한국)",
        "종목별 차트 (한국)",
        "보유종목 매도 점검 (전일 종가 기준)",
        "미국 종목 레이더",
        "미국 종목 차트",
    ]
)


# ===========================================================================
# 1) 오늘의 자동 포착 Top 5 (한국·미국) — 기본 첫 탭
# ===========================================================================
with tab_top:
    kr_pick_top = kr_top if kr_ready else kr_fallback_top
    summary_frame = pick_summary_frame(kr_pick_top, us_top if us_ready else None)
    summary_html = pick_summary_html(summary_frame)

    if summary_html:
        st.markdown("**🇰🇷·🇺🇸 오늘의 자동 포착 Top 5 한눈에 보기**")
        st.markdown(summary_html, unsafe_allow_html=True)
    else:
        st.markdown("**🇰🇷·🇺🇸 오늘의 자동 포착 Top 5 한눈에 보기**")
        st.warning("지금 표시할 추천 후보가 없습니다. 아래 한국·미국 데이터 안내를 확인해 주세요.")

    # 한국 기준일·출처·스캔 성공/실패 건수 (정직하게)
    if kr_ready:
        if source == "시장 자동 조회":
            st.caption(
                f"🇰🇷 {kr_meta.get('latest_day_badge', '')} · 조회 {kr_meta.get('requested_at', '-')} · "
                f"실패 {len(kr_meta.get('failures', []))}건"
            )
        else:
            st.caption(
                f"🇰🇷 기준일 {last_date:%Y-%m-%d}({radar.WEEKDAYS_KO[last_date.weekday()]}) 종가 · "
                f"업로드 파일 {kr_meta.get('filename', '-')} · 전체 {len(latest):,}종목"
            )
    elif kr_fallback_ready:
        st.caption(
            f"🇰🇷 {kr_fallback_meta.get('latest_day_badge', '')} · 조회 {kr_fallback_meta.get('requested_at', '-')} · "
            f"수집 {kr_fallback_meta.get('tickers_ok', 0)}/{kr_fallback_meta.get('tickers_requested', 0)}종목"
            f"(실패 {len(kr_fallback_meta.get('failures', []))}건)"
        )
        if kr_fallback_meta.get("trimmed_intraday"):
            st.caption("한국 정규장이 아직 진행 중이라 마감되지 않은 당일 봉은 제외하고 직전 마감일 종가까지로 계산했습니다.")
    elif kr_fallback_error:
        st.caption(f"🇰🇷 한국 대표 종목 데이터를 불러오지 못했습니다: {kr_fallback_error}")
    else:
        st.caption("🇰🇷 한국 데이터 없음")

    # 미국 기준일·출처·수집 성공/실패 건수
    if us_ready:
        st.caption(
            f"🇺🇸 {us_meta.get('latest_day_badge', '')} · 조회 {us_meta.get('requested_at', '-')} · "
            f"수집 {us_meta.get('tickers_ok', len(us_latest))}/{us_meta.get('tickers_requested', len(us_tickers))}종목"
            f"(실패 {len(us_meta.get('failures', []))}건)"
        )
        if us_meta.get("trimmed_intraday"):
            st.caption("미국 정규장이 아직 진행 중이라 마감되지 않은 당일 봉은 제외하고 직전 마감일 종가까지로 계산했습니다.")
    else:
        st.caption(f"🇺🇸 미국 데이터 없음: {us_error or '데이터 없음'}")

    with st.expander("추천 산식·배지 기준 보기", expanded=False):
        st.markdown(RULES_MARKDOWN)

    st.subheader("🇰🇷 한국 Top 5")
    if kr_ready:
        if kr_top.empty:
            st.info("유동성 기준을 통과한 한국 후보가 없습니다.")
        else:
            if source == "시장 자동 조회" and kr_meta.get("partial"):
                st.warning(
                    "일부 시장·날짜 수집이 실패해 목록이 불완전할 수 있습니다: "
                    + " / ".join(kr_meta.get("failures", [])[-5:])
                )
            for _, row in kr_top.iterrows():
                render_pick_card(int(row["rank"]), row, "KR")
    elif kr_fallback_ready:
        if kr_fallback_meta.get("partial"):
            st.warning(
                "일부 한국 종목 수집이 실패해 목록이 불완전할 수 있습니다: "
                + " / ".join(kr_fallback_meta.get("failures", [])[-5:])
            )
        if kr_fallback_top.empty:
            st.info("유동성 기준을 통과한 한국 후보가 없습니다.")
        else:
            for _, row in kr_fallback_top.iterrows():
                render_pick_card(int(row["rank"]), row, "KR")
        st.caption(
            "🇰🇷 이 한국 Top 5는 **KRX 인증키 없이** Yahoo Finance 무료 공개 데이터로 대표 50종목(코스피·코스닥)과 관심 종목만 스캔한 결과입니다. "
            "**공식 KRX 데이터가 아니며**, 상장주식수가 없어 회전율 대신 20일 신고가 근접·종가 위치 기준으로 점수를 매겼습니다. "
            "사이드바에 **KRX API 인증키**를 넣으면 KRX 전 종목 기준으로 바뀝니다."
        )
    elif kr_fallback_error:
        st.warning(f"한국 대표 종목(Yahoo Finance) 데이터를 불러오지 못했습니다: {kr_fallback_error}")
        st.info(
            "한국 Top 5를 표시하려면 **KRX Open API 인증키**(사이드바 입력 또는 Secrets의 `KRX_API_KEY`)를 넣거나 "
            "사이드바에서 **CSV/XLSX 업로드**를 선택해 파일을 올려 주세요. 미국 Top 5는 지금 바로 동작합니다.",
            icon="🇰🇷",
        )
    else:
        st.info(
            "한국 Top 5를 표시하려면 **KRX Open API 인증키**(사이드바 입력 또는 Secrets의 `KRX_API_KEY`)를 넣거나 "
            "사이드바에서 **CSV/XLSX 업로드**를 선택해 파일을 올려 주세요. 미국 Top 5는 지금 바로 동작합니다.",
            icon="🇰🇷",
        )

    st.subheader("🇺🇸 미국 Top 5 (자동 · API 키 불필요)")
    if not us_ready:
        st.warning(f"미국 종목 데이터를 불러오지 못했습니다: {us_error or '데이터 없음'}")
    elif us_top.empty:
        st.info("유동성 기준을 통과한 미국 후보가 없습니다.")
    else:
        if us_meta.get("partial"):
            st.warning(
                "일부 미국 티커 수집이 실패해 목록이 불완전할 수 있습니다: "
                + " / ".join(us_meta.get("failures", [])[-5:])
            )
        for _, row in us_top.iterrows():
            render_pick_card(int(row["rank"]), row, "US")

    st.info(
        "이 목록은 **투자 자문이나 수익 보장이 아닙니다.** 거래량·거래대금·가격 위치 같은 "
        "정량 수급 지표로 오늘 눈에 띄는 후보를 자동 정렬한 참고 도구이며, "
        "실제 매수·매도 판단과 결과의 책임은 사용자에게 있습니다.",
        icon="⚠️",
    )


# ===========================================================================
# 2) 종목 레이더 (한국) — v2 기능 그대로
# ===========================================================================
with tab_kr_radar:
    if not kr_ready:
        st.warning(kr_status_message or "한국 데이터가 아직 없습니다.")
        st.caption(
            "사이드바에서 KRX API 인증키를 입력하거나(시장 자동 조회) CSV/XLSX 파일을 업로드하면 한국 종목 분석이 켜집니다. "
            "'미국 종목 레이더'·'미국 종목 차트'와 미국 Top 5는 지금 바로 쓸 수 있습니다."
        )
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("기준일 전 종목", f"{len(latest):,}개")
        c2.metric("1만 원 이하", f"{(latest['close'] <= LOW_PRICE_CEILING).sum():,}개")
        c3.metric("회전율 기준 충족", f"{int(latest['turnover_signal'].fillna(False).sum()):,}개")
        c4.metric("거래량·거래대금 급증", f"{int(latest['signal'].fillna(False).sum()):,}개")

        f1, f2, f3, f4 = st.columns([1.4, 1.2, 1.2, 1.4])
        with f1:
            query = st.text_input("종목명·코드 검색", placeholder="예: 삼성전자, 0030R0")
        with f2:
            band = st.selectbox("가격 구간", ["전체", "1만 원 이하", "1만~3만 원", "관심 종목"])
        with f3:
            cap_band = st.selectbox("시가총액 구간", list(radar.CAP_BANDS.keys()))
        with f4:
            sector_options = sorted(
                {s for s in latest["sector"].dropna().astype(str) if s.strip() and s.strip().lower() != "nan"}
            )
            sectors = st.multiselect("소속부", sector_options, help="KRX SECT_TP_NM 값입니다. 비우면 전체.")

        s1, s2 = st.columns([1.3, 1])
        with s1:
            sort_key = st.selectbox(
                "정렬 기준",
                ["급증 조건·점수", "회전율", "회전율 배수", "거래대금", "시가총액", "거래량 배수"],
            )
        with s2:
            include_special = st.checkbox("리츠·스팩·우선주·거래정지 포함", value=False)

        view_pool = latest if include_special else latest[latest["is_common"] | latest["is_watch"]]
        view = radar.apply_view_filters(
            view_pool,
            price_band=band,
            max_price=max_price,
            low_price=LOW_PRICE_CEILING,
            cap_band=cap_band,
            sectors=sectors,
            query=query,
        )

        sort_map = {
            "급증 조건·점수": (["signal", "score", "turnover_pct"], [False, False, False]),
            "회전율": (["turnover_pct"], [False]),
            "회전율 배수": (["turnover_ratio"], [False]),
            "거래대금": (["value"], [False]),
            "시가총액": (["market_cap"], [False]),
            "거래량 배수": (["volume_ratio"], [False]),
        }
        by, ascending = sort_map[sort_key]
        view = view.sort_values(by, ascending=ascending, na_position="last")

        st.caption(f"조건에 맞는 종목 {len(view):,}개 · 표의 열을 눌러 다시 정렬할 수 있습니다.")
        cols = [
            "ticker", "name", "why", "close", "change_pct", "market_cap", "turnover_pct",
            "turnover_ratio", "listed_shares", "value", "score", "signal", "is_watch",
            "naver_url", "dart_url",
        ]
        labels = {
            "ticker": "종목코드", "name": "종목명", "market": "시장", "sector": "소속부",
            "close": "종가", "change_pct": "등락률(%)", "market_cap": "시가총액(억 원)",
            "listed_shares": "상장주식수", "turnover_pct": "회전율(%)",
            "avg_turnover_20": "20일 평균 회전율(%)", "turnover_ratio": "회전율 배수",
            "volume": "거래량", "volume_ratio": "거래량 배수", "value": "거래대금(억 원)",
            "position_vs_high20": "20일 신고가 대비(%)", "score": "점수(0~5)",
            "signal": "급증 조건 충족", "why": "왜 눈에 띄나", "is_watch": "관심",
            "naver_url": "네이버 금융", "dart_url": "DART 공시",
        }
        table = view[[c for c in cols if c in view]].rename(columns=labels)
        if "시가총액(억 원)" in table:
            table["시가총액(억 원)"] = (pd.to_numeric(table["시가총액(억 원)"], errors="coerce") / 1e8).round(0)
        if "거래대금(억 원)" in table:
            table["거래대금(억 원)"] = (pd.to_numeric(table["거래대금(억 원)"], errors="coerce") / 1e8).round(1)
        st.dataframe(
            table,
            use_container_width=True,
            hide_index=True,
            height=min(620, 46 + 35 * max(len(table), 3)),
            column_config={
                "종목코드": st.column_config.TextColumn(width="small"),
                "종목명": st.column_config.TextColumn(width="medium"),
                "왜 눈에 띄나": st.column_config.TextColumn(width="medium"),
                "종가": st.column_config.NumberColumn(format="%d원", width="small"),
                "등락률(%)": st.column_config.NumberColumn(format="%.2f%%", width="small"),
                "시가총액(억 원)": st.column_config.NumberColumn(format="%d", width="small"),
                "상장주식수": st.column_config.NumberColumn(format="%d", width="small"),
                "회전율(%)": st.column_config.NumberColumn(format="%.2f%%", width="small"),
                "20일 평균 회전율(%)": st.column_config.NumberColumn(format="%.2f%%"),
                "회전율 배수": st.column_config.NumberColumn(format="%.2fx", width="small"),
                "거래량": st.column_config.NumberColumn(format="%d"),
                "거래량 배수": st.column_config.NumberColumn(format="%.2fx"),
                "거래대금(억 원)": st.column_config.NumberColumn(format="%.1f", width="small"),
                "거래대금 배수": st.column_config.NumberColumn(format="%.2fx"),
                "5일 등락률(%)": st.column_config.NumberColumn(format="%.2f%%"),
                "20일 신고가 대비(%)": st.column_config.NumberColumn(format="%.2f%%"),
                "점수(0~5)": st.column_config.NumberColumn(format="%d", width="small"),
                "급증 조건 충족": st.column_config.CheckboxColumn(width="small"),
                "관심": st.column_config.CheckboxColumn(width="small"),
                "네이버 금융": st.column_config.LinkColumn(display_text="열기", width="small"),
                "DART 공시": st.column_config.LinkColumn(display_text="검색", width="small"),
            },
        )
        st.download_button(
            "현재 목록 CSV 저장",
            table.to_csv(index=False).encode("utf-8-sig"),
            f"수급흔적레이더_{last_date:%Y%m%d}.csv",
            "text/csv",
        )

        with st.expander("상세 지표 전체 열 보기"):
            detail_cols = [
                "ticker", "name", "market", "sector", "volume", "volume_ratio", "value",
                "value_ratio_20", "avg_turnover_20", "turnover_ratio", "ret_5d", "ret_20d",
                "position_vs_high20", "close_position", "special_flags",
            ]
            detail = view[[c for c in detail_cols if c in view]].rename(columns={
                "ticker": "종목코드", "name": "종목명", "market": "시장", "sector": "소속부",
                "volume": "거래량", "volume_ratio": "거래량 배수", "value": "거래대금(원)",
                "value_ratio_20": "거래대금 배수", "avg_turnover_20": "20일 평균 회전율(%)",
                "turnover_ratio": "회전율 배수", "ret_5d": "5일 등락률(%)", "ret_20d": "20일 등락률(%)",
                "position_vs_high20": "20일 신고가 대비(%)", "close_position": "고가-저가 내 종가 위치(0~1)",
                "special_flags": "특수 종목 표시",
            })
            st.dataframe(
                detail,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "거래량 배수": st.column_config.NumberColumn(format="%.2fx"),
                    "거래대금(원)": st.column_config.NumberColumn(format="%d"),
                    "거래대금 배수": st.column_config.NumberColumn(format="%.2fx"),
                    "20일 평균 회전율(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "회전율 배수": st.column_config.NumberColumn(format="%.2fx"),
                    "5일 등락률(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "20일 등락률(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "20일 신고가 대비(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "고가-저가 내 종가 위치(0~1)": st.column_config.NumberColumn(format="%.2f"),
                },
            )

        with st.expander("점수와 표시 기준"):
            st.markdown(
                f"""
                - **거래량 급증:** 당일 거래량이 직전 20거래일 평균의 **{volume_multiple:.1f}배 이상** (2점)
                - **거래대금 기준:** 최소 거래대금 **{min_value_eok}억 원** 이상 (1점)
                - **회전율 기준:** 거래량 ÷ 상장주식수 **{turnover_threshold:.1f}% 이상** (1점)
                - **종가 강세:** 종가 ≥ 시가 (1점)
                - **급증 조건 충족:** 거래량 급증 + 최소 거래대금을 함께 만족
                - 5일 수익률 조건은 점수에서 뺐습니다. 하락 뒤 조용히 거래가 늘어난 종목을 배제하지 않기 위해서입니다.
                - 점수는 참고값이며 매수 주체를 판별하지 않습니다. 투자 판단과 결과의 책임은 사용자에게 있습니다.
                """
            )
            st.markdown("**항목별 기여도 예시(상위 1종목)**")
            if not view.empty:
                top = view.iloc[0]
                st.dataframe(radar.score_breakdown(top), use_container_width=True, hide_index=True)
        st.caption(
            "공식 정보 바로가기: 네이버 금융은 시세·공시 요약, DART는 전자공시 검색 링크입니다. "
            "링크는 새 창으로 열리며, 앱은 해당 사이트를 자동 수집하지 않습니다."
        )


# ===========================================================================
# 3) 종목별 차트 (한국)
# ===========================================================================
with tab_kr_chart:
    if not kr_ready:
        st.warning(kr_status_message or "한국 데이터가 아직 없습니다.")
    elif latest.empty:
        st.info("조건에 맞는 종목이 없습니다.")
    else:
        options = latest.sort_values("name").apply(lambda r: f"{r['ticker']} · {r['name']}", axis=1).tolist()
        selected = st.selectbox("종목 선택", options)
        code = selected.split(" · ")[0]
        history = kr_data[kr_data["ticker"] == code].sort_values("date").tail(lookback).copy()
        if history.empty:
            st.info("차트 데이터가 없습니다.")
        else:
            name = selected.split(" · ", 1)[1]
            row = latest[latest["ticker"] == code].iloc[0]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("종가", f"{row['close']:,.0f}원", f"{row['change_pct']:.2f}%" if pd.notna(row.get("change_pct")) else None)
            m2.metric("회전율", f"{row['turnover_pct']:.2f}%" if pd.notna(row.get("turnover_pct")) else "-")
            m3.metric("시가총액", f"{row['market_cap'] / 1e8:,.0f}억 원" if pd.notna(row.get("market_cap")) else "-")
            m4.metric("급증 점수", f"{int(row['score'])}/5")
            fig = go.Figure()
            fig.add_trace(
                go.Candlestick(
                    x=history["date"], open=history["open"], high=history["high"],
                    low=history["low"], close=history["close"], name="주가",
                )
            )
            flagged = history[history["vol_signal"].fillna(False)]
            if not flagged.empty:
                fig.add_trace(
                    go.Scatter(
                        x=flagged["date"], y=flagged["high"] * 1.025, mode="markers",
                        name="거래량 급증", marker=dict(symbol="diamond", size=11, color="#7c3aed"),
                        hovertemplate="%{x|%Y-%m-%d}<br>거래량 급증<extra></extra>",
                    )
                )
            fig.update_layout(
                title=f"{name} ({code}) · 최근 {lookback}거래일 · 정규장 종가",
                height=520, xaxis_rangeslider_visible=False, yaxis_title="주가(원)", legend_orientation="h",
            )
            st.plotly_chart(fig, use_container_width=True)
            history_view = history[
                ["date", "close", "volume", "turnover_pct", "avg_volume_20", "volume_ratio", "value", "score", "vol_signal"]
            ].rename(columns={
                "date": "날짜", "close": "종가", "volume": "거래량", "turnover_pct": "회전율(%)",
                "avg_volume_20": "20일 평균 거래량", "volume_ratio": "거래량 배수",
                "value": "거래대금(원)", "score": "점수", "vol_signal": "거래량 급증",
            })
            history_view["회전율(%)"] = pd.to_numeric(history_view["회전율(%)"], errors="coerce").round(2)
            st.dataframe(
                history_view.sort_values("날짜", ascending=False),
                use_container_width=True, hide_index=True,
            )
            st.caption(
                f"기준일 {last_date:%Y-%m-%d} · 이 차트의 마지막 봉은 정규장 종가이며, "
                "거래소 공개 시각(다음 영업일 08:00) 이후에 확인 가능한 값입니다."
            )


# ===========================================================================
# 4) 보유종목 매도 점검 (전일 종가 기준) — v2 기능 그대로
# ===========================================================================
with tab_eod:
    if not kr_ready:
        st.warning(kr_status_message or "한국 데이터가 아직 없습니다.")
    else:
        st.subheader("보유종목 매도 점검 (전일 종가 기준)")
        st.caption(
            "전일 정규장 종가로 점검 항목을 정리합니다. 오늘 장은 아직 열리지 않았거나 진행 중일 수 있으므로, "
            "결과는 '어제까지의 흐름'으로 읽어 주세요. 매도 여부와 주문은 직접 판단하시면 됩니다."
        )
        st.caption(f"📅 {radar.basis_badge(last_date)}")

        positions_key = "eod_positions"
        if positions_key not in st.session_state:
            st.session_state[positions_key] = []
        with st.expander("보유 종목 입력 / 수정", expanded=not st.session_state[positions_key]):
            with st.form("add_eod_position", clear_on_submit=True):
                p1, p2, p3, p4 = st.columns([1.5, 2.2, 1.3, 1.5])
                position_code = p1.text_input("종목코드", max_chars=6, placeholder="예: 020150, 0030R0")
                position_name = p2.text_input("종목명", placeholder="예: 롯데에너지머티리얼즈")
                position_qty = p3.number_input("보유 수량", min_value=0, step=1)
                position_cost = p4.number_input("평균 매입가(원)", min_value=0, step=100)
                submitted = st.form_submit_button("보유 종목 추가")
            if submitted:
                clean_code = radar.normalize_ticker(position_code)
                if clean_code and clean_code != "000000" and position_qty > 0 and position_cost > 0:
                    resolved_name = position_name.strip() or watchlist.get(clean_code, clean_code)
                    updated = [p for p in st.session_state[positions_key] if p["ticker"] != clean_code]
                    updated.append({
                        "ticker": clean_code, "name": resolved_name,
                        "quantity": int(position_qty), "avg_cost": int(position_cost),
                    })
                    st.session_state[positions_key] = updated
                    st.success(f"{resolved_name} 보유 정보를 반영했습니다.")
                    st.rerun()
                else:
                    st.error("종목코드(숫자·영문 6자리), 보유 수량, 평균 매입가를 확인해 주세요.")
            if st.session_state[positions_key]:
                position_options = [f"{p['ticker']} · {p['name']}" for p in st.session_state[positions_key]]
                delete_positions = st.multiselect("보유 목록에서 삭제", position_options, key="delete_eod_positions")
                if delete_positions and st.button("선택한 보유 종목 삭제", key="delete_eod_positions_button"):
                    remove_codes = {x.split(" · ")[0] for x in delete_positions}
                    st.session_state[positions_key] = [
                        p for p in st.session_state[positions_key] if p["ticker"] not in remove_codes
                    ]
                    st.rerun()

        with st.expander("기관·외국인 순매수 자료 올리는 방법", expanded=False):
            st.markdown(
                f"""
                KRX Open API의 일별매매정보에는 **투자자별(기관·외국인) 순매수 항목이 없습니다.**
                필요할 때 아래처럼 직접 내려받은 파일을 올리면 보유종목 점검표에 함께 표시됩니다.

                1. [KRX 정보데이터시스템 → 투자자별 거래실적]({radar.krx_investor_url()}) 에서 기준일을 고르고 CSV를 내려받습니다.
                2. 파일에서 **종목코드(또는 단축코드)** 와 **기관순매수 / 외국인순매수** 열만 남깁니다. 날짜 열은 있어도 됩니다.
                3. 아래에 업로드하면 종목코드로 자동 연결됩니다. 단위(주/백만원)는 원본 그대로 표시합니다.

                - 공식 API가 아니라 **수동 조회 파일**이므로 자동 수집·재배포하지 않습니다.
                - 커뮤니티·종목토론방 글은 신뢰도가 낮고 약관 위험이 있어 이 앱은 수집하지 않습니다.
                """
            )
            if FLOW_TEMPLATE_PATH.exists():
                st.download_button(
                    "수급 업로드 양식(CSV) 내려받기",
                    FLOW_TEMPLATE_PATH.read_bytes(),
                    "수급업로드_양식.csv",
                    "text/csv",
                    key="flow_template_download",
                )

        flow_file = st.file_uploader(
            "기관·외국인 순매수 자료 (선택, CSV/XLSX)",
            type=["csv", "xlsx"],
            key="eod_investor_flow_upload",
            help="종목코드, 기관순매수, 외국인순매수 열이 필요합니다. 날짜 열이 있으면 기준일과 같은 날 자료만 사용합니다.",
        )
        flow_data = pd.DataFrame()
        if flow_file is not None:
            try:
                flow_raw = pd.read_excel(flow_file) if flow_file.name.lower().endswith(".xlsx") else pd.read_csv(flow_file)
                flow_data = radar.normalize_investor_upload(flow_raw)
                if "date" in flow_data and flow_data["date"].notna().any():
                    flow_data = flow_data[flow_data["date"].dt.normalize() == pd.Timestamp(last_date).normalize()]
                if flow_data.empty:
                    st.warning("업로드 자료에서 기준일 데이터가 없습니다. 날짜 열이 있다면 최신 종가일과 같은 날짜인지 확인해 주세요.")
            except Exception as flow_exc:
                st.error(f"수급 자료를 읽지 못했습니다: {flow_exc}")
                flow_data = pd.DataFrame()

        review_codes = {p["ticker"] for p in st.session_state[positions_key]} | set(watchlist)
        review = latest[latest["ticker"].isin(review_codes)].copy()
        held_by_code = {p["ticker"]: p for p in st.session_state[positions_key]}
        if not review.empty:
            for column in ("institution_net", "foreign_net"):
                review[column] = np.nan
            if not flow_data.empty:
                for _, flow_row in flow_data.iterrows():
                    mask = review["ticker"] == flow_row["ticker"]
                    for column in ("institution_net", "foreign_net"):
                        if column in flow_data and mask.any():
                            review.loc[mask, column] = flow_row[column]
            review["매입단가"] = review["ticker"].map({code: p["avg_cost"] for code, p in held_by_code.items()})
            review["보유수량"] = review["ticker"].map({code: p["quantity"] for code, p in held_by_code.items()})
            review["평가손익"] = (review["close"] - review["매입단가"]) * review["보유수량"]
            review["수익률(%)"] = (review["close"] / review["매입단가"] - 1) * 100
            review["점검 항목"] = review["review_level"]
            review["기관 순매수"] = review["institution_net"]
            review["외국인 순매수"] = review["foreign_net"]
            decisions = st.session_state.get("eod_decisions", {})
            notes = st.session_state.get("eod_notes", {})
            review["내 판단"] = review["ticker"].map(lambda code: decisions.get(code) or "미판단")
            review["메모"] = review["ticker"].map(lambda code: notes.get(code) or "")
            review["dart_url"] = review["name"].map(radar.dart_search_url)
            view_columns = [
                "ticker", "name", "close", "change_pct", "turnover_pct", "volume_ratio", "value",
                "ma_5", "close_position", "obv_change_5", "institution_net", "foreign_net",
                "매입단가", "보유수량", "평가손익", "수익률(%)", "review_count", "review_level",
                "내 판단", "메모", "dart_url",
            ]
            table = review[[c for c in view_columns if c in review]].rename(columns={
                "ticker": "종목코드", "name": "종목명", "close": "종가", "change_pct": "등락률(%)",
                "turnover_pct": "회전율(%)", "volume_ratio": "20일 평균 대비 거래량",
                "value": "거래대금(원)", "ma_5": "5일 평균 종가",
                "close_position": "고가-저가 내 종가 위치(0~1)", "obv_change_5": "OBV 5일 변화",
                "institution_net": "기관 순매수", "foreign_net": "외국인 순매수",
                "review_count": "점검 항목 수", "review_level": "기술 점검 결과",
                "dart_url": "DART 공시",
            })
            edited = st.data_editor(
                table,
                use_container_width=True,
                hide_index=True,
                disabled=[c for c in table.columns if c not in ["내 판단", "메모"]],
                column_config={
                    "종가": st.column_config.NumberColumn(format="%d원"),
                    "등락률(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "회전율(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "20일 평균 대비 거래량": st.column_config.NumberColumn(format="%.2fx"),
                    "거래대금(원)": st.column_config.NumberColumn(format="%d"),
                    "5일 평균 종가": st.column_config.NumberColumn(format="%d원"),
                    "고가-저가 내 종가 위치(0~1)": st.column_config.NumberColumn(format="%.2f"),
                    "평가손익": st.column_config.NumberColumn(format="%d원"),
                    "수익률(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "내 판단": st.column_config.SelectboxColumn(options=["미판단", "보유", "일부 매도 검토", "매도 검토", "추가 관찰"]),
                    "메모": st.column_config.TextColumn(),
                    "DART 공시": st.column_config.LinkColumn(display_text="검색"),
                },
                key="eod_review_editor",
            )
            st.session_state["eod_decisions"] = dict(zip(review["ticker"], edited["내 판단"]))
            st.session_state["eod_notes"] = dict(zip(review["ticker"], edited["메모"]))
            st.download_button(
                "보유종목 점검표 CSV 저장",
                edited.to_csv(index=False).encode("utf-8-sig"),
                f"보유종목_매도점검_{last_date:%Y%m%d}.csv",
                "text/csv",
                key="download_eod_review",
            )
            st.markdown("**기술 점검 기준 (전일 종가)**")
            st.caption(
                "5일 평균 종가 아래 · 거래량 1.5배 이상이면서 음봉 · 당일 범위의 하단 30%에서 마감 · OBV 5일 변화 하락. "
                "해당 항목 개수만 표시하며 매도 신호나 주문 권유가 아닙니다."
            )
            st.markdown("**참고 지표**")
            st.caption(
                "OBV는 종가와 거래량으로 산출한 누적 지표입니다. CVD는 체결별 매수·매도 주도 데이터가 필요해 일봉만으로 정확히 계산하지 않습니다. "
                "기관·외국인 순매수는 무료 공식 일봉 API에 없어, 직접 내려받은 파일을 올렸을 때만 표시합니다."
            )
        else:
            st.info("점검 대상이 없습니다. 관심 종목을 추가하거나 보유 종목을 입력해 주세요.")


# ===========================================================================
# 5) 미국 종목 레이더
# ===========================================================================
with tab_us_radar:
    if not us_ready:
        st.warning(f"미국 종목 데이터를 불러오지 못했습니다: {us_error or '데이터 없음'}")
    else:
        st.caption(us_meta.get("latest_day_badge", ""))
        st.caption(
            f"조회 {us_meta.get('requested_at', '-')} · 요청 {us_meta.get('tickers_requested', len(us_tickers))}개 · "
            f"수집 {us_meta.get('tickers_ok', len(us_latest))}개 · 최근 약 60거래일(약 3개월) 일봉 · "
            "출처: Yahoo Finance 무료 공개 데이터(yfinance)"
        )
        if us_meta.get("partial"):
            st.warning(
                "일부 미국 티커 수집이 실패해 목록이 불완전할 수 있습니다: "
                + " / ".join(us_meta.get("failures", [])[-5:])
            )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("기준일 미국 종목", f"{len(us_latest):,}개")
        c2.metric("거래량 급증", f"{int(us_latest['vol_signal'].fillna(False).sum()):,}개")
        c3.metric("급증 조건 충족(거래량+거래대금)", f"{int(us_latest['signal'].fillna(False).sum()):,}개")
        c4.metric("불완전(수집 실패)", f"{len(us_meta.get('failures', [])):,}건")

        u1, u2, u3, u4 = st.columns([1.4, 1.2, 1.2, 1.4])
        with u1:
            us_query = st.text_input("미국 종목명·티커 검색", placeholder="예: NVDA, NVIDIA")
        with u2:
            us_sector_options = sorted(
                {s for s in us_latest["sector"].dropna().astype(str) if s.strip() and s.strip().lower() != "nan"}
            )
            us_sectors = st.multiselect("미국 섹터", us_sector_options, help="비우면 전체.")
        with u3:
            us_sort_key = st.selectbox(
                "미국 정렬 기준",
                ["순위 점수", "수급 점수", "거래량 배수", "거래대금", "등락률", "20일 신고가 대비", "티커"],
            )
        with u4:
            us_signal_only = st.checkbox("거래량 급증 + 거래대금 충족만 보기", value=False)

        us_view = us_latest.copy()
        if us_query.strip():
            needle = us_query.strip().upper()
            us_view = us_view[
                us_view["ticker"].str.upper().str.contains(needle, na=False)
                | us_view["name"].fillna("").str.upper().str.contains(needle, na=False)
                | us_view["sector"].fillna("").str.upper().str.contains(needle, na=False)
            ]
        if us_sectors:
            us_view = us_view[us_view["sector"].isin(us_sectors)]
        if us_signal_only:
            us_view = us_view[us_view["signal"].fillna(False)]

        us_sort_map = {
            "순위 점수": (["rank_score"], [False]),
            "수급 점수": (["score", "rank_score"], [False, False]),
            "거래량 배수": (["volume_ratio"], [False]),
            "거래대금": (["value"], [False]),
            "등락률": (["change_pct"], [False]),
            "20일 신고가 대비": (["position_vs_high20"], [False]),
            "티커": (["ticker"], [True]),
        }
        us_by, us_ascending = us_sort_map[us_sort_key]
        us_view = us_view.sort_values(us_by, ascending=us_ascending, na_position="last")

        st.caption(f"조건에 맞는 미국 종목 {len(us_view):,}개 · 표의 열을 눌러 다시 정렬할 수 있습니다.")
        us_cols = [
            "ticker", "name", "sector", "close", "change_pct", "volume_ratio", "value",
            "rank_score", "score", "close_position", "position_vs_high20", "ma20_gap_pct",
            "why", "market_cap", "yahoo_url", "tradingview_url",
        ]
        us_table = us_view[[c for c in us_cols if c in us_view]].rename(columns={
            "ticker": "티커", "name": "종목명", "sector": "섹터", "close": "종가($)",
            "change_pct": "등락률(%)", "volume_ratio": "거래량 배수", "value": "거래대금($M)",
            "rank_score": "순위 점수", "score": "수급 점수(0~5)",
            "close_position": "종가 강세 위치(0~1)", "position_vs_high20": "20일 신고가 대비(%)",
            "ma20_gap_pct": "20일선 이격(%)", "why": "왜 눈에 띄나",
            "market_cap": "시가총액($B)", "yahoo_url": "Yahoo Finance",
            "tradingview_url": "TradingView",
        })
        if "거래대금($M)" in us_table:
            us_table["거래대금($M)"] = (pd.to_numeric(us_table["거래대금($M)"], errors="coerce") / 1e6).round(1)
        if "시가총액($B)" in us_table:
            us_table["시가총액($B)"] = (pd.to_numeric(us_table["시가총액($B)"], errors="coerce") / 1e9).round(1)
        st.dataframe(
            us_table,
            use_container_width=True,
            hide_index=True,
            height=min(620, 46 + 35 * max(len(us_table), 3)),
            column_config={
                "티커": st.column_config.TextColumn(width="small"),
                "종목명": st.column_config.TextColumn(width="medium"),
                "섹터": st.column_config.TextColumn(width="small"),
                "종가($)": st.column_config.NumberColumn(format="%.2f", width="small"),
                "등락률(%)": st.column_config.NumberColumn(format="%.2f%%", width="small"),
                "거래량 배수": st.column_config.NumberColumn(format="%.2fx", width="small"),
                "거래대금($M)": st.column_config.NumberColumn(format="%.1f", width="small"),
                "순위 점수": st.column_config.NumberColumn(format="%.2f", width="small"),
                "수급 점수(0~5)": st.column_config.NumberColumn(format="%d", width="small"),
                "종가 강세 위치(0~1)": st.column_config.NumberColumn(format="%.2f", width="small"),
                "20일 신고가 대비(%)": st.column_config.NumberColumn(format="%.2f%%", width="small"),
                "20일선 이격(%)": st.column_config.NumberColumn(format="%.2f%%", width="small"),
                "왜 눈에 띄나": st.column_config.TextColumn(width="medium"),
                "시가총액($B)": st.column_config.NumberColumn(format="%.1f", width="small"),
                "Yahoo Finance": st.column_config.LinkColumn(display_text="열기", width="small"),
                "TradingView": st.column_config.LinkColumn(display_text="차트", width="small"),
            },
        )
        us_download = us_view[[c for c in us_cols if c in us_view]].copy()
        us_download["value"] = pd.to_numeric(us_download["value"], errors="coerce").round(0)
        st.download_button(
            "미국 목록 CSV 저장",
            us_download.to_csv(index=False).encode("utf-8-sig"),
            f"미국수급레이더_{us_latest_date:%Y%m%d}.csv",
            "text/csv",
            key="download_us_radar",
        )

        with st.expander("미국 상세 지표 전체 열 보기"):
            us_detail_cols = [
                "ticker", "name", "sector", "is_etf", "volume", "volume_ratio", "value",
                "value_ratio_20", "ma_5", "ma_20", "ma20_gap_pct", "ret_5d", "ret_20d",
                "position_vs_high20", "close_position", "obv_change_5", "score_volume",
                "score_value", "score_trend", "score_close", "signal", "overheat", "overheat_penalty",
            ]
            us_detail = us_view[[c for c in us_detail_cols if c in us_view]].rename(columns={
                "ticker": "티커", "name": "종목명", "sector": "섹터", "is_etf": "ETF",
                "volume": "거래량", "volume_ratio": "거래량 배수", "value": "거래대금($)",
                "value_ratio_20": "거래대금 배수", "ma_5": "MA5($)", "ma_20": "MA20($)",
                "ma20_gap_pct": "20일선 이격(%)", "ret_5d": "5일 등락률(%)", "ret_20d": "20일 등락률(%)",
                "position_vs_high20": "20일 신고가 대비(%)", "close_position": "고가-저가 내 종가 위치(0~1)",
                "obv_change_5": "OBV 5일 변화", "score_volume": "거래량 점수",
                "score_value": "거래대금 점수", "score_trend": "신고가 근접 점수",
                "score_close": "종가 강세 점수", "signal": "급증 조건 충족",
                "overheat": "단기 과열", "overheat_penalty": "과열 감점",
            })
            st.dataframe(
                us_detail,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "거래대금($)": st.column_config.NumberColumn(format="%d"),
                    "거래대금 배수": st.column_config.NumberColumn(format="%.2fx"),
                    "거래량 배수": st.column_config.NumberColumn(format="%.2fx"),
                    "MA5($)": st.column_config.NumberColumn(format="%.2f"),
                    "MA20($)": st.column_config.NumberColumn(format="%.2f"),
                    "20일선 이격(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "5일 등락률(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "20일 등락률(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "20일 신고가 대비(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "고가-저가 내 종가 위치(0~1)": st.column_config.NumberColumn(format="%.2f"),
                    "과열 감점": st.column_config.NumberColumn(format="%.1f"),
                },
            )

        with st.expander("미국 점수와 표시 기준"):
            st.markdown(
                f"""
                - **거래량 급증:** 당일 거래량이 직전 20거래일 평균의 **{volume_multiple:.1f}배 이상** (2점)
                - **거래대금 기준:** 당일 거래대금(종가 × 거래량) **${us_min_value_musd}M 이상** (1점)
                - **20일 신고가 근접/추세:** 종가가 직전 20거래일 최고가 대비 **−3% 이내**(신고가 경신 포함) (1점)
                - **종가 강세:** 당일 고가–저가 범위 상단 30% 안 마감, `(종가−저가)/(고가−저가) ≥ 0.7` (1점)
                - **급증 조건 충족:** 거래량 급증 + 최소 거래대금을 함께 만족
                - **순위 점수**는 수급 점수에 거래량·거래대금 급증 폭, 종가 강세 위치, 20일선 추세를 더하고
                  단기 과열(5일 +15% 또는 20일선 대비 +20% 이상)을 가볍게 감점한 값입니다(최대 약 8점).
                - 거래대금은 `종가 × 거래량` 근사치이며, 시가총액·종목명은 Yahoo Finance에서 best-effort로 가져옵니다
                  (일부 ETF는 시가총액이 없습니다).
                - Yahoo Finance 무료 공개 데이터라 지연·오류가 있을 수 있으며, 투자 자문이 아닙니다.
                """
            )
        st.caption(
            "바로가기: Yahoo Finance(시세·재무), TradingView(차트). 링크는 새 창으로 열리며 앱은 해당 사이트를 자동 수집하지 않습니다."
        )


# ===========================================================================
# 6) 미국 종목 차트
# ===========================================================================
with tab_us_chart:
    if not us_ready:
        st.warning(f"미국 종목 데이터를 불러오지 못했습니다: {us_error or '데이터 없음'}")
    elif us_latest.empty:
        st.info("표시할 미국 종목이 없습니다.")
    else:
        us_options = (
            us_latest.assign(label=us_latest["ticker"] + " · " + us_latest["name"])
            .sort_values("ticker")["label"]
            .tolist()
        )
        us_selected = st.selectbox("미국 종목 선택", us_options, key="us_chart_select")
        us_code, us_name = us_selected.split(" · ", 1)
        us_history = us_data[us_data["ticker"] == us_code].sort_values("date").tail(lookback).copy()
        if us_history.empty:
            st.info("차트 데이터가 없습니다.")
        else:
            us_row = us_latest[us_latest["ticker"] == us_code].iloc[0]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "종가($)",
                f"${us_row['close']:,.2f}",
                f"{us_row['change_pct']:+.2f}%" if pd.notna(us_row.get("change_pct")) else None,
            )
            m2.metric(
                "거래량 배수",
                f"{us_row['volume_ratio']:.2f}배" if pd.notna(us_row.get("volume_ratio")) else "-",
            )
            m3.metric(
                "시가총액",
                f"${us_row['market_cap'] / 1e9:,.1f}B" if pd.notna(us_row.get("market_cap")) else "-",
            )
            m4.metric("수급 점수", f"{int(us_row['score'])}/5")

            fig = make_subplots(
                rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.72, 0.28]
            )
            fig.add_trace(
                go.Candlestick(
                    x=us_history["date"], open=us_history["open"], high=us_history["high"],
                    low=us_history["low"], close=us_history["close"], name="주가",
                    increasing_line_color="#ef4444", decreasing_line_color="#3b82f6",
                ),
                row=1, col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=us_history["date"], y=us_history["ma_5"], mode="lines", name="MA5",
                    line=dict(width=1.2, color="#f59e0b"),
                ),
                row=1, col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=us_history["date"], y=us_history["ma_20"], mode="lines", name="MA20",
                    line=dict(width=1.2, color="#10b981"),
                ),
                row=1, col=1,
            )
            flagged = us_history[us_history["vol_signal"].fillna(False)]
            if not flagged.empty:
                fig.add_trace(
                    go.Scatter(
                        x=flagged["date"], y=flagged["high"] * 1.02, mode="markers",
                        name="거래량 급증", marker=dict(symbol="diamond", size=12, color="#7c3aed"),
                        hovertemplate="%{x|%Y-%m-%d}<br>거래량 급증<extra></extra>",
                    ),
                    row=1, col=1,
                )
            spike_flags = us_history["vol_signal"].fillna(False).astype(bool).tolist()
            bar_colors = ["#7c3aed" if flag else "#94a3b8" for flag in spike_flags]
            fig.add_trace(
                go.Bar(
                    x=us_history["date"], y=us_history["volume"], marker_color=bar_colors, name="거래량",
                ),
                row=2, col=1,
            )
            fig.update_layout(
                title=f"{us_name} ({us_code}) · 최근 {len(us_history)}거래일 · 미국 정규장 종가 (USD)",
                height=640, xaxis_rangeslider_visible=False, legend_orientation="h",
                margin=dict(t=64, b=30, l=10, r=10),
            )
            fig.update_yaxes(title_text="주가(USD)", row=1, col=1)
            fig.update_yaxes(title_text="거래량", row=2, col=1)
            st.plotly_chart(fig, use_container_width=True)

            history_view = us_history[
                ["date", "open", "high", "low", "close", "volume", "avg_volume_20", "volume_ratio",
                 "value", "score", "vol_signal"]
            ].rename(columns={
                "date": "날짜", "open": "시가($)", "high": "고가($)", "low": "저가($)", "close": "종가($)",
                "volume": "거래량", "avg_volume_20": "20일 평균 거래량", "volume_ratio": "거래량 배수",
                "value": "거래대금($M)", "score": "점수", "vol_signal": "거래량 급증",
            })
            history_view["거래대금($M)"] = (pd.to_numeric(history_view["거래대금($M)"], errors="coerce") / 1e6).round(1)
            st.dataframe(
                history_view.sort_values("날짜", ascending=False),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "시가($)": st.column_config.NumberColumn(format="%.2f"),
                    "고가($)": st.column_config.NumberColumn(format="%.2f"),
                    "저가($)": st.column_config.NumberColumn(format="%.2f"),
                    "종가($)": st.column_config.NumberColumn(format="%.2f"),
                    "거래량 배수": st.column_config.NumberColumn(format="%.2fx"),
                    "거래대금($M)": st.column_config.NumberColumn(format="%.1f"),
                },
            )
            st.markdown(
                f"[Yahoo Finance]({us_row['yahoo_url']}) · [TradingView]({us_row['tradingview_url']})"
            )
            st.caption(
                f"기준일 {us_latest_date:%Y-%m-%d} · Yahoo Finance 무료 공개 데이터 · 미국 정규장 종가 기준"
                "(진행 중인 당일 봉 제외) · 보라색 막대·◆ 표시는 거래량 급증 봉입니다."
            )


# ===========================================================================
# 관심 종목 (한국) 관리 — 첫 화면을 가리지 않도록 접힘 구역으로 아래에 둔다
# ===========================================================================
with st.expander("⭐ 관심 종목 (한국) 관리", expanded=False):
    st.caption(
        "종목코드를 등록하면 가격·시가총액 조건 밖의 종목도 함께 추적합니다. "
        "관심 종목은 watchlist.json에 저장되며(숫자·영문 6자리 코드 모두 지원), "
        "KRX 인증키가 없을 때는 6자리 숫자 코드도 한국 Top 5 유니버스에 함께 포함됩니다."
    )
    add_col1, add_col2, add_col3 = st.columns([2, 3, 1])
    with add_col1:
        new_ticker = st.text_input("종목코드", placeholder="예: 020150, 0030R0", max_chars=6)
    with add_col2:
        new_name = st.text_input("종목명(선택)", placeholder="예: 롯데에너지머티리얼즈")
    with add_col3:
        st.write("")
        st.write("")
        if st.button("추가", use_container_width=True):
            code = radar.normalize_ticker(new_ticker)
            if code and code != "000000":
                watchlist[code] = new_name.strip() or code
                save_watchlist(watchlist)
                st.success(f"{watchlist[code]}를 관심 종목에 추가했습니다.")
                st.rerun()
            else:
                st.error("종목코드 6자리를 입력해 주세요. 숫자 또는 영문 6자리(예: 020150, 0030R0)입니다.")
    if watchlist:
        remove = st.multiselect("관심 종목 삭제", [f"{code} · {name}" for code, name in watchlist.items()])
        if remove and st.button("선택 종목 삭제"):
            for label in remove:
                watchlist.pop(label.split(" · ")[0], None)
            save_watchlist(watchlist)
            st.rerun()


st.divider()
st.caption(
    "**출처: 한국거래소(KRX) 통계정보 · Yahoo Finance (yfinance)** · KRX Open API 일별매매정보(KOSPI·KOSDAQ) · "
    "미국 일봉·한국 보완 스캔(대표 50종목)은 Yahoo Finance 무료 공개 데이터(공식 KRX 아님)"
)
st.caption(
    "비상업 목적 개인 사용 · 제3자 제공 및 재배포 금지 · 투자 판단의 최종 책임은 사용자에게 있습니다. "
    "이 앱은 매수 주체·매집 여부를 확정하지 않으며 투자 자문·수익 보장이 아닙니다."
)
