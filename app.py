from __future__ import annotations

import hmac
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core as radar


APP_DIR = Path(__file__).resolve().parent
WATCHLIST_PATH = APP_DIR / "watchlist.json"
FLOW_TEMPLATE_PATH = APP_DIR / "장마감_수급업로드_양식.csv"
MAX_PRICE = 30_000
LOW_PRICE_CEILING = 10_000

st.set_page_config(page_title="수급 흔적 레이더 v2", page_icon="🔎", layout="wide")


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
def load_market_data(days: int, api_key: str) -> tuple[pd.DataFrame, dict]:
    """KRX 자동 조회 결과를 30분 캐시한다(Streamlit 재실행마다 재호출 방지)."""
    return radar.fetch_krx_history(days, api_key)


st.title("🔎 수급 흔적 레이더 v2")
st.caption(
    "거래량·거래대금·회전율·주가 흐름에서 이상 징후 후보를 찾습니다. "
    "실제 매수 주체나 매집 여부를 확정하는 기능은 아닙니다."
)
st.info(
    "**자료 공개 시각 안내** · 한국거래소(KRX) Open API의 일별매매정보는 **전일 자료를 다음 영업일 오전 8시**에 공개합니다. "
    "그래서 이 앱이 보여 주는 '오늘의 최신'은 **전일 정규장(15:30) 종가**입니다. "
    "장중 실시간 시세와 당일 종가는 무료 공식 경로로 제공되지 않습니다.",
    icon="🕗",
)

with st.sidebar:
    if st.button("로그아웃", use_container_width=True):
        st.session_state.pop("app_authenticated", None)
        st.rerun()

    st.header("검색 조건")
    source = st.radio(
        "데이터 입력",
        ["시장 자동 조회", "CSV/XLSX 업로드"],
        help="자동 조회는 한국거래소 KRX Open API의 승인된 인증키를 사용합니다.",
    )
    lookback = st.slider("차트·검색 기간(거래일)", 30, 90, 60, 5)
    volume_multiple = st.slider("거래량 급증 기준(20일 평균 대비)", 1.5, 5.0, 2.0, 0.5)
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

    if st.button("🔄 데이터 새로고침", use_container_width=True):
        load_market_data.clear()
        st.session_state.pop("krx_meta", None)
        st.rerun()

    with st.expander("자료 시점·약관 안내", expanded=False):
        st.markdown(
            """
            - KRX Open API 일별매매정보는 **전일 자료를 다음 영업일 08:00**에 공개합니다.
              그 전에 앱을 열면 그보다 하루 전 자료가 기준이 됩니다.
            - 2026-09-14부터 KRX 애프터마켓(16~20시)이 운영되지만, 이 앱의 '종가'는 **정규장 15:30 종가**입니다.
            - 호출 한도는 인증키당 1일 10,000회이며, 앱은 필요한 날짜만 조회합니다.
            - KRX 자료는 **비상업 목적 개인 사용**만 허용되고 **제3자 제공·재배포가 금지**됩니다.
              받은 원천 데이터를 저장소나 공개 화면에 그대로 올리지 마세요.
            """
        )

st.subheader("관심 종목")
watchlist = load_watchlist()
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
else:
    st.caption(
        "종목코드를 등록하면 가격·시가총액 조건 밖의 종목도 함께 추적합니다. "
        "관심 종목은 이 프로그램 폴더의 watchlist.json에 저장됩니다(숫자·영문 6자리 코드 모두 지원)."
    )

meta: dict = {}
try:
    if source == "시장 자동 조회":
        if not api_key:
            st.warning(
                "자동 전 종목 조회에는 KRX Open API 인증키가 필요합니다. KRX Data Marketplace에서 인증키와 "
                "‘유가증권 일별매매정보’, ‘코스닥 일별매매정보’ API 사용 승인을 먼저 받아 주세요. "
                "신청 전에도 CSV/XLSX 업로드 분석은 사용할 수 있습니다."
            )
            st.stop()
        with st.spinner("전일까지의 시장 데이터를 가져오는 중입니다. 첫 조회는 시간이 걸릴 수 있습니다."):
            data, meta = load_market_data(lookback, api_key)
        st.session_state["krx_meta"] = meta
        st.success(f"자료 {meta['sessions']}거래일 · {', '.join(meta['markets'])} 수집 완료")
    elif uploaded is None:
        st.info(
            "CSV 또는 XLSX 파일을 올려 주세요. 필수 열은 날짜·종목코드·시가·고가·저가·종가·거래량이고, "
            "소속부·상장주식수·시가총액 열이 있으면 회전율과 시가총액도 계산합니다."
        )
        st.stop()
    else:
        if uploaded.name.lower().endswith(".xlsx"):
            data = radar.normalize_upload(pd.read_excel(uploaded))
        else:
            data = radar.normalize_upload(pd.read_csv(uploaded))
        meta = {"source": "upload", "filename": uploaded.name}

    if data.empty:
        st.warning("표시할 데이터가 없습니다.")
        st.stop()

    data = radar.add_signals(data, float(volume_multiple), int(min_value_eok * 100_000_000), float(turnover_threshold))
    last_date = data["date"].max()

    if source == "시장 자동 조회":
        st.info(f"📅 **{meta['latest_day_badge']}**")
        st.caption(
            f"자료 공개 {meta['published_at']} · 조회 {meta['requested_at']} · "
            "정규장 종가 기준(애프터마켓 16~20시 제외) · 차트는 최근 "
            f"{lookback}거래일"
        )
        if meta.get("partial"):
            st.warning(
                "일부 시장·날짜 수집이 실패해 후보 목록이 불완전할 수 있습니다: "
                + " / ".join(meta["failures"][-5:])
            )
    else:
        st.info(
            f"📅 **기준일 {last_date:%Y-%m-%d}({radar.WEEKDAYS_KO[last_date.weekday()]}) 종가 · 업로드 파일: {meta.get('filename', '-')}**"
        )
        st.caption("업로드 파일은 조회 시점의 자료입니다. 최신 여부는 파일을 만든 곳에서 확인해 주세요.")

    latest = data[data["date"] == last_date].copy()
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

    tab1, tab2, tab3 = st.tabs(["종목 레이더", "종목별 차트", "보유종목 매도 점검 (전일 종가 기준)"])

    with tab1:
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

    with tab2:
        if latest.empty:
            st.info("조건에 맞는 종목이 없습니다.")
        else:
            options = latest.sort_values("name").apply(lambda r: f"{r['ticker']} · {r['name']}", axis=1).tolist()
            selected = st.selectbox("종목 선택", options)
            code = selected.split(" · ")[0]
            history = data[data["ticker"] == code].sort_values("date").tail(lookback).copy()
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

    with tab3:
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
except Exception as exc:
    st.error(f"데이터 처리 중 문제가 생겼습니다: {exc}")
    st.info("자동 조회가 막히면 CSV/XLSX 업로드로 분석할 수 있습니다. 인증키가 미승인 상태라면 KRX 승인 후 다시 시도해 주세요.")

st.divider()
st.caption(
    "**출처: 한국거래소(KRX) 통계정보** · KRX Open API 일별매매정보(KOSPI·KOSDAQ) · 기준일 표기 참조"
)
st.caption(
    "비상업 목적 개인 사용 · 제3자 제공 및 재배포 금지 · 투자 판단의 최종 책임은 사용자에게 있습니다. "
    "이 앱은 매수 주체·매집 여부를 확정하지 않습니다."
)
