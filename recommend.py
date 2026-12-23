"""자동 포착 추천 공통 로직 (한국·미국).

- 수급 점수(0~5)는 시장별 모듈(`core.add_signals` / `us_market.add_us_signals`)이 계산한다.
- 이 모듈은 그 점수를 바탕으로 **자동 추천 순위 점수(rank_score)**, **시그널 배지**,
  **'왜 뽑혔나' 한 줄 근거**, **'주의 포인트' 문구**, **Top N 선정**을 담당한다.
- Streamlit에 의존하지 않으므로 pytest로 그대로 검증한다.

순위 점수 (공개 산식)
  rank_score = 수급 점수(0~5)
               + 거래량 급증 폭 min(volume_ratio, 5) / 5 * 1.0      (최대 +1.0)
               + 거래대금 급증 폭 min(value_ratio_20, 5) / 5 * 1.0   (최대 +1.0)
               + 종가 강세 위치 close_position(0~1) * 0.5            (최대 +0.5)
               + 20일선 추세: 종가 > 20일선 +0.25, 5일선도 위면 +0.5
               - 단기 과열 감점: 5일 +15% 또는 20일선 대비 +20% 이상 -0.5,
                                 5일 +25% 또는 20일선 대비 +30% 이상 -1.0

시그널 배지 (규칙 기반)
  - 단기 과열 주의: 위 과열 조건에 해당
  - 관심·분할 검토: 수급 점수 3점 이상 + 20일선 위 + 종가 위치 0.5 이상 (과열 아님)
  - 추세 확인 대기: 그 밖의 경우
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SIGNAL_WATCH = "관심·분할 검토"
SIGNAL_OVERHEAT = "단기 과열 주의"
SIGNAL_WAIT = "추세 확인 대기"

OVERHEAT_RET5 = 15.0
OVERHEAT_GAP20 = 20.0
SEVERE_RET5 = 25.0
SEVERE_GAP20 = 30.0


def _f(value) -> float:
    """숫자로 변환. 비었거나 숫자가 아니면 NaN."""
    try:
        if value is None:
            return float("nan")
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _truthy(value) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return bool(value)


def usd_compact(value) -> str:
    """달러 금액을 읽기 쉬운 단위로 ($1.23B, $456.7M)."""
    number = _f(value)
    if pd.isna(number):
        return "-"
    magnitude = abs(number)
    if magnitude >= 1e12:
        return f"${number / 1e12:,.2f}T"
    if magnitude >= 1e9:
        return f"${number / 1e9:,.2f}B"
    if magnitude >= 1e6:
        return f"${number / 1e6:,.1f}M"
    if magnitude >= 1e3:
        return f"${number / 1e3:,.1f}K"
    return f"${number:,.0f}"


def _num_col(df: pd.DataFrame, name: str) -> pd.Series:
    """숫자 열을 Series로 꺼낸다(열이 없으면 전부 NaN)."""
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def attach_recommend_fields(df: pd.DataFrame) -> pd.DataFrame:
    """자동 추천에 필요한 파생 필드(ma20_gap_pct·overheat·trend_bonus·rank_score)를 붙인다."""
    out = df.copy()
    close = _num_col(out, "close")
    ma_20 = _num_col(out, "ma_20")
    ma_5 = _num_col(out, "ma_5")

    out["ma20_gap_pct"] = (close / ma_20.replace(0, np.nan) - 1) * 100
    out["close_position"] = _num_col(out, "close_position")
    ret_5d = _num_col(out, "ret_5d")
    volume_ratio = _num_col(out, "volume_ratio")
    value_ratio = _num_col(out, "value_ratio_20")
    score = _num_col(out, "score").fillna(0)

    above_ma20 = (close > ma_20).fillna(False)
    above_both = (above_ma20 & (ma_5 > ma_20).fillna(False)).fillna(False)
    out["trend_bonus"] = np.where(above_both, 0.5, np.where(above_ma20, 0.25, 0.0))

    overheat = ((ret_5d >= OVERHEAT_RET5) | (out["ma20_gap_pct"] >= OVERHEAT_GAP20)).fillna(False)
    severe = ((ret_5d >= SEVERE_RET5) | (out["ma20_gap_pct"] >= SEVERE_GAP20)).fillna(False)
    out["overheat"] = overheat.astype(bool)
    out["overheat_penalty"] = np.select([severe, overheat], [1.0, 0.5], default=0.0).astype(float)

    out["rank_score"] = (
        score
        + volume_ratio.clip(lower=0, upper=5).fillna(0) / 5.0 * 1.0
        + value_ratio.clip(lower=0, upper=5).fillna(0) / 5.0 * 1.0
        + out["close_position"].clip(lower=0, upper=1).fillna(0) * 0.5
        + out["trend_bonus"]
        - out["overheat_penalty"]
    ).round(2)
    return out


def signal_badge(row: pd.Series) -> str:
    """규칙 기반 시그널 배지: 관심·분할 검토 / 단기 과열 주의 / 추세 확인 대기."""
    if _truthy(row.get("overheat")):
        return SIGNAL_OVERHEAT
    score = _f(row.get("score"))
    close = _f(row.get("close"))
    ma_20 = _f(row.get("ma_20"))
    position = _f(row.get("close_position"))
    above_ma20 = pd.notna(close) and pd.notna(ma_20) and close > ma_20
    if pd.notna(score) and score >= 3 and above_ma20 and (pd.isna(position) or position >= 0.5):
        return SIGNAL_WATCH
    return SIGNAL_WAIT


def pick_reason(row: pd.Series, market: str = "US") -> str:
    """'왜 뽑혔나' 한 줄 정량 근거."""
    parts: list[str] = []

    ratio = _f(row.get("volume_ratio"))
    if pd.notna(ratio):
        parts.append(f"거래량 {ratio:.1f}배")

    value = _f(row.get("value"))
    value_ratio = _f(row.get("value_ratio_20"))
    if pd.notna(value) and value > 0:
        if market == "US":
            text = f"거래대금 {usd_compact(value)}"
        else:
            text = f"거래대금 {value / 1e8:,.0f}억"
        if pd.notna(value_ratio) and value_ratio >= 1.2:
            text += f" ({value_ratio:.1f}배)"
        parts.append(text)

    if market == "KR":
        turnover = _f(row.get("turnover_pct"))
        if pd.notna(turnover):
            parts.append(f"회전율 {turnover:.1f}%")

    position = _f(row.get("close_position"))
    if pd.notna(position):
        pct = position * 100
        if position >= 0.7:
            parts.append(f"종가 고가권({pct:.0f}%)")
        elif position <= 0.3:
            parts.append(f"종가 저가권({pct:.0f}%)")
        else:
            parts.append(f"종가 범위 {pct:.0f}%")

    gap = _f(row.get("ma20_gap_pct"))
    if pd.notna(gap):
        if gap >= 0:
            parts.append(f"20일선 상회({gap:+.1f}%)")
        else:
            parts.append(f"20일선 하회({gap:.1f}%)")

    vs_high = _f(row.get("position_vs_high20"))
    if pd.notna(vs_high):
        if vs_high >= 0:
            parts.append("20일 신고가 경신")
        else:
            parts.append(f"20일 신고가 {vs_high:.1f}%")

    if not parts:
        return "뚜렷한 이상 징후 없음"
    return " · ".join(parts)


def warning_points(row: pd.Series, market: str = "US") -> str:
    """'주의 포인트' 문구(규칙 기반). 특이 사항이 없으면 안내 문구."""
    points: list[str] = []

    ret_5d = _f(row.get("ret_5d"))
    gap = _f(row.get("ma20_gap_pct"))
    close = _f(row.get("close"))
    ma_20 = _f(row.get("ma_20"))
    position = _f(row.get("close_position"))
    ratio = _f(row.get("volume_ratio"))
    vs_high = _f(row.get("position_vs_high20"))
    ret_20d = _f(row.get("ret_20d"))

    if pd.notna(ret_5d) and ret_5d >= OVERHEAT_RET5:
        points.append(f"최근 5일 {ret_5d:+.1f}% 급등 — 추격 매수 주의")
    if pd.notna(gap) and gap >= OVERHEAT_GAP20:
        points.append(f"20일선 대비 {gap:+.1f}% — 단기 과열 구간")
    if pd.notna(close) and pd.notna(ma_20) and close < ma_20:
        if pd.notna(gap):
            points.append(f"20일선 아래({gap:+.1f}%) — 추세 확인 필요")
        else:
            points.append("20일선 아래 — 추세 확인 필요")
    if pd.notna(position) and position <= 0.3:
        points.append(f"종가가 당일 범위 하단({position * 100:.0f}%) — 윗꼬리·매도 압력 가능")
    if pd.notna(ratio) and ratio >= 4:
        points.append(f"거래량 {ratio:.1f}배 급증 — 재료 소멸 뒤 변동성 확대 가능")
    if pd.notna(vs_high) and vs_high >= 0 and pd.notna(ret_20d) and ret_20d >= 30:
        points.append(f"20일 {ret_20d:+.1f}% — 신고가 부근 과열 주의")

    if not points:
        return "지표상 뚜렷한 주의 신호 없음(정량 기준)"
    return " · ".join(points)


def build_top_picks(
    df: pd.DataFrame,
    n: int = 5,
    market: str = "US",
    min_value: float | None = None,
) -> pd.DataFrame:
    """자동 추천 Top N을 선정해 rank·badge·reason·warning 열을 붙여 돌려준다.

    후보 조건: 종가·거래량 > 0, 20일 평균 거래량(volume_ratio) 계산 가능,
    min_value 이상의 당일 거래대금(유동성).
    """
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if "rank_score" not in out.columns:
        out = attach_recommend_fields(out)

    close = _num_col(out, "close")
    volume = _num_col(out, "volume")
    value = _num_col(out, "value")
    ratio = _num_col(out, "volume_ratio")
    score = _num_col(out, "score")
    rank_score = _num_col(out, "rank_score")

    mask = (
        close.fillna(0).gt(0)
        & volume.fillna(0).gt(0)
        & ratio.notna()
        & score.notna()
        & rank_score.notna()
    )
    if min_value is not None:
        mask &= value.fillna(0) >= float(min_value)
    out = out[mask]
    if out.empty:
        return out

    out = out.assign(_volume_ratio_num=ratio[mask])
    out = out.sort_values(
        ["rank_score", "score", "_volume_ratio_num"],
        ascending=[False, False, False],
        na_position="last",
    ).head(n).copy()
    out = out.drop(columns=["_volume_ratio_num"]).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    out["badge"] = out.apply(signal_badge, axis=1)
    out["reason"] = out.apply(lambda row: pick_reason(row, market=market), axis=1)
    out["warning"] = out.apply(lambda row: warning_points(row, market=market), axis=1)
    return out
