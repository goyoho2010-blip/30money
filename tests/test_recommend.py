"""자동 포착 추천 공통 로직 테스트: 순위 점수·배지·이유·주의 포인트·Top N 선정."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import recommend


def base_row(**overrides) -> pd.Series:
    row = {
        "ticker": "NVDA",
        "name": "NVIDIA",
        "close": 120.0,
        "open": 119.0,
        "high": 121.0,
        "low": 118.0,
        "volume": 50_000_000,
        "volume_ratio": 2.4,
        "value": 6_000_000_000.0,
        "value_ratio_20": 1.8,
        "turnover_pct": 1.2,
        "close_position": 0.88,
        "position_vs_high20": -1.2,
        "ma_5": 117.0,
        "ma_20": 110.0,
        "ret_5d": 5.0,
        "ret_20d": 12.0,
        "score": 4,
    }
    row.update(overrides)
    return pd.Series(row)


def test_attach_recommend_fields_rank_score_and_overheat():
    df = pd.DataFrame([
        base_row(ticker="A").to_dict(),
        base_row(ticker="B", ret_5d=30.0).to_dict(),
    ])
    out = recommend.attach_recommend_fields(df)

    assert out.loc[0, "ma20_gap_pct"] == pytest.approx((120 / 110 - 1) * 100, abs=1e-6)
    assert bool(out.loc[0, "overheat"]) is False
    assert bool(out.loc[1, "overheat"]) is True
    assert out.loc[1, "overheat_penalty"] == 1.0

    # 산식 검산: 4 + 2.4/5 + 1.8/5 + 0.88*0.5 + 0.5(20일선·5일선 위) - 0
    expected = 4 + 2.4 / 5 + 1.8 / 5 + 0.88 * 0.5 + 0.5
    assert out.loc[0, "rank_score"] == pytest.approx(round(expected, 2))
    assert out.loc[0, "rank_score"] > out.loc[1, "rank_score"]


def test_rank_score_trend_bonus_and_below_ma20():
    above_both = recommend.attach_recommend_fields(pd.DataFrame([base_row().to_dict()])).iloc[0]
    above_only = recommend.attach_recommend_fields(
        pd.DataFrame([base_row(ma_5=109.0, ma_20=110.0, close=120.0).to_dict()])
    ).iloc[0]
    below = recommend.attach_recommend_fields(
        pd.DataFrame([base_row(close=100.0, ma_5=104.0, ma_20=110.0).to_dict()])
    ).iloc[0]

    assert above_both["trend_bonus"] == 0.5
    assert above_only["trend_bonus"] == 0.25
    assert below["trend_bonus"] == 0.0
    assert below["ma20_gap_pct"] == pytest.approx((100 / 110 - 1) * 100)
    assert above_both["rank_score"] > above_only["rank_score"] > below["rank_score"]


def test_signal_badge_rules():
    assert recommend.signal_badge(base_row(overheat=True)) == recommend.SIGNAL_OVERHEAT
    assert (
        recommend.signal_badge(base_row(score=4, close=120, ma_20=110, close_position=0.8))
        == recommend.SIGNAL_WATCH
    )
    assert recommend.signal_badge(base_row(score=2)) == recommend.SIGNAL_WAIT
    assert recommend.signal_badge(base_row(score=4, close=100, ma_20=110)) == recommend.SIGNAL_WAIT
    assert recommend.signal_badge(base_row(score=4, close_position=0.2)) == recommend.SIGNAL_WAIT
    # 과열이면 점수가 높아도 과열 배지
    assert (
        recommend.signal_badge(base_row(score=5, overheat=True, close_position=0.9))
        == recommend.SIGNAL_OVERHEAT
    )


def test_pick_reason_us_contains_quant_basis():
    row = base_row(ma20_gap_pct=(120 / 110 - 1) * 100)
    text = recommend.pick_reason(row, market="US")
    assert "거래량 2.4배" in text
    assert "거래대금 $6.00B" in text
    assert "(1.8배)" in text
    assert "종가 고가권(88%)" in text
    assert "20일선 상회" in text
    assert "20일 신고가 -1.2%" in text


def test_pick_reason_kr_uses_won_and_turnover():
    row = base_row(value=35_000_000_000.0, turnover_pct=3.2, ma20_gap_pct=9.1, position_vs_high20=0.4)
    text = recommend.pick_reason(row, market="KR")
    assert "거래대금 350억" in text
    assert "회전율 3.2%" in text
    assert "20일 신고가 경신" in text
    assert "$" not in text


def test_pick_reason_empty_when_no_metrics():
    row = pd.Series({"ticker": "X"})
    assert recommend.pick_reason(row, market="US") == "뚜렷한 이상 징후 없음"


def test_warning_points_rules():
    hot = base_row(ret_5d=18.0, ma20_gap_pct=22.0, volume_ratio=5.0)
    text = recommend.warning_points(hot)
    assert "최근 5일 +18.0% 급등 — 추격 매수 주의" in text
    assert "20일선 대비 +22.0% — 단기 과열 구간" in text
    assert "거래량 5.0배 급증" in text

    below = base_row(close=100.0, ma_20=110.0, ma20_gap_pct=-9.1, close_position=0.1, ret_5d=-3.0)
    text_below = recommend.warning_points(below)
    assert "20일선 아래(-9.1%) — 추세 확인 필요" in text_below
    assert "종가가 당일 범위 하단(10%) — 윗꼬리·매도 압력 가능" in text_below

    calm = base_row()
    assert recommend.warning_points(calm) == "지표상 뚜렷한 주의 신호 없음(정량 기준)"


def test_build_top_picks_ranks_limits_and_excludes_low_liquidity():
    rows = []
    for i, (vr, score, value) in enumerate([
        (1.1, 1, 1e9),
        (3.5, 4, 1e9),
        (0.8, 2, 1e9),
        (2.4, 4, 1e9),
        (1.5, 3, 1e9),
        (0.5, 0, 1e9),
        (2.0, 5, 1e6),  # 거래대금 미달 → 제외
    ]):
        rows.append(
            base_row(
                ticker=f"T{i}", volume_ratio=vr, score=score, value=value,
                close_position=0.8, close=120.0, ma_5=117.0, ma_20=110.0, ret_5d=3.0,
            ).to_dict()
        )
    df = pd.DataFrame(rows)
    picks = recommend.build_top_picks(df, n=5, market="US", min_value=5e6)

    assert list(picks["rank"]) == [1, 2, 3, 4, 5]
    assert "T6" not in set(picks["ticker"])  # 거래대금 미달 제외
    assert picks.loc[0, "ticker"] == "T1"     # 수급 점수 최고
    assert picks["rank_score"].is_monotonic_decreasing
    for col in ("badge", "reason", "warning"):
        assert col in picks.columns
    assert picks.loc[picks["ticker"] == "T3", "badge"].iloc[0] == recommend.SIGNAL_WATCH
    assert picks.loc[picks["ticker"] == "T2", "badge"].iloc[0] == recommend.SIGNAL_WAIT


def test_build_top_picks_requires_volume_ratio_and_handles_empty():
    df = pd.DataFrame([base_row(ticker="X", volume_ratio=np.nan).to_dict()])
    assert recommend.build_top_picks(df).empty
    assert recommend.build_top_picks(pd.DataFrame()).empty


def test_build_top_picks_attaches_fields_if_missing():
    row = base_row(ticker="Z").to_dict()
    row.pop("ma_5")
    row.pop("ma_20")
    df = pd.DataFrame([row])
    picks = recommend.build_top_picks(df, n=5, market="US")
    assert len(picks) == 1
    assert picks.loc[0, "rank"] == 1


def test_usd_compact():
    assert recommend.usd_compact(1.23e9) == "$1.23B"
    assert recommend.usd_compact(4.56e7) == "$45.6M"
    assert recommend.usd_compact(2.5e12) == "$2.50T"
    assert recommend.usd_compact(None) == "-"
    assert recommend.usd_compact(float("nan")) == "-"
