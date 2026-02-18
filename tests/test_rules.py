"""Tests for the rule-based prediction model."""

from src.model.rules import RiskLevel, predict


def test_warm_day_is_safe():
    result = predict(temp=10.0, humidity=50.0, dew_point=2.0, wind=10.0, precip=0.0)
    assert result.risk_level == RiskLevel.SAFE


def test_above_caution_threshold_is_safe():
    result = predict(temp=3.0, humidity=80.0, dew_point=1.0, wind=10.0, precip=0.0)
    assert result.risk_level == RiskLevel.SAFE


def test_freezing_and_cold_commute_is_dangerous():
    result = predict(temp=-2.0, humidity=90.0, dew_point=-2.5, wind=3.0, precip=0.0, temp_commute=-1.0)
    assert result.risk_level == RiskLevel.DANGEROUS


def test_cold_overnight_warm_commute_is_caution():
    result = predict(temp=0.5, humidity=80.0, dew_point=-1.0, wind=8.0, precip=0.0, temp_commute=2.0)
    assert result.risk_level == RiskLevel.CAUTION


def test_marginal_cold_is_caution():
    result = predict(temp=2.0, humidity=80.0, dew_point=0.0, wind=8.0, precip=0.0)
    assert result.risk_level == RiskLevel.CAUTION


def test_cold_with_heavy_precip_not_dangerous():
    result = predict(temp=-1.0, humidity=90.0, dew_point=-2.0, wind=5.0, precip=10.0, temp_commute=0.0)
    assert result.risk_level != RiskLevel.DANGEROUS


def test_cold_but_dry_reduces_to_caution():
    result = predict(temp=0.5, humidity=45.0, dew_point=-8.0, wind=5.0, precip=0.0, temp_commute=1.0)
    assert result.risk_level == RiskLevel.CAUTION


def test_prediction_has_reasoning():
    result = predict(temp=-1.0, humidity=85.0, dew_point=-2.0, wind=5.0, precip=0.0)
    assert len(result.reasoning) > 0
    assert "°C" in result.reasoning


def test_commute_temp_optional():
    # Should work without commute temp, using overnight low as fallback
    result = predict(temp=-2.0, humidity=90.0, dew_point=-3.0, wind=5.0, precip=0.0)
    assert result.risk_level == RiskLevel.DANGEROUS
