import pytest

from trading.eval.costs import Order, zerodha_intraday_costs


def test_round_trip_matches_the_zerodha_schedule(config):
    """₹50,000 buy and ₹50,000 sell, no slippage.

    Brokerage ₹15 a side, STT ₹12.50 on the sell, NSE exchange ₹3.07, SEBI ₹0.10,
    stamp ₹1.50 on the buy, GST 18% of brokerage + exchange + SEBI. Total ₹53.1406.
    """
    config["costs"]["slippage_bps"] = 0
    buy = zerodha_intraday_costs(Order("buy", quantity=50, price=1000), config)
    sell = zerodha_intraday_costs(Order("sell", quantity=50, price=1000), config)

    assert buy.brokerage == pytest.approx(15)
    assert sell.brokerage == pytest.approx(15)
    assert buy.stt == 0
    assert sell.stt == pytest.approx(12.5)
    assert buy.stamp == pytest.approx(1.5)
    assert sell.stamp == 0
    assert buy.exchange + sell.exchange == pytest.approx(3.07)
    assert buy.gst == pytest.approx(0.18 * (15 + 1.535 + 0.05))
    assert buy.total + sell.total == pytest.approx(53.1406)


def test_brokerage_is_capped_at_twenty_rupees(config):
    config["costs"]["slippage_bps"] = 0
    # 0.03% of ₹10 lakh is ₹300, so the ₹20 cap binds.
    costs = zerodha_intraday_costs(Order("buy", quantity=1000, price=1000), config)
    assert costs.turnover == pytest.approx(1_000_000)
    assert costs.brokerage == pytest.approx(20)


def test_slippage_is_three_basis_points_of_turnover(config):
    costs = zerodha_intraday_costs(Order("sell", quantity=100, price=100), config)
    assert costs.turnover == pytest.approx(10_000)
    assert costs.slippage == pytest.approx(3)
    assert costs.total == pytest.approx(
        costs.brokerage + costs.stt + costs.exchange + costs.sebi + costs.stamp + costs.gst + costs.slippage
    )


def test_order_rejects_a_bad_side_or_a_nonpositive_fill():
    with pytest.raises(ValueError):
        Order("short", quantity=1, price=100)
    with pytest.raises(ValueError):
        Order("buy", quantity=0, price=100)
    with pytest.raises(ValueError):
        Order("sell", quantity=1, price=-5)
