import json

from fastapi.testclient import TestClient

from ms_financial_tools.api.main import app

client = TestClient(app)


def test_health_and_defaults_and_sample() -> None:
    assert client.get("/health").status_code == 200
    defaults = client.get("/v1/config/defaults")
    assert defaults.status_code == 200
    assert defaults.json()["analytics"]["covariance_method"] == "ledoit_wolf"

    sample = client.get("/v1/data/sample?n_days=60")
    assert sample.status_code == 200
    body = sample.json()
    assert "META" in body["prices"]
    assert len(body["dates"]) == 60


def test_rebalance_json_and_from_file() -> None:
    payload = {
        "holdings": [
            {"symbol": "META", "shares": 10, "current_price": 500.0},
            {"symbol": "AAPL", "shares": 20, "current_price": 250.0},
        ],
        "target_allocations": {"META": 0.40, "AAPL": 0.60},
    }
    resp = client.post("/v1/portfolio/rebalance", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_sell_value"] == 1000.0
    assert data["total_buy_value"] == 1000.0

    csv_bytes = b"date,META,AAPL\n2026-01-02,480,240\n2026-01-03,500,250\n"
    upload_resp = client.post(
        "/v1/portfolio/rebalance/from-file",
        files={"file": ("prices.csv", csv_bytes, "text/csv")},
        data={
            "payload_json": json.dumps(
                {
                    "holdings": [
                        {"symbol": "META", "shares": 10},
                        {"symbol": "AAPL", "shares": 20},
                    ],
                    "target_allocations": {"META": 0.40, "AAPL": 0.60},
                }
            )
        },
    )
    assert upload_resp.status_code == 200
    assert upload_resp.json()["investable_value"] == 10000.0


def test_parse_file_and_analytics_endpoints() -> None:
    sample = client.get("/v1/data/sample?n_days=80").json()
    prices = sample["prices"]
    dates = sample["dates"]
    weights = {"META": 0.25, "AAPL": 0.25, "MSFT": 0.25, "NVDA": 0.25}

    mc = client.post(
        "/v1/analytics/monte-carlo",
        json={"prices": prices, "weights": weights, "n_simulations": 300, "horizon_days": 30},
    )
    assert mc.status_code == 200
    assert mc.json()["n_simulations"] == 300

    ef = client.post(
        "/v1/analytics/efficient-frontier",
        json={"prices": prices, "n_points": 8},
    )
    assert ef.status_code == 200
    assert "max_sharpe" in ef.json()

    rp = client.post("/v1/analytics/optimize/risk-parity", json={"prices": prices})
    assert rp.status_code == 200
    assert rp.json()["method"] == "risk_parity"

    hrp = client.post("/v1/analytics/optimize/hrp", json={"prices": prices})
    assert hrp.status_code == 200
    assert hrp.json()["method"] == "hrp"

    bl = client.post(
        "/v1/analytics/optimize/black-litterman",
        json={
            "prices": prices,
            "market_weights": weights,
            "views": [
                {"assets": {"META": 1.0, "AAPL": -1.0}, "expected_return": 0.04, "confidence": 0.6}
            ],
        },
    )
    assert bl.status_code == 200
    assert bl.json()["method"] == "black_litterman"

    metrics = client.post(
        "/v1/analytics/metrics",
        json={"prices": prices, "dates": dates, "weights": weights},
    )
    assert metrics.status_code == 200

    bt = client.post(
        "/v1/analytics/backtest",
        json={
            "prices": prices,
            "dates": dates,
            "target_weights": weights,
            "rebalance_frequency": "monthly",
        },
    )
    assert bt.status_code == 200
    assert len(bt.json()["equity_curve"]) == 80


def test_compute_guardrail_returns_422_with_colab_hint() -> None:
    sample = client.get("/v1/data/sample?n_days=60").json()
    resp = client.post(
        "/v1/analytics/monte-carlo",
        json={
            "prices": sample["prices"],
            "weights": {"META": 0.25, "AAPL": 0.25, "MSFT": 0.25, "NVDA": 0.25},
            "n_simulations": 250_000,
        },
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["code"] == "COMPUTE_LIMIT_EXCEEDED"
    assert body["details"]["colab_handoff_hint"]["recommended_runtime"] == "google_colab"
    assert (
        "01_monte_carlo_gpu_colab.ipynb" in body["details"]["colab_handoff_hint"]["notebook_path"]
    )
