import json

import pytest

from ms_financial_tools.adapters.market_data import parse_market_data_bytes
from ms_financial_tools.exceptions import DataParsingError


def test_parse_csv_wide() -> None:
    raw = b"date,META,AAPL\n2026-01-02,500,200\n2026-01-03,510,205\n"
    parsed = parse_market_data_bytes(raw, filename="prices.csv")
    assert parsed.detected_format == "csv_wide"
    assert parsed.symbols == ["META", "AAPL"]
    assert parsed.latest_prices == {"META": 510.0, "AAPL": 205.0}


def test_parse_csv_long() -> None:
    raw = (
        b"date,symbol,price\n"
        b"2026-01-02,META,500\n2026-01-02,AAPL,200\n"
        b"2026-01-03,META,512\n2026-01-03,AAPL,204\n"
    )
    parsed = parse_market_data_bytes(raw, filename="prices_long.csv")
    assert parsed.detected_format == "csv_long"
    assert parsed.row_count == 2
    assert parsed.latest_prices["META"] == 512.0


def test_parse_json_standard() -> None:
    payload = {
        "dates": ["2026-01-02", "2026-01-03"],
        "prices": {"META": [500, 510], "AAPL": [200, 205]},
    }
    parsed = parse_market_data_bytes(json.dumps(payload).encode("utf-8"), filename="data.json")
    assert parsed.detected_format == "json_standard"
    assert parsed.row_count == 2


def test_parse_rejects_bad_extension() -> None:
    with pytest.raises(DataParsingError):
        parse_market_data_bytes(b"hello", filename="notes.txt")
