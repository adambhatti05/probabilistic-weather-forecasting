import pytest
from src.data_sources import parse_ghcn_dly

def test_parse_ghcn_tmax_record():
    station = "USW00094728"
    fields = [f"{200 if day == 1 else -9999:5d}   " for day in range(1, 32)]
    line = f"{station}{2025:04d}{1:02d}{'TMAX':4s}" + "".join(fields)
    result = parse_ghcn_dly(line, station)
    assert len(result) == 1
    assert result.iloc[0]["date"].strftime("%Y-%m-%d") == "2025-01-01"
    assert result.iloc[0]["tmax_f"] == pytest.approx(68.0)

def test_ignores_other_station():
    station = "USW00094728"
    other = "USW00014732"
    fields = [f"{-9999:5d}   " for _ in range(31)]
    line = f"{other}{2025:04d}{1:02d}{'TMAX':4s}" + "".join(fields)
    assert parse_ghcn_dly(line, station).empty
