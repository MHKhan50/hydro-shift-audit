import io, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import camels_study as c
import pytest
import hydro_shift as _hs

_KEYS = ("FROZEN_TRAIN", "TEST_YEARS", "WINDOW", "HORIZONS", "EARLY_END", "LATE_START", "BASE_END", "SHIFT_START")


@pytest.fixture(autouse=True)
def _restore_globals():
    saved = {k: getattr(_hs, k) for k in _KEYS}
    yield
    for k, v in saved.items():
        setattr(_hs, k, v)


def _fake_zip(path, gauges=("01013500", "01022500"), years=(1980, 1984)):
    days = pd.date_range(f"{years[0]}-01-01", f"{years[1]}-12-31")
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(path, "w") as z:
        for g in gauges:
            p = rng.gamma(0.5, 6, len(days)); q = 50 + np.convolve(p, np.ones(10), "same") * 5
            q[5] = -999.0
            z.writestr(f"basin_dataset_public_v1p2/usgs_streamflow/01/{g}_streamflow_qc.txt",
                       "\n".join(f"{g} {d.year} {d.month:02d} {d.day:02d} {v:.2f} A" for d, v in zip(days, q)))
            head = "47.24\n250\n2252.7\nYear Mnth Day Hr\tDayl(s)\tPRCP(mm/day)\tSRAD(W/m2)\tSWE(mm)\tTmax(C)\tTmin(C)\tVp(Pa)\n"
            z.writestr(f"basin_dataset_public_v1p2/basin_mean_forcing/daymet/01/{g}_lump_cida_forcing_leap.txt",
                       head + "\n".join(f"{d.year} {d.month:02d} {d.day:02d} 12\t35000\t{pp:.2f}\t300\t0\t10\t2\t900" for d, pp in zip(days, p)))


def test_load_parses_flow_and_forcing(tmp_path):
    z = tmp_path / c.ARCHIVE; _fake_zip(z)
    flow, wx = c.load(z)
    assert list(flow.columns) == ["01013500", "01022500"]
    assert np.isnan(flow.iloc[5, 0]) and abs(flow.iloc[0, 0] / c.CFS_TO_M3S - (flow.iloc[0, 0] / c.CFS_TO_M3S)) < 1e-9
    assert set(wx["01013500"].columns) == {"precip", "tmean"} and wx["01013500"].tmean.iloc[0] == 6.0


def test_pipeline_runs_on_small_years(tmp_path):
    import hydro_shift as hs
    z = tmp_path / c.ARCHIVE; _fake_zip(z, years=(1980, 1989))
    flow, wx = c.load(z)
    c.configure()
    hs.FROZEN_TRAIN, hs.TEST_YEARS, hs.WINDOW, hs.HORIZONS = (1980, 1984), [1986, 1987, 1988], 4, (1,)
    hs.EARLY_END, hs.LATE_START, hs.BASE_END, hs.SHIFT_START = 1986, 1988, 1983, 1986
    res = hs.run(flow, weather=wx)
    assert {"gbm_wx_oracle", "persistence"} <= set(res.model)
    s = hs.summarise(res, flow, n_boot=50)
    assert "gbm_wx_oracle_minus_gbm" in s["results"]["1"]


def test_frozen_only_run_gives_rain_gain_over_past_weather(tmp_path):
    import hydro_shift as hs
    z = tmp_path / c.ARCHIVE; _fake_zip(z, years=(1980, 1989))
    flow, wx = c.load(z)
    c.configure()
    hs.FROZEN_TRAIN, hs.TEST_YEARS, hs.WINDOW, hs.HORIZONS = (1980, 1984), [1986, 1987, 1988], 4, (1,)
    hs.EARLY_END, hs.LATE_START, hs.BASE_END, hs.SHIFT_START = 1986, 1988, 1983, 1986
    res = hs.run(flow, weather=wx, frozen_only=True)
    assert set(res.scheme) == {"frozen"}
    r = hs.summarise(res, flow, n_boot=50)["results"]["1"]
    assert "gbm_wx_oracle_minus_gbm_wx" in r and "gbm_wx_oracle_minus_gbm_wx_late" in r
    assert not any(k.endswith("_retrained_minus_frozen_2020s") for k in r)
