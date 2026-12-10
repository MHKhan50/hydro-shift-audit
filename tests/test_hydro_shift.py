import numpy as np
import pandas as pd

import hydro_shift as h


def _flow(n_sites=2):
    idx = pd.date_range(h.START, h.END, freq="D")
    rng = np.random.default_rng(0)
    return pd.DataFrame({f"0{s}": np.exp(2 + np.sin(2 * np.pi * idx.dayofyear / 365) + rng.normal(0, .2, len(idx)))
                         for s in range(n_sites)}, index=idx)


def test_features_have_no_future_leak():
    f = h.features(_flow(1), 7)
    y = np.log1p(_flow(1).iloc[:, 0])
    row = f.iloc[100]
    t = f.index[100]
    assert np.isclose(row.lag0, y[t]) and np.isclose(row.target, y[t + pd.Timedelta(days=7)])
    assert row.year == (t + pd.Timedelta(days=7)).year


def test_run_and_summary(monkeypatch):
    monkeypatch.setattr(h, "TEST_YEARS", [2001, 2023])
    monkeypatch.setattr(h, "HORIZONS", (1,))
    res = h.run(_flow())
    assert set(res.model) == set(h.MODELS) and set(res.scheme) == {"frozen", "retrained"}
    assert (res[res.model == "ridge"].nse > 0.5).all()
    s = h.summarise(res, _flow(), n_boot=50)
    assert s["n_sites"] == 2 and "gbm_retrained_minus_frozen_2020s" in s["results"]["1"]


def test_read_rdb():
    txt = "# c\nagency_cd\tsite_no\n5s\t15s\nUSGS\t01234567\n"
    assert h.read_rdb(txt).site_no.tolist() == ["01234567"]
