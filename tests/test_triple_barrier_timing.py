"""Offline boundary regressions: observed input candles cannot label the future."""
import numpy as np
import pandas as pd
import polars as pl
import pytest

from allora_forge_builder_kit import AlloraMLWorkflow

MINUTE = pd.Timedelta(minutes=1)


@pytest.fixture(params=[3, 6, 12, 24, 48, 72], ids=['30m', '1h', '2h', '4h', '8h', '12h'])
def target_case(request):
    h = request.param
    # Enough history for the existing 100-horizon sizing; no API or disk cache.
    t = pd.Timestamp('2026-01-01', tz='UTC') + pd.Timedelta(minutes=(100*h+1)*10)
    times = pd.date_range(pd.Timestamp('2026-01-01', tz='UTC'), t+pd.Timedelta(minutes=h*10+10), freq='min', tz='UTC')
    raw = pd.DataFrame(dict(open_time=times, open=100., high=101., low=99., close=100., volume=1.))
    future = raw.open_time >= t
    raw.loc[future, ['high', 'low']] = [100.1, 99.9]
    workflow = object.__new__(AlloraMLWorkflow)
    workflow.interval = '10m'
    return workflow, h, t, raw


def evaluate(case, raw):
    workflow, h, t, _ = case
    minute = pl.from_pandas(raw)
    native = workflow.resample_ohlcv_polars(minute, freq='10m')
    result = workflow.compute_triple_barrier_target_polars(native, h, minute).to_pandas()
    row = result.loc[result.tb_prediction_time == t].iloc[0]
    resolved = result.dropna(subset=['target_down'])
    assert (resolved.tb_exit_time > resolved.tb_prediction_time).all()
    assert (resolved.tb_exit_time <= resolved.tb_resolution_time).all()
    return row


@pytest.mark.parametrize('event', ['anchor', 'first', 'last', 'after', 'tie', 'neutral'])
def test_future_window_boundaries(target_case, event):
    _, h, t, original = target_case
    raw = original.copy()
    end = t + pd.Timedelta(minutes=h*10)
    when = dict(anchor=t-MINUTE, first=t, last=end-MINUTE, after=end, tie=t).get(event)
    if when is not None:
        raw.loc[raw.open_time == when, 'high'] = 110.
        if event == 'tie':
            raw.loc[raw.open_time == when, 'low'] = 90.
    row = evaluate(target_case, raw)
    assert row.tb_base == 100.
    assert row.tb_resolution_time == end
    assert row.tb_atr == pytest.approx(np.log(101/99))
    assert row.tb_upper == pytest.approx(100*np.exp(.25*np.log(101/99)))
    if event in ('anchor', 'after', 'neutral'):
        assert row.target_neutral == 1
        assert row.tb_exit_time == end
        assert row.tb_exit_price == 100.
    else:
        assert row['target_down' if event == 'tie' else 'target_up'] == 1
        assert row.tb_exit_time == when+MINUTE


def test_anchor_is_previous_close_not_first_evaluated_close(target_case):
    _, _, t, original = target_case
    raw = original.copy()
    raw.loc[raw.open_time == t, ['high', 'close']] = [100.4, 100.3]
    row = evaluate(target_case, raw)
    assert row.tb_base == 100.
    assert row.target_neutral == 1


def test_unobserved_final_minute_is_unresolved(target_case):
    _, h, t, original = target_case
    end = t+pd.Timedelta(minutes=h*10)
    row = evaluate(target_case, original.loc[original.open_time < end-MINUTE])
    assert pd.isna(row.target_down)
    assert pd.isna(row.tb_exit_time)


def test_invalid_anchor_cannot_produce_a_target(target_case):
    _, _, t, original = target_case
    raw = original.copy()
    raw.loc[raw.open_time == t-MINUTE, 'close'] = np.nan
    row = evaluate(target_case, raw)
    assert pd.isna(row.target_down)


def test_sparse_anchor_uses_last_observed_closed_minute(target_case):
    _, _, t, original = target_case
    raw = original.copy()
    raw.loc[raw.open_time == t-2*MINUTE, 'close'] = 100.2
    raw = raw.loc[raw.open_time != t-MINUTE]
    row = evaluate(target_case, raw)
    assert row.tb_base == 100.2
    assert row.target_neutral == 1
