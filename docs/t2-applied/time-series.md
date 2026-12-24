# Time series forecasting

<span class="badge">80 minutes</span>
<span class="badge">Needs: Sequences and recurrence</span>

Forecasting is where the habits from trimester one will quietly betray you.
Shuffle a time series before splitting it and you will get an excellent score
on a model that is useless, because it was allowed to see the future.

!!! note "This page is being written"

    Planned sections:

    - Trend, seasonality and noise
    - Turning a series into supervised windows
    - Splitting by time, never at random
    - Scaling after the split, not before
    - Baselines first: last value, and seasonal naive
    - An RNN forecaster, measured against those baselines
    - Forecasting several steps ahead, and how error compounds
