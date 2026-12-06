r"""
How a set of contact flags compares with the truth's stance labels, and the front end's force with another estimate:
the checks of the user's scheme for labels without the robot's foot-force reading (data/frontend.py; docs/contact.md).
Evaluation only: these read the truth, which no estimator on a robot does.

    agreement_i = mean over the window of [C_{i,k} == truth_{i,k}], or over its samples away from the truth's
    transitions (settled)
    an event: a touchdown where a flag rises, a lift-off where it falls; each truth event is matched to the nearest
    event of the same kind in the flags within a search radius, and its delay is the flags' sample minus the truth's
    switches_i = number of k in the window with C_{i,k} != C_{i,k-1}
    force fit: reading_k = slope x_{k-L} + offset + e_k at the lag L that maximizes the correlation, L > 0 when the
    reading lags x; residual rms = rms(e)

The armature's fit on the swing samples is the front end's (data/frontend.py swing_fit and fit_armature).
"""

from __future__ import annotations

import numpy as np

from legged_estimation.data.frontend import interior


def agreement(labels: np.ndarray, truth: np.ndarray, window: slice) -> np.ndarray:
    """
    Returns each contact's fraction of samples in the window on which the flags equal the truth's labels.
    Args:
        - labels, truth: flags, shape (T, m)
        - window: the samples
    Returns:
        - shape (m,)
    """
    return np.mean(np.asarray(labels)[window] == np.asarray(truth)[window], axis=0)


def settled(truth: np.ndarray, margin: int) -> np.ndarray:
    """
    Returns the samples whose truth label holds over the margin on both sides: the phases without their transitions,
    where the labels themselves are least in doubt (datasets/b1/README.md: the labels agree with the foot-force reading
    on 98.8 to 100% of trotting steps away from transitions).
    Args:
        - truth: flags, shape (T, m)
        - margin: samples on each side, at least 0
    Returns:
        - shape (T, m)
    """
    truth = np.asarray(truth, dtype=bool)
    return interior(truth, margin) | interior(~truth, margin)


def agreement_settled(labels: np.ndarray, truth: np.ndarray, window: slice, margin: int) -> np.ndarray:
    """
    Returns each contact's agreement with the truth's labels over the window's settled samples (settled).
    Args:
        - labels, truth: flags, shape (T, m)
        - window: the samples
        - margin: samples on each side of a transition left out
    Returns:
        - shape (m,), NaN for a contact with no settled sample in the window
    """
    mask = settled(truth, margin)[window]
    same = np.asarray(labels)[window] == np.asarray(truth)[window]
    return np.sum(same & mask, axis=0) / np.sum(mask, axis=0)


def events(flags: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Returns each contact's touchdowns (samples where its flag rises) and lift-offs (where it falls).
    Args:
        - flags: shape (T, m)
    Returns:
        - per contact, the touchdown samples and the lift-off samples
    """
    flags = np.asarray(flags, dtype=bool)
    rise = flags[1:] & ~flags[:-1]
    fall = ~flags[1:] & flags[:-1]
    m = flags.shape[1]
    return ([np.flatnonzero(rise[:, i]) + 1 for i in range(m)], [np.flatnonzero(fall[:, i]) + 1 for i in range(m)])


def _match(truth_k: np.ndarray, label_k: np.ndarray, search: int) -> tuple[np.ndarray, int, int]:
    """
    Matches each truth event to the nearest unused label event within the search radius, in time order.
    Returns:
        - the matched delays (label minus truth), the truth events left unmatched, the label events left unused
    """
    used = np.zeros(len(label_k), dtype=bool)
    delays = []
    for k in truth_k:
        near = np.flatnonzero(~used & (np.abs(label_k - k) <= search))
        if len(near) == 0:
            continue
        j = near[np.argmin(np.abs(label_k[near] - k))]
        used[j] = True
        delays.append(int(label_k[j] - k))
    return np.array(delays, dtype=int), len(truth_k) - len(delays), int((~used).sum())


def event_delays(labels: np.ndarray, truth: np.ndarray, window: slice, search: int) -> dict[str, dict[str, list]]:
    """
    Returns, per kind of event and per contact, the median delay of the flags' events behind the truth's, the truth's
    events the flags miss and the flags' events with no truth event near them, over the events inside the window.
    Args:
        - labels, truth: flags, shape (T, m)
        - window: the samples
        - search: the matching radius, samples
    Returns:
        - {"touchdown" | "liftoff": {"median": [m], "mean": [m], "unmatched": [m], "extra": [m], "events": [m]}}
    """
    if search < 0:
        raise ValueError(f"the search radius must be at least 0, got {search}")
    lo, hi = window.start or 0, len(truth) if window.stop is None else window.stop

    def inside(k: np.ndarray) -> np.ndarray:
        return k[(k >= lo) & (k < hi)]

    out = {}
    for kind, (t_ev, l_ev) in zip(("touchdown", "liftoff"), zip(events(truth), events(labels), strict=True),
                                  strict=True):
        rows = {"median": [], "mean": [], "unmatched": [], "extra": [], "events": []}
        for t_k, l_k in zip(t_ev, l_ev, strict=True):
            delays, unmatched, extra = _match(inside(t_k), inside(l_k), search)
            rows["median"].append(float(np.median(delays)) if len(delays) else float("nan"))
            rows["mean"].append(float(np.mean(delays)) if len(delays) else float("nan"))
            rows["unmatched"].append(int(unmatched))
            rows["extra"].append(int(extra))
            rows["events"].append(int(len(inside(t_k))))
        out[kind] = rows
    return out


def switches(labels: np.ndarray, window: slice) -> np.ndarray:
    """
    Returns each contact's number of flag changes inside the window.
    Args:
        - labels: shape (T, m)
        - window: the samples
    Returns:
        - shape (m,)
    """
    flags = np.asarray(labels, dtype=bool)
    lo, hi = window.start or 0, len(flags) if window.stop is None else window.stop
    flags = flags[max(lo - 1, 0):hi]  # a change at the window's first sample is the window's
    return np.sum(flags[1:] != flags[:-1], axis=0)


def force_fit(estimate: np.ndarray, reading: np.ndarray, window: slice, max_lag: int) -> dict[str, list]:
    """
    Fits each contact's reading to the estimate at the lag that maximizes their correlation.
    Args:
        - estimate: the normal forces, N, shape (T, m)
        - reading: another estimate of them, its own units, shape (T, m)
        - window: the samples of the reading
        - max_lag: the largest lag tried, samples
    Returns:
        - {"slope", "offset", "lag", "correlation", "residual_rms"}: one value per contact each
    Raises:
        - ValueError: the window and its lags reach outside the log, or into samples the estimate does not hold (NaN,
          as a front end's before its start)
    """
    estimate, reading = np.asarray(estimate, dtype=float), np.asarray(reading, dtype=float)
    lo, hi = window.start or 0, len(reading) if window.stop is None else window.stop
    if lo - max_lag < 0 or hi + max_lag > len(estimate):
        raise ValueError(f"the window [{lo}, {hi}) and a lag of {max_lag} reach outside the log")
    if not np.isfinite(estimate[lo - max_lag : hi + max_lag]).all() or not np.isfinite(reading[lo:hi]).all():
        raise ValueError(f"the window [{lo}, {hi}) and a lag of {max_lag} reach samples without an estimate or a "
                         "reading")
    out = {"slope": [], "offset": [], "lag": [], "correlation": [], "residual_rms": []}
    for i in range(reading.shape[1]):
        y = reading[lo:hi, i]
        best = None
        for lag in range(-max_lag, max_lag + 1):
            x = estimate[lo - lag:hi - lag, i]
            c = float(np.corrcoef(x, y)[0, 1])
            if best is None or c > best[1]:
                best = (lag, c, x)
        lag, c, x = best
        A = np.stack([x, np.ones_like(x)], axis=1)
        (slope, offset), *_ = np.linalg.lstsq(A, y, rcond=None)
        e = y - A @ np.array([slope, offset])
        for key, value in zip(out, (slope, offset, lag, c, np.sqrt(np.mean(e * e))), strict=True):
            out[key].append(float(value))
    return out
