from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import pandas as pd

NEW_COLUMN_NAMES = {
    "session_id": "session",
    "cycle_id": "cycle",
    "heater_profile_step_index": "step",
    "sensor_id": "sensor_id",
    "sensor_index": "sensor_index",
    "real_time_clock": "timestamp",
    "resistance_gassensor": "resistance",
    "temperature": "temperature",
    "pressure": "pressure",
    "relative_humidity": "humidity",
    "heater_profile_id": "profile",
    "target": "label",
}


class Arguments(argparse.Namespace):
    file_path: Path
    out_dir: Path


def get_args() -> Arguments:
    parser = argparse.ArgumentParser(description="Preprocess data for analysis.")
    parser.add_argument(
        "file_path",
        type=Path,
        help="Path to the combined raw CSV file.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        required=False,
        help="Directory the prepared file is written to. Defaults to the input "
        "file's parent directory.",
    )
    args = parser.parse_args(namespace=Arguments())
    if args.out_dir is None:
        args.out_dir = args.file_path.parent
    if not args.out_dir.exists():
        args.out_dir.mkdir(parents=True, exist_ok=True)
    return args


def assign_sessions(df: pd.DataFrame, session_gap_s: float = 10.0) -> pd.DataFrame:
    """Assign a session id to each reading based on real-time-clock gaps.

    Rows are sorted chronologically and a new session (hardware run) begins
    whenever the real-time clock jumps by more than `session_gap_s` seconds,
    which happens when the sensor board is power-cycled.

    Args:
        df (pd.DataFrame): Raw long-format readings. Must contain the columns
            `real_time_clock` (Unix seconds) and `timestamp_since_poweron`
            (milliseconds).
        session_gap_s (float): Minimum real-time-clock gap, in seconds, that
            marks the start of a new session. Defaults to `10.0`.

    Returns:
        pd.DataFrame: A copy of `df`, sorted by time, with a new `session_id`
            column.
    """
    df = df.sort_values(["real_time_clock", "timestamp_since_poweron"]).reset_index(drop=True)
    df["session_id"] = (df["real_time_clock"].diff() > session_gap_s).cumsum()
    return df


def _detect_cycles(
    group: pd.DataFrame,
    cluster_ms: float,
    guard_ms: float,
    reset_step_drop: int,
) -> NDArray[np.int64] | None:
    """Detect scanning cycles within one session-and-sensor group.

    A cycle boundary is where the heater step index drops back toward zero.
    Spurious resets closer than `cluster_ms` are merged into a single start, and
    each boundary is shifted back by `guard_ms` so the reading at the very start
    of a sweep is grouped with that sweep.

    Args:
        group (pd.DataFrame): Readings for one `(session_id, sensor_id)`
            combination, sorted by `timestamp_since_poweron`. Must contain
            `heater_profile_step_index` and `timestamp_since_poweron`.
        cluster_ms (float): Resets closer than this many milliseconds are
            treated as one cycle start.
        guard_ms (float): Milliseconds subtracted from each detected start so
            the first reading of a sweep is assigned to the new cycle.
        reset_step_drop (int): A step-index difference below this value counts
            as a reset (e.g. `-3` catches the 9 -> 0 wrap while ignoring jitter).

    Returns:
        NDArray[np.int64] | None: A 0-based cycle number per row, in the
            group's row order, or `None` if no reset was found.
    """
    step: pd.Series = group["heater_profile_step_index"]
    time: pd.Series = group["timestamp_since_poweron"]
    is_reset: pd.Series = (step.diff() < reset_step_drop) | ((step == 0) & (step.shift() != 0))
    reset_times: list[float] = sorted(time[is_reset])
    if not reset_times:
        return None

    starts: list[float] = [reset_times[0]]
    for t in reset_times[1:]:
        if t - starts[-1] > cluster_ms:
            starts.append(t)

    bins: list[float] = [-np.inf, *[t - guard_ms for t in starts], np.inf]
    return np.asarray(pd.cut(time, bins=bins, labels=False, right=False))


def assign_cycles(
    df: pd.DataFrame,
    cluster_ms: float = 2000.0,
    guard_ms: float = 200.0,
    reset_step_drop: int = -3,
) -> pd.DataFrame:
    """Assign a per-session cycle id to every reading.

    Cycles are detected independently per sensor (see :func:`_detect_cycles`).
    Within a session the numbering aligns across sensors, so all sensors of one
    sweep share a `cycle_id`; the count restarts at 0 for each session, so a
    cycle is identified by the `(session_id, cycle_id)` pair.

    Args:
        df (pd.DataFrame): Long-format readings that already contain a
            `session_id` column plus `sensor_id`,
            `heater_profile_step_index` and `timestamp_since_poweron`.
        cluster_ms (float, optional): Forwarded to :func:`_detect_cycles`.
            Defaults to `2000.0`.
        guard_ms (float, optional): Forwarded to :func:`_detect_cycles`.
            Defaults to `200.0`.
        reset_step_drop (int, optional): Forwarded to :func:`_detect_cycles`.
            Defaults to `-3`.

    Returns:
        pd.DataFrame: A copy of `df` with a new `cycle_id` column that restarts
            per session.
    """
    df = df.copy()
    cycle_id: pd.Series = pd.Series(pd.NA, index=df.index, dtype="Int64")
    ordered = df.sort_values(["session_id", "sensor_id", "timestamp_since_poweron"])
    for _, group in ordered.groupby(["session_id", "sensor_id"], sort=False):
        local = _detect_cycles(group, cluster_ms, guard_ms, reset_step_drop)
        if local is None:
            continue
        cycle_id.loc[group.index] = local
    df["cycle_id"] = cycle_id
    return df


def filter_incomplete_cycles(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only cycles where every sensor recorded exactly one full sweep.

    A cycle is kept when it contains every sensor and each of those sensors has
    exactly `expected_steps` measurements. Cycles are grouped by the
    `(session_id, cycle_id)` pair because `cycle_id` resets per session; the
    surviving ids are renumbered consecutively within each session to close the
    gaps left by dropped cycles.

    Args:
        df (pd.DataFrame): Long-format readings with `session_id`, `cycle_id`,
            `sensor_id` and `heater_profile_step_index` columns.

    Returns:
        pd.DataFrame: A copy of `df` containing only complete cycles, with
            `cycle_id` renumbered per session.
    """
    df = df.copy()
    expected_steps: int = int(df["heater_profile_step_index"].max() + 1)
    expected_sensors: int = df["sensor_id"].nunique()

    measurements: pd.Series = df.groupby(["session_id", "cycle_id", "sensor_id"])[
        "heater_profile_step_index"
    ].transform("size")
    sensors_in_cycle: pd.Series = df.groupby(["session_id", "cycle_id"])[
        "sensor_id"
    ].transform("nunique")

    sensor_complete: pd.Series = measurements == expected_steps
    all_sensors_complete: pd.Series = (
        sensor_complete.groupby([df["session_id"], df["cycle_id"]]).transform("min").astype(bool)
    )
    keep: pd.Series = all_sensors_complete & (sensors_in_cycle == expected_sensors)

    df = df[keep].copy()
    df["cycle_id"] = (
        df.groupby("session_id")["cycle_id"].rank(method="dense") - 1
    ).astype("Int64")
    return df


def main() -> None:
    args: Arguments = get_args()

    df = pd.read_csv(args.file_path)
    df = assign_sessions(df)
    df = assign_cycles(df)
    df = filter_incomplete_cycles(df)

    df = df[list(NEW_COLUMN_NAMES.keys())]
    df = df.rename(columns=NEW_COLUMN_NAMES)
    df = df.sort_values(["session", "cycle", "step", "sensor_index"]).reset_index(drop=True)

    out_path: Path = args.out_dir / (args.file_path.stem + "_prepared.csv")
    df.to_csv(out_path, index=False)


if __name__ == "__main__":
    main()