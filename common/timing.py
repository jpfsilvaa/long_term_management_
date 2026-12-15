"""Runtime measurements for modules executed across simulation seeds."""

from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd


@contextmanager
def measure_module(timings: list[dict[str, Any]] | None, module: str, seed: int,
                   month: str | None = None):
    """Record a completed call, leaving failed calls out of the averages."""
    if timings is None:
        yield
        return

    start = perf_counter()
    yield
    timings.append({
        "seed": seed,
        "module": module,
        "month": month,
        "elapsed_time_seconds": perf_counter() - start,
    })


def save_module_timings(timings: list[dict[str, Any]], project_root: Path, workflow: str) -> None:
    """Save seed totals, individual monthly scheduling calls, and their means."""
    calls = pd.DataFrame(timings, columns=["seed", "module", "month", "elapsed_time_seconds"])
    by_seed = calls.groupby(["seed", "module"], sort=False).agg(
        executions=("elapsed_time_seconds", "size"),
        elapsed_time_seconds=("elapsed_time_seconds", "sum"),
    ).reset_index()
    summary = by_seed.groupby("module", sort=False).agg(
        seeds=("seed", "size"),
        executions=("executions", "sum"),
        total_elapsed_time_seconds=("elapsed_time_seconds", "sum"),
        mean_elapsed_time_seconds_per_seed=("elapsed_time_seconds", "mean"),
    ).reset_index()
    summary["mean_elapsed_time_seconds_per_month"] = float("nan")

    monthly_calls = calls.loc[
        (calls["module"] == "ot_scheduling") & calls["month"].notna()
    ]
    if not monthly_calls.empty:
        summary.loc[len(summary)] = {
            "module": "ot_scheduling_per_month",
            "seeds": monthly_calls["seed"].nunique(),
            "executions": len(monthly_calls),
            "total_elapsed_time_seconds": monthly_calls["elapsed_time_seconds"].sum(),
            "mean_elapsed_time_seconds_per_seed": float("nan"),
            "mean_elapsed_time_seconds_per_month": monthly_calls["elapsed_time_seconds"].mean(),
        }

    output_dir = project_root / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    by_seed.to_csv(output_dir / f"{workflow}_modules_elapsed_time.csv", index=False)
    summary.to_csv(output_dir / f"{workflow}_modules_elapsed_time_summary.csv", index=False)
    monthly_calls.to_csv(output_dir / f"{workflow}_ot_scheduling_elapsed_time_by_month.csv", index=False)
