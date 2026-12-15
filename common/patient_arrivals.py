"""Generate and read patient-arrival scenarios shared by both policies.

Run from the project root: python3 -m common.patient_arrivals
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def arrivals_directory(project_root: Path) -> Path:
    return Path(project_root) / "input" / "patient_arrivals"


def _patient_counts(values: pd.Series, source: str) -> pd.Series:
    numbers = pd.to_numeric(values, errors="raise")
    if not (np.isfinite(numbers) & (numbers >= 0) & (numbers == np.floor(numbers))).all():
        raise ValueError(f"{source}: patient counts must be finite, non-negative integers")
    return numbers.astype("int64")


def load_patient_arrivals(project_root: Path, seed: int, months, subspecs) -> pd.Series:
    """Load once per simulation and validate all required month/subspecialty pairs."""
    path = arrivals_directory(project_root) / f"seed_{seed}.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing patient arrivals: {path}. Generate scenarios first with "
            "python3 -m common.patient_arrivals --config config/settings.json"
        )
    frame = pd.read_csv(path)
    required = {"seed", "month", "subspec", "arrivals"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path}: required columns are {sorted(required)}")
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError(f"{path}: empty scenario or missing values")
    if not (frame["seed"] == seed).all():
        raise ValueError(f"{path}: scenario does not match seed {seed}")
    if frame.duplicated(["month", "subspec"]).any():
        raise ValueError(f"{path}: duplicate month/subspec pairs")
    frame["arrivals"] = _patient_counts(frame["arrivals"], str(path))
    if len(months) != len(set(months)):
        raise ValueError("simulation_months must not contain duplicate month labels")
    arrivals = frame.set_index(["month", "subspec"])["arrivals"]
    expected = pd.MultiIndex.from_product([months, subspecs], names=["month", "subspec"])
    missing = expected.difference(arrivals.index)
    if len(missing):
        raise ValueError(f"{path}: missing patient arrivals for {missing.tolist()}")
    return arrivals


def generate_patient_arrivals(project_root: Path, config_path: Path, *, overwrite=False):
    """Generate the union of configured seeds, months and queue subspecialties.

    A local RNG is used only for arrivals. Neither scheduling nor the global
    NumPy RNG participates in scenario generation.
    """
    project_root = Path(project_root)
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())["modules"]
    lt_config = config["long_term"]
    bl_config = config["baseline_run"]
    seeds = sorted(set(
        config["long_run"]["seeds"] + bl_config["seeds"] + [lt_config.get("seed", 42)]
    ))
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Seeds must be non-negative integers")
    months = list(dict.fromkeys(lt_config["simulation_months"] + bl_config["simulation_months"]))
    if not months or any(not isinstance(month, str) or not month for month in months):
        raise ValueError("simulation_months must contain non-empty month labels")
    subspecs = set()
    for policy in (lt_config, bl_config):
        queue_path = project_root / "modules" / "long_term" / "input" / f"{policy['queue']}.csv"
        queue = pd.read_csv(queue_path)
        if queue["subspec"].isna().any():
            raise ValueError(f"{queue_path}: missing subspecialty names")
        subspecs.update(queue["subspec"])
    subspecs = sorted(subspecs)
    if not subspecs:
        raise ValueError("Initial queues must contain subspecialties")

    distributions = {}
    distribution_hashes = {}
    for subspec in subspecs:
        path = (project_root / "modules" / "queue_policy" / "input" / "distributions"
                / "tables" / f"demand_distribution_{subspec.replace(' ', '_')}.csv")
        frame = pd.read_csv(path)
        demand = _patient_counts(frame["demand"], str(path)).to_numpy()
        probabilities = frame["probabilities"].to_numpy(dtype=float)
        if not np.isfinite(probabilities).all():
            raise ValueError(f"{path}: probabilities must be finite")
        probabilities = np.clip(probabilities, 0, None)
        total = probabilities.sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError(f"{path}: probabilities must have a positive finite sum")
        distributions[subspec] = (demand, probabilities / total)
        distribution_hashes[str(path.relative_to(project_root))] = hashlib.sha256(path.read_bytes()).hexdigest()

    output_dir = arrivals_directory(project_root)
    paths = [output_dir / f"seed_{seed}.csv" for seed in seeds]
    metadata_path = output_dir / "metadata.json"
    if not overwrite:
        existing = [path for path in [*paths, metadata_path] if path.exists()]
        if existing:
            raise FileExistsError(
                f"Scenarios already exist: {existing[0]}. Reuse them, or pass --overwrite "
                "to explicitly regenerate the experiment's arrivals."
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    for seed, path in zip(seeds, paths):
        rng = np.random.default_rng(seed)
        rows = []
        for month in months:
            for subspec in subspecs:
                demand, probabilities = distributions[subspec]
                rows.append((seed, month, subspec, int(rng.choice(demand, p=probabilities))))
        pd.DataFrame(rows, columns=["seed", "month", "subspec", "arrivals"]).to_csv(path, index=False)

    metadata = {
        "format_version": 1,
        "numpy_version": np.__version__,
        "bit_generator": np.random.default_rng(0).bit_generator.__class__.__name__,
        "seeds": seeds,
        "months": months,
        "subspecs": subspecs,
        "sampling_order": "month, then sorted subspecialty; one local RNG per seed",
        "distribution_sha256": distribution_hashes,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return paths


def main():
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=project_root / "config" / "settings.json")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing arrival scenarios")
    args = parser.parse_args()
    paths = generate_patient_arrivals(project_root, args.config, overwrite=args.overwrite)
    print(f"Generated {len(paths)} patient-arrival scenarios in {arrivals_directory(project_root)}")


if __name__ == "__main__":
    main()
