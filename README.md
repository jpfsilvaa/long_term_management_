# Long-term management of surgical queues and operating-room capacity

This repository contains the computational implementation for estimating surgical-queue thresholds, planning surgeries per operating-room block, allocating monthly capacity, and comparing the proposed policy with a baseline over multiple random seeds.

## Pipeline and policy

```text
queue_policy + overtime -> preprocessing_blocks -> long_term
                                                   (monthly scheduling,
                                                    surgeries and arrivals)
long_run     = repeat the proposed pipeline for each seed
baseline_run = repeat baseline scheduling and queue updates for each seed
```

| Module | Purpose |
| --- | --- |
| `queue_policy` | Calculates the lower patient-queue threshold `Q_lb`. |
| `overtime` | Estimates surgeries-per-block distributions using empirical durations, a newsvendor model, and marginal cancellation costs. |
| `preprocessing_blocks` | Converts patient thresholds into block requirements using the surgeries-per-block distributions. |
| `ot_scheduling` | Implements the hierarchical Pyomo scheduling model, called by the simulation workflows. |
| `long_term` | Runs one monthly proposed-policy simulation. |
| `long_run` | Runs the proposed pipeline for every configured seed. |
| `baseline_run` | Runs the baseline simulation for every configured seed. |

The proposed policy uses `R = Q_lb` as its scheduling threshold. The legacy `Q_ub` and `upper_q_blocks` output columns are retained with zero values; they are not the scheduling upper bounds. Monthly upper bounds come from the current queue expressed in blocks. The proposed policy uses a probability-of-coverage calculation for that conversion; the baseline divides queue size by mean surgeries per block and rounds up. For queues above `R`, the proposed policy applies the lower block requirement, capped at the current upper bound.

The overtime inventory model compares the marginal gain of planning the next surgery with the increase in expected cancellation cost, `Q(k) - Q(k-1)`, and selects the largest `k` with nonnegative marginal net value.

Scheduling solves six hierarchical phases. Earlier objective values are preserved while optimizing subsequent objectives:

| Phase | Objective |
| --- | --- |
| `F0` | Minimize weighted additional surgical-team and anesthetist requirements. |
| `F1` | Minimize deviations from the room-permission schedule. |
| `F2` | Maximize blocks assigned to priority subspecialties. |
| `F3` | Maximize blocks assigned to queues above `R`. |
| `F4` | Maximize total allocated blocks. |
| `F5` | Maximize same-subspecialty morning/afternoon allocations. |

**`F5` is the final result.** The baseline has no above-threshold subset and does not preserve an `F3` bound when moving to `F4`.

## Setup

Use Python 3.12 and install dependencies from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Scheduling requires SCIP installed separately and available on `PATH`; installing Pyomo does not install SCIP. Check availability with:

```bash
scip --version
```

## Configuration and local inputs

Edit [config/settings.json](config/settings.json) for seeds, costs, queue-policy parameters, initial queue names, simulation months, and solver settings. The supplied experiment configuration uses 100 seeds and 12 months for each policy. `long_run` uses the queue and months from `long_term`.

| Input | Location and expected fields |
| --- | --- |
| Maximum surgeries per block | `modules/queue_policy/input/max_surgeries_per_block.csv` |
| Monthly patient-demand distributions | `modules/queue_policy/input/distributions/tables/demand_distribution_<subspec>.csv`; columns `demand,probabilities` |
| Surgery durations | `modules/overtime/input/surgeries_modified_fixed.csv` |
| Initial queues | `modules/long_term/input/<queue>.csv`; columns `subspec,size` |
| Baseline surgeries-per-block distributions | `modules/baseline_run/input/block_distributions.csv`; `num_surgs` and one probability column per subspecialty |
| Monthly scheduling instances | `modules/ot_scheduling/instances/<instance>/` |
| Shared patient-arrival scenarios | `input/patient_arrivals/seed_<seed>.csv`; columns `seed,month,subspec,arrivals` |

Each scheduling instance requires:

```text
especialidades.csv
infra_salas(psi).csv
disp_times(lambda).csv
permissao_sala(alpha).csv
disp_anestesista(A).csv
```

A simulation month such as `january_25` selects `INST_JAN25`. Input identifiers must agree across queues, demand tables, duration records, and instance tables. The model retains study-specific room and calendar rules in `modules/ot_scheduling/src/pyomo_solver/model.py`; review these when preparing a different setting.

An alternative configuration may be selected with `--config path/to/settings.json`. However, both monthly simulation classes currently reload scheduling settings from `config/settings.json` internally. Keep those settings consistent with an alternative configuration.

### Data availability

No real-world input datasets or derived results are tracked in this public release. Supply independently authorized local data to run the experiments. The configuration's filenames identify expected local inputs, not bundled datasets.

The `.gitignore` excludes local input, instance, output, log, and analysis directories, including generated scenario metadata. CSVs, notebooks, plots, and solver exports are also ignored. These exclusions do not anonymize files or protect files explicitly force-added to Git; review any publication changes before including data-derived artifacts.

## Running experiments

Run commands from the repository root after preparing the local inputs. Generate shared arrivals first:

```bash
python3 -m common.patient_arrivals --config config/settings.json
```

The generator covers the union of both policies' seeds, months, and queue subspecialties, including `long_term.seed`. Both policies read identical arrivals for each seed, month, and subspecialty, adding them after that month's surgeries. Missing or invalid scenarios stop a simulation before monthly scheduling. Arrival generation uses a local random generator; the proposed policy's surgery generator has a separate stream that advances across months.

Reuse the same scenario files for policy comparisons. Passing `--overwrite` explicitly regenerates them; rerun both policies if scenarios change. The local `metadata.json` records generation settings, the NumPy version, and demand-table hashes. Simulations read the scenario CSVs, not the metadata.

Run the repeated-seed experiments:

```bash
python3 main.py --modules long_run
python3 main.py --modules baseline_run
```

For a single proposed-policy simulation:

```bash
python3 main.py --modules queue_policy overtime preprocessing_blocks long_term
```

With no arguments, `main.py` runs `queue_policy`, `overtime`, and `preprocessing_blocks`. Individual stages can also be selected:

```bash
python3 main.py --modules queue_policy
python3 main.py --modules overtime
python3 main.py --modules preprocessing_blocks
python3 main.py --modules long_term
```

`preprocessing_blocks` requires existing queue-policy and overtime outputs when they were not computed earlier in the same invocation. `long_term` reads existing queue-policy, block-demand, and overtime outputs.

Use `long_term`, `long_run`, or `baseline_run` for scheduling.

Before a run, `main.py` lists existing root and immediate module logs to delete and output locations that may be overwritten, then asks `Do you want to continue? [y/N]:`. Only `y` or `yes` proceeds. Other answers, EOF, or Ctrl+C cancel before changing files. With no existing logs or output locations, execution starts without prompting. `--help` and invalid arguments do not clear logs or start the pipeline.

## Outputs

| Result | Location |
| --- | --- |
| Queue thresholds | `modules/queue_policy/output/q_limits/` |
| Surgeries-per-block distributions | `modules/overtime/output/` |
| Standalone block demand | `modules/preprocessing_blocks/output/block_demand.csv` |
| Single simulation schedules, queues, and surgery realizations | `modules/long_term/output/` |
| Proposed-policy experiments | `modules/long_run/output/seed_<seed>/` |
| Baseline experiments | `modules/baseline_run/output/seed_<seed>/` |

Each scheduling phase saves `hc_output_F<n>.csv`, block counts, extra-resource requirements, and an LP model. Use `F5` schedules and counts for final allocations. `hc_output_allocation_balance.csv` currently has empty bound columns and should not be used to assess bounds; inspect the model parameters instead. Sequential-block tables are currently exported only for `F0` through `F3`.

Successful `main.py` runs write total runtimes to `output/modules_elapsed_time.csv`. Repeated experiments also write the following, where `<workflow>` is `long_run` or `baseline_run`:

- `output/<workflow>_modules_elapsed_time.csv`: totals per seed and measured module.
- `output/<workflow>_modules_elapsed_time_summary.csv`: totals and averages per seed, plus a separate monthly scheduling average.
- `output/<workflow>_ot_scheduling_elapsed_time_by_month.csv`: individual monthly scheduling calls.

Times are in seconds. Monthly scheduling times exclude queue updates and arrivals. Reruns overwrite the corresponding outputs. Logs are under `logs/` and `modules/*/logs/`; inspect `logs/orchestrator.log` for failures.

## Citation and license

Licensed under [Apache License 2.0](LICENSE). Please cite the associated paper if you use this code: arXiv:2607.25482.
