# Long-term management of surgical queues and operating-room capacity

This repository implements the computational pipeline used to estimate queue limits, determine the number of surgeries that can be planned per operating-room block, convert patient demand into block demand, build monthly operating-room schedules, and simulate the long-term evolution of surgical queues. It also contains a baseline simulation and repeated-seed experiments for comparison.

## Pipeline

```text
queue_policy ─┐
              ├──> preprocessing_blocks ───> ot_scheduling
overtime ─────┘                                  │
                                                └──> long_term

long_run     = queue_policy -> overtime -> preprocessing_blocks -> long_term
               repeated for every configured seed
baseline_run = monthly scheduling and queue updates without the proposed
               queue-limit policy
```

The modules available through `main.py` are:

| Module | Purpose |
| --- | --- |
| `queue_policy` | Calculates lower and upper patient-queue limits for each surgical subspecialty. |
| `overtime` | Uses empirical surgery durations, a newsvendor model, and a cancellation-cost model to estimate a probability distribution for surgeries completed per block. |
| `preprocessing_blocks` | Converts patient-queue limits into lower and upper block-demand limits. |
| `ot_scheduling` | Solves a hierarchical operating-room scheduling model with Pyomo and SCIP. |
| `long_term` | Repeats monthly scheduling, surgery realization, patient arrivals, and queue updates. |
| `long_run` | Runs the proposed pipeline for every random seed defined in the configuration. |
| `baseline_run` | Runs the baseline policy for every configured seed. |

## Requirements

- Python 3.12 is recommended.
- [SCIP](https://www.scipopt.org/) must be installed separately and available on `PATH`. Installing Pyomo does not install the solver.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

Verify that the optimization solver is available:

```bash
scip --version
```

## Configuration and data

Runtime parameters are defined in `config/settings.json`. They include random seeds, queue-policy parameters, cost coefficients, solver name, scheduling instance, initial queue, and simulation months.

An alternative file can be passed with `--config`:

```bash
python3 main.py --config path/to/settings.json --modules queue_policy
```

At present, `long_term` and `baseline_run` reload `config/settings.json` internally when calling the scheduling model. Until this is corrected, changes for these two workflows must also be reflected in the default configuration file.

The principal input locations are:

| Input | Used by |
| --- | --- |
| `modules/queue_policy/input/max_surgeries_per_block.csv` | `queue_policy` |
| `modules/queue_policy/input/distributions/tables/demand_distribution_<subspec>.csv` | `queue_policy`, `long_term`, `baseline_run` |
| `modules/overtime/input/surgeries_modified_fixed.csv` | `overtime` |
| `modules/long_term/input/<queue>.csv` | `long_term`, `long_run`, `baseline_run` |
| `modules/baseline_run/input/block_distributions.csv` | `baseline_run` |
| `modules/ot_scheduling/instances/<instance>/` | `ot_scheduling`, `long_term`, `long_run`, `baseline_run` |

Each scheduling instance must contain:

```text
especialidades.csv
infra_salas(psi).csv
disp_times(lambda).csv
permissao_sala(alpha).csv
disp_anestesista(A).csv
```

### Real-World Data Availability

The surgical-duration input contains granular clinical and operational fields. At the present moment, it cannot be placed in this public repository without the applicable ethical, legal, and data-governance approval.

The current `.gitignore` excludes every CSV file that contains explicit real-world data.  Consequently, the default configuration refers to local files that are not present  in a clean Git export:

- `modules/long_term/input/queue_size_6_demand.csv`;
- `modules/baseline_run/input/block_distributions.csv`;
- scheduling instances under `modules/ot_scheduling/instances/`.

## Running the pipeline

Run commands from the repository root. With no arguments, `main.py` executes
`queue_policy`, `overtime`, and `preprocessing_blocks`, in that order:

```bash
python3 main.py
```

The following commands cover every module:

| Workflow | Command |
| --- | --- |
| Queue limits only | `python3 main.py --modules queue_policy` |
| Overtime model only | `python3 main.py --modules overtime` |
| Block preprocessing using existing queue and overtime outputs | `python3 main.py --modules preprocessing_blocks` |
| Fresh queue, overtime, and block preprocessing run | `python3 main.py --modules queue_policy overtime preprocessing_blocks` |
| Scheduling using an existing `block_demand.csv` | `python3 main.py --modules ot_scheduling` |
| Fresh pipeline through one scheduling instance | `python3 main.py --modules queue_policy overtime preprocessing_blocks ot_scheduling` |
| Fresh pipeline followed by the monthly long-term simulation | `python3 main.py --modules queue_policy overtime preprocessing_blocks long_term` |
| Repeated-seed proposed-policy experiment | `python3 main.py --modules long_run` |
| Repeated-seed baseline experiment | `python3 main.py --modules baseline_run` |

Module order is significant. When `preprocessing_blocks`, `ot_scheduling`, or `long_term` is run without its upstream modules, the orchestrator reuses existing files. Ensure that these files were produced with the same configuration; the current implementation does not check their provenance or freshness.

The scheduling workflows can be computationally expensive. Each monthly schedule solves five hierarchical optimization phases (`F0` through `F4`), and the supplied configuration contains 12 months and 100 seeds for the repeated experiments.

## Expected outputs

Every successful command writes module and overall runtimes to:

```text
output/modules_elapsed_time.csv
```

The main scientific outputs are:

| Module | Main outputs |
| --- | --- |
| `queue_policy` | `modules/queue_policy/output/q_limits/q_limits_all_subspecs.csv` and one `q_limits.csv` per subspecialty |
| `overtime` | `modules/overtime/output/pmfs_optimal_surgs_per_block.csv`, plus per-subspecialty files under `pmf/`, `survival/`, and `gain_cost/` |
| `preprocessing_blocks` | `modules/preprocessing_blocks/output/block_demand.csv` and cumulative distributions under `output/distributions/` |
| `ot_scheduling` | `modules/ot_scheduling/output/<instance>/F0/` through `F4/` |
| `long_term` | `modules/long_term/output/r_vals.csv`, monthly schedules, updated queues, and surgery realizations |
| `long_run` | `modules/long_run/output/seed_<seed>/`, with outputs from every stage and monthly queue trajectories |
| `baseline_run` | `modules/baseline_run/output/seed_<seed>/`, with monthly schedules, updated queues, and realizations |

For each scheduling phase `F<n>`, the model generates:

- `hc_output_F<n>.csv`: room-by-day/shift schedule;
- `hc_output_count.csv`: allocated blocks per subspecialty;
- `hc_output_allocation_balance.csv`: intended to contain demand bounds and
  allocated blocks; the current implementation creates this file with empty
  bound columns and should be corrected before the reported results are used;
- `hc_output_extra_anesthetists.csv`: additional anesthetist requirements;
- `hc_output_extra_teams.csv`: additional surgical-team requirements;
- `hc_output_sequential_blocks.csv`: sequential-block indicators, currently
  generated for `F0` through `F3`;
- `model_F<n>.lp`: exported optimization model.

`F4` is the final phase of the current hierarchical solve.

Logs are written under `logs/` and each module's `logs/` directory. The current logger writes primarily to files, so a failed command may show little or no terminal output; inspect `logs/orchestrator.log` first. Existing root and immediate module log files are deleted at the start of every `main.py` invocation, including `--help`, so preserve any logs needed for an experiment before starting another run.

## Repository structure

```text
.
├── main.py                         # Command-line orchestrator
├── config/settings.json            # Runtime and experiment configuration
├── common/                         # Configuration, logging, I/O, and path helpers
├── modules/
│   ├── queue_policy/               # Patient-queue limits
│   ├── overtime/                   # Surgeries-per-block distributions
│   ├── preprocessing_blocks/       # Patient demand to block demand
│   ├── ot_scheduling/              # Pyomo scheduling model
│   ├── long_term/                  # Monthly proposed-policy simulation
│   ├── long_run/                   # Repeated-seed outputs
│   └── baseline_run/               # Baseline simulation
└── output/                         # Orchestrator runtime summary
```

## Citation and license

Apache 2.0 license. Please cite the following paper if you use this code: