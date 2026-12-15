from pathlib import Path
from common.paths import Paths

from typing import Dict, Any
import pandas as pd
import numpy as np

from common.logging import get_logger
from common.timing import save_module_timings
from modules.baseline_run.bl_management import BLManagement
from modules.ot_scheduling.src.pyomo_solver.solver import OT_Solver


def run(config: Dict[str, Any], project_root: Path) -> Dict[str, Any]:
    '''Run the main OT scheduling module (with baseline configs) the number of times specified in 
        the config, with different seeds for each run.
    
    Parameters:
        config (Dict[str, Any]): Configuration parameters for the long term management module.
        project_root (Path): The root directory of the project.
        
    Returns:
        Dict[str, Any]: Results and metadata from the OT scheduling run.
    '''
    
    module_root = Paths(project_root).module_root("baseline_run")
    logger = get_logger("baseline_run", log_level=config.get("log_level", "INFO"), 
                        log_file=module_root / "logs" / "baseline_run.log")
    queue_name = config.get("queue", "initial_queue_0")
    simulation_months = config.get("simulation_months", 1)
    seeds = config.get("seeds", [42])
    
    lt_module_path = Paths(project_root).module_root("long_term")
    initial_queue = pd.read_csv(lt_module_path / "input" / f"{queue_name}.csv")
    
    block_dists = get_block_distributions(module_root, initial_queue)
    timings = []
    for seed in seeds:
        np.random.seed(seed)
        logger.info(f"Starting Baseline Run with seed {seed}")
        
        initial_queue = pd.read_csv(lt_module_path / "input" / f"{queue_name}.csv")
        bl_management = BLManagement(module_root=module_root, queue=initial_queue, seed=seed, block_distributions=block_dists)
        bl_management.run_simulation(simulation_months, timings=timings)
        
        logger.info(f"Baseline Run with seed {seed} completed")

    save_module_timings(timings, project_root, "baseline_run")
    
def get_block_distributions(module_root: Path, initial_queue: pd.DataFrame) -> Dict[str, Any]:
    '''Get block distributions for each subspecialty.'''
    
    block_dist = pd.read_csv(module_root / "input" / "block_distributions.csv")
    
    subspecs_in_queue = set(initial_queue['subspec'])
    # get the first column (num_surgs) and the columns corresponding to the subspecs in the queue
    cols_to_keep = ['num_surgs'] + [subspec for subspec in block_dist.columns if subspec in subspecs_in_queue]
    block_distributions = block_dist[cols_to_keep]
    
    return block_distributions
