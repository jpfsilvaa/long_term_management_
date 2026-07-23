from pathlib import Path
from common.paths import Paths

from typing import Dict, Any
import pandas as pd
import numpy as np

from common.logging import get_logger
from modules.long_term.lt_management import LTManagement


def run(config: Dict[str, Any], project_root: Path, long_run_mode: bool = False) -> Dict[str, Any]:
    '''Run the long term management module with the given configuration.
    
    Parameters:
        config (Dict[str, Any]): Configuration parameters for the long term management module.
        project_root (Path): The root directory of the project.
        long_run_mode (bool): Flag indicating whether to run in long-run mode.
        
    Returns:
        Dict[str, Any]: Results and metadata from the OT scheduling run.
    '''
    
    module_root = Paths(project_root).module_root("long_term")
    logger = get_logger("long_term", log_level=config.get("log_level", "INFO"), 
                        log_file=module_root / "logs" / "long_term.log")
    
    queue_name = config.get("queue", "initial_queue_0")
    simulation_months = config.get("simulation_months", 1)
    seed = config.get("seed", 42)
    np.random.seed(seed)
    
    logger.info("Starting Long Term Management module")
    queue = pd.read_csv(module_root / "input" / f"{queue_name}.csv")
    q_limits_dict = read_queue_policy_results(project_root)
    r_vals = define_r_vals(project_root, q_limits_dict)
    
    lt_management = LTManagement(module_root=module_root, queue=queue, q_limits_dict=q_limits_dict, 
                                 r_vals=r_vals, long_run_mode=long_run_mode, seed=seed)
    result = lt_management.run_simulation(simulation_months)
    logger.info("Long Term Management module completed")
    
    return result


def read_queue_policy_results(project_root: Path) -> Dict[str, Any]:
        '''Read queue policy results from the output file.'''
        
        queue_policy_file = project_root / "modules" / "queue_policy" / "output" / "q_limits" / "q_limits_all_subspecs.csv"
        q_limits_df = pd.read_csv(queue_policy_file)
        q_limits_dict = {}
        for _, row in q_limits_df.iterrows():
            subspec = row['subspec']
            q_limits_dict[subspec] = (row['Q_lb'], row['Q_ub'])
        
        return q_limits_dict


def define_r_vals(project_root, q_limits_dict: Dict[str, Any]) -> Dict[str, float]:
    '''Define R values for each subspecialty based on Q-limits.'''
    
    r_vals = {}
    for subspec, (q_lb, q_ub) in q_limits_dict.items():
        r_vals[subspec] = np.ceil((q_lb + q_ub) / 2)
    
    
    # save r_vals to output file
    r_vals_df = pd.DataFrame({
        'subspec': list(r_vals.keys()),
        'r_val': list(r_vals.values())
    })
    
    path_to_r_vals = Paths(project_root).module_root("long_term") / "output" / f"r_vals.csv"
    if not path_to_r_vals.parent.exists():
        path_to_r_vals.parent.mkdir(parents=True, exist_ok=True)
    
    r_vals_df.to_csv(path_to_r_vals, index=False)
    
    return r_vals