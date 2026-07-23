from pathlib import Path
from typing import Dict, Any
from modules.queue_policy.q_limits import QLimits

from common.logging import get_logger
import common.paths as paths

from modules.overtime.newsvendor_conv import NewsvendorConv
from modules.overtime.inventory_model import OvertimeInventoryModel
import numpy as np
import pandas as pd

import os

def run(config: Dict[str, Any], project_root: Path, long_run_mode = False) -> Dict[str, Any]:
    '''Run the overtime management module with the given configuration.
    
    Parameters:
        config (Dict[str, Any]): Configuration parameters for the overtime management module.
        project_root (Path): The root directory of the project.
        long_run_mode (bool): Flag indicating whether to run in long-term mode.
    '''
    
    module_root = paths.Paths(project_root).module_root("overtime")
    logger = get_logger("overtime", log_file=module_root / "logs" / "overtime.log")
    logger.info("Starting overtime module")
    if not config.get("enabled", False):
        logger.info("overtime disabled in config; skipping")
        return {"module": "overtime", "skipped": True}
    
    seed = config.get("seed", 42)
    np.random.seed(seed)
    
    newsvendor = NewsvendorConv(module_root=module_root, seed=seed, long_run_mode=long_run_mode)
    
    prob_values = run_newsvendor_model(newsvendor, config)
    pmf_surgs_per_block = run_inventory_model(module_root, prob_values, config, seed, long_run_mode)
    
    return pmf_surgs_per_block

def run_newsvendor_model(newsvendor: NewsvendorConv, config: Dict[str, Any]) -> Dict[str, Any]:
    '''Run the newsvendor model for overtime management.
    
    Parameters:
        newsvendor (NewsvendorConv): An instance of the NewsvendorConv class.
        config (Dict[str, Any]): Configuration parameters for the overtime management module.
    '''
    
    logger = get_logger("overtime", log_file=newsvendor.module_root / "logs" / "overtime.log")
    logger.info("Running newsvendor model for overtime management")
    
    probs_all_subspecs = {}
    
    for subspec in newsvendor.surgeries_list:
        logger.info(f"Processing subspecialty: {subspec}")
        
        survival_probs, pmf = newsvendor.run_pipeline(subspec, config["overtime_cost"], config["idle_time_cost"],
                                                      config.get("BLOCK_SIZE_HOURS", 5), config.get("BIN_SIZE_MINUTES", 1))
        probs_all_subspecs[subspec] = (survival_probs, pmf)
        
    logger.info("Newsvendor model completed for all subspecialties. Results:")
    for subspec, result in probs_all_subspecs.items():
        logger.info(f"Subspecialty: {subspec}\n{result}")   
    
    return probs_all_subspecs


def run_inventory_model(module_root: Path, prob_values: Dict[str, Any], config: Dict[str, Any], seed: int, long_run_mode: bool) -> Dict[str, Any]:
    '''Run the inventory model for overtime management.
    
    Parameters:
        module_root (Path): The root directory of the overtime module.
        probs_fitting_cancel (Dict[str, Any]): Fitted probabilities from the newsvendor model.
        config (Dict[str, Any]): Configuration parameters for the overtime management module.
    '''
    
    logger = get_logger("overtime", log_file=module_root / "logs" / "overtime.log")
    logger.info("Running inventory model for overtime management")
    
    pmf_surgs_per_block = {}    
    for subspec, probs in prob_values.items():
        logger.info(f"Processing subspecialty: {subspec}")
        
        surv_df, pmf_df = probs
        
        inventory_model = OvertimeInventoryModel(
            module_root=module_root,
            surv_df=surv_df,
            pmf_df=pmf_df,
            subspec=subspec,
            R=config["gain"],
            C=config["cancellation_cost"], 
            seed=seed,
            long_run_mode=long_run_mode
        )
        
        pmf_optimal_k = inventory_model.find_optimal_k()
        pmf_surgs_per_block[subspec] = pmf_optimal_k
        logger.info(f"Optimal number of surgeries to plan for {subspec}: {pmf_optimal_k}")
        
        
    logger.info("Inventory model completed for all subspecialties.")    
    
    # convert the dict of dataframes to a single dataframe
    combined_df = pd.concat(pmf_surgs_per_block.values(), keys=pmf_surgs_per_block.keys())
    combined_df = combined_df.reset_index(level=1, drop=True).rename_axis('subspec').reset_index()
    
    output_dir = module_root / 'output' if not long_run_mode else paths.Paths(module_root).project_root.parent / 'long_run' / 'output' / f'seed_{seed}' / 'overtime' / 'pmf'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    combined_df.to_csv(output_dir / "pmfs_optimal_surgs_per_block.csv", index=False)
    
    return pmf_surgs_per_block