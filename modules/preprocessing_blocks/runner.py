from typing import Any, Dict
from pathlib import Path

import common.paths as paths

from common.logging import get_logger
from modules.preprocessing_blocks.block_demand_calc import BlockDemandCalc

def run(config: Dict[str, Any], project_root: Path, results: Dict[str, Any], long_run_mode = False) -> Dict[str, Any]:
    '''Run the preprocessing blocks module: according to Q-limits values and number of surgs per block, 
    calculate block demand.
    
    Parameters:
        config (Dict[str, Any]): Configuration parameters for the preprocessing blocks module.
        project_root (Path): The root directory of the project.
        results (Dict[str, Any]): Results from previously run modules (queue_policy and overtime).
        long_run_mode (bool): Flag indicating whether to run in long-run mode.
    '''
    
    module_root = paths.Paths(project_root).module_root("preprocessing_blocks")
    logger = get_logger("preprocessing_blocks", log_file=module_root / "logs" / "preprocessing_blocks.log")
    
    seed = config.get("seed", 42)
    
    logger.info("Starting preprocessing blocks module")
    if not config.get("enabled", False):
        logger.info("preprocessing blocks disabled in config; skipping")
        return {"module": "preprocessing_blocks", "skipped": True}
    
    block_demand_calc = BlockDemandCalc(module_root=module_root, alpha=config.get("alpha", 0.05), seed=seed, long_run_mode=long_run_mode)
    
    check_subspecs(results["queue_policy"], results["overtime"])
    
    final_demand_values = block_demand_calc.calculate_block_demand(results["queue_policy"], results["overtime"], config)
    
    return final_demand_values

def check_subspecs(queue_policy_results: Dict[str, Any], overtime_results: Dict[str, Any]) -> None:
    '''Check that the subspecialties in queue policy results and overtime results match.
    
    Parameters:
        queue_policy_results (Dict[str, Any]): Results from the queue policy module.
        overtime_results (Dict[str, Any]): Results from the overtime module.
    '''
    
    subspecs_queue_policy = set(queue_policy_results.keys())
    subspecs_overtime = set(overtime_results.keys())
    
    if subspecs_queue_policy != subspecs_overtime:
        missing_in_overtime = subspecs_queue_policy - subspecs_overtime
        missing_in_queue_policy = subspecs_overtime - subspecs_queue_policy
        error_messages = []
        if missing_in_overtime:
            error_messages.append(f"Subspecialties missing in overtime results: {missing_in_overtime}")
        if missing_in_queue_policy:
            error_messages.append(f"Subspecialties missing in queue policy results: {missing_in_queue_policy}")
        raise ValueError("Mismatch in subspecialties between queue policy and overtime results: " + "; ".join(error_messages))