from calendar import week
import subprocess
from pathlib import Path
from common.paths import Paths

from typing import Dict, Any

from common.logging import get_logger
from modules.ot_scheduling.src.pyomo_solver.solver import OT_Solver


def run(config: Dict[str, Any], project_root: Path) -> Dict[str, Any]:
    '''Run the OT scheduling module with the given configuration.
    
    Parameters:
        config (Dict[str, Any]): Configuration parameters for the OT scheduling module.
        project_root (Path): The root directory of the project.
        
    Returns:
        Dict[str, Any]: Results and metadata from the OT scheduling run.
    '''
    
    module_root = Paths(project_root).module_root("ot_scheduling")
    logger = get_logger("ot_scheduling", log_level=config.get("log_level", "INFO"), 
                        log_file=module_root / "logs" / "ot_scheduling.log")
    solver = config.get("solver", "scip")
    month = config.get("month", "january")
    year = config.get("year", "2026")
    transplant_subspecs = config.get("transplant_subspecialties", [])
    instance = config.get("instance", "INST_JAN25")
    block_demand_file = Paths(project_root).module_root("preprocessing_blocks") / "output" / "block_demand.csv"

    logger.info("Starting OT scheduling module")
    solveModel(solver, instance, month, year, block_demand_file, module_root, transplant_subspecs)
    logger.info("OT scheduling module completed")
    
    return {
        "solver": solver,
        "month": month,
        "year": year,
        "instance": instance,
        "output_directory": str(module_root / "output" / f"{instance}")}
    
    
def run_lt(config: Dict[str, Any], project_root: Path, subspecs_all = None, subspecs_to_schedule = None,
           month_name = None, long_run_mode: bool = False, seed: int = 42, preallocated_blocks_dict = None,
           queues: Dict[str, int] = None) -> Dict[str, Any]:
    '''Run the OT scheduling module (long term mode: called from long_term.lt_management)
        with the given configuration.
    
    Parameters:
        config (Dict[str, Any]): Configuration parameters for the OT scheduling module.
        project_root (Path): The root directory of the project.
        subspecs_all (List[str]): List of all subspecialties.
        subspecs_to_schedule (List[str]): List of subspecialties to schedule.
        month_name (str): Name of the month for which to schedule.
        long_run_mode (bool): Flag indicating whether to run in long-run mode.
        seed (int): Random seed for reproducibility.
        
    Returns:
        Dict[str, Any]: Results and metadata from the OT scheduling run.
    '''
    
    module_root = Paths(project_root).module_root("ot_scheduling")
    logger = get_logger("ot_scheduling", log_level=config.get("log_level", "INFO"), 
                        log_file=module_root / ".." / "long_term" / "logs" / "ot_scheduling_lt.log")
    solver = config.get("solver", "scip")
    month = month_name.split("_")[0] if month_name else "january"
    year = month_name.split("_")[1] if month_name else "2025"
    transplant_subspecs = config.get("transplant_subspecialties", [])
    instance = f"INST_{month[:3].upper()}{year}" if month_name else "INST_JAN25"    
    block_demand_file = ""
    if long_run_mode:
        block_demand_file = module_root.parent / "long_run" / "output" / f"seed_{seed}" / "preprocessing_blocks" / "block_demand.csv"
    else:
        block_demand_file = Paths(project_root).module_root("preprocessing_blocks") / "output" / "block_demand.csv"

    logger.info("Starting OT scheduling module (long term mode call)")
    if preallocated_blocks_dict is not None:
        logger.info("Second round of allocation: using preallocated blocks for OT scheduling to allocate the remaining resources (long term mode call)")
        [allocated_blocks, result_dict] = solveModel(solver, instance, month, year, block_demand_file, module_root,
                                  transplant_subspecs, subspecs_all, subspecs_to_schedule, lt_mode=True,
                                  long_run_mode=long_run_mode, seed=seed, preallocated_blocks=preallocated_blocks_dict,
                                  queues=queues)
    else:
        logger.info("No preallocated blocks provided, solving OT scheduling model (long term mode call)")
        [allocated_blocks, result_dict] = solveModel(solver, instance, month, year, block_demand_file, module_root,
                                                     transplant_subspecs, subspecs_all, subspecs_to_schedule, lt_mode=True,
                                                    long_run_mode=long_run_mode, seed=seed, queues=queues)
    logger.info("OT scheduling module completed (long term mode call)")
    return [allocated_blocks, result_dict]


def run_baseline(config: Dict[str, Any], project_root: Path, subspecs_all = None, subspecs_to_schedule = None,
           month_name = None, seed = 42, queues: Dict[str, int] = None) -> Dict[str, Any]:
    '''Run the OT scheduling module with baseline configurations.
    
    Parameters:
        config (Dict[str, Any]): Configuration parameters for the OT scheduling module.
        project_root (Path): The root directory of the project.
        subspecs_to_schedule (List[str]): List of subspecialties to schedule.
        month_name (str): Name of the month for which to schedule.
        seed (int): Random seed for reproducibility.
        
    Returns:
        Dict[str, Any]: Results and metadata from the OT scheduling run.
    '''
    
    module_root = Paths(project_root).module_root("ot_scheduling")
    logger = get_logger("ot_scheduling", log_level=config.get("log_level", "INFO"), 
                        log_file=module_root / "logs" / "ot_scheduling_baseline.log")
    solver = config.get("solver", "scip")
    month = month_name.split("_")[0] if month_name else "january"
    year = month_name.split("_")[1] if month_name else "2025"
    transplant_subspecs = config.get("transplant_subspecialties", [])
    instance = f"INST_{month[:3].upper()}{year}" if month_name else "INST_JAN25"   
    block_demand_file = None # not used in baseline
    result_dict = {}

    logger.info("Starting Baseline OT scheduling module")
    [allocated_blocks, result_dict] = solveModel(solver, instance, month, year, block_demand_file, module_root,
                                  transplant_subspecs, subspecs_all, subspecs_to_schedule, seed=seed, baseline=True,
                                  queues=queues)
    logger.info("Baseline OT scheduling module completed")
    
    return [allocated_blocks, result_dict]


def solveModel(solver, instanceFolder, month, year, block_demand_file, module_root, 
               transplant_subspecs, subspecs_all, subspecs_to_schedule = None, lt_mode = False,
               queues: Dict[str, int] = None, long_run_mode = False, seed = 42, baseline=False,
               preallocated_blocks: Dict[str, int] = None):
    logger = get_logger("ot_scheduling")
    logger.info(f"Starting OT scheduling model solve (solver={solver}) instance={instanceFolder})")
    
    output_dir = module_root / "output" / f"{instanceFolder}"
    output_dir.mkdir(parents=True, exist_ok=True)

    solver = OT_Solver(solver, instanceFolder, month, year, transplant_subspecs, 
                       block_demand_file, module_root, subspecs_all, subspecs_to_schedule, lt_mode,
                       queues=queues, long_run_mode=long_run_mode, seed=seed, baseline=baseline,
                       preallocated_blocks=preallocated_blocks)
    [allocated_blocks, result_dict] = solver.solve()
    logger.info(f"OT scheduling model solve completed for instance={instanceFolder})")
    return [allocated_blocks, result_dict]