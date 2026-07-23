from pathlib import Path
from typing import Dict, Any
from modules.queue_policy.q_limits import QLimits

from common.logging import get_logger
import common.paths as paths

def run(config: Dict[str, Any], project_root: Path, long_run_mode: bool = False) -> Dict[str, Any]:
    '''Run the queue policy module with the given configuration.
    
    Parameters:
        config (Dict[str, Any]): Configuration parameters for the queue policy module.
        project_root (Path): The root directory of the project.
        long_run_mode (bool): Flag indicating if the module is running in long-run mode.
    '''
    
    module_root = paths.Paths(project_root).module_root("queue_policy")
    logger = get_logger("queue_policy", log_file=module_root / "logs" / "queue_policy.log")
    logger.info("Starting queue_policy module")
    if not config.get("enabled", False):
        logger.info("queue_policy disabled in config; skipping")
        return {"module": "queue_policy", "skipped": True}
    
    q_limits = QLimits(tal=config.get("tal", 6), alpha=config.get("alpha", 0.95), 
                       seed=config.get("seed", 42), module_root=module_root, long_run_mode=long_run_mode)
    limits = q_limits.get_q_limits_loop()
    return limits