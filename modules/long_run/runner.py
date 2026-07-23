from pathlib import Path
from common.paths import Paths

from typing import Dict, Any
import pandas as pd
import numpy as np

from common.logging import get_logger


def run(config: Dict[str, Any], project_root: Path) -> Dict[str, Any]:
    '''Run the main modules the number of times specified in the config, with different seeds for each run.
    
    Parameters:
        config (Dict[str, Any]): Configuration parameters for the long term management module.
        project_root (Path): The root directory of the project.
        
    Returns:
        Dict[str, Any]: Results and metadata from the OT scheduling run.
    '''
    
    # TODO: Take the funcionality from the main orchestrator and put it here.
        
