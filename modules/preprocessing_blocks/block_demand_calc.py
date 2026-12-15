import os
from pathlib import Path
from typing import Dict, Any
from common.logging import get_logger

import pandas as pd
import numpy as np
from scipy.signal import fftconvolve


class BlockDemandCalc():
    '''Class to calculate block demand for surgeries.'''
    
    def __init__(self, module_root: Path, alpha: float = 0.9, seed: int = 42, long_run_mode: bool = False, calculate_queues: bool = False) -> None:
        self.module_root = module_root
        self.alpha = alpha
        self.seed = seed
        self.long_run_mode = long_run_mode
        self.calculate_queues = calculate_queues
        
        self.logger = get_logger("preprocessing_blocks.block_demand_calc", log_file=module_root / "logs" / "preprocessing_blocks.log")

        if long_run_mode:
            self.output_dir = self.module_root.parent / 'long_run' / 'output' / f'seed_{self.seed}' / 'preprocessing_blocks'
        elif calculate_queues:
            self.output_dir = self.module_root.parent / 'long_run' / 'output' / f'seed_{self.seed}' / 'preprocessing_blocks' / 'queues_in_blocks'
        else:
            self.output_dir = self.module_root / 'output'
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
    

    def find_blocks_for_q(self, pmf_surgs_per_block: pd.DataFrame, q_limit: int, subspec: str) -> int:
        """Find the minimum number of blocks k such that: P(S_k >= q_limit) >= alpha

        where S_k is the sum of surgeries over k independent blocks.
        """

        alpha = self.alpha
        logger = self.logger

        logger.info(f"Finding number of blocks for subspecialty {subspec} to cover Q-limit {q_limit} with alpha {alpha}")

        # Build PMF vector for one block
        max_surgs = pmf_surgs_per_block["num_surgs_i"].max()
        prob_vector = np.zeros(max_surgs + 1)

        prob_vector[pmf_surgs_per_block["num_surgs_i"].values] = pmf_surgs_per_block["prob"].values

        # Sanity check
        pmf_sum = prob_vector.sum()
        if not np.isclose(pmf_sum, 1.0, atol=1e-10):
            raise ValueError(F"PMF does not sum to 1 (sum={pmf_sum}) for subspecialty {subspec}")

        expected_per_block = np.dot(np.arange(len(prob_vector)), prob_vector)

        logger.info(f"PMF validated. E[surgeries per block] = {expected_per_block:.4f}")

        # Initialize distribution for k = 1
        pmf_k = prob_vector.copy()
        blocks = 1

        # Iterate until P(S_k >= Q) >= alpha
        while True:
            cdf_k = np.cumsum(pmf_k)

            # Only check condition if Q is within support
            if len(cdf_k) - 1 >= q_limit:
                prob_ge_q = 1.0 - cdf_k[q_limit - 1]

                logger.info(f"[{subspec}] blocks={blocks}, "
                    f"P(S_k >= {q_limit}) = {prob_ge_q:.4f}")

                if prob_ge_q >= alpha:
                    logger.info(
                        f"Stopping: {blocks} blocks cover Q={q_limit} "
                        f"with probability {prob_ge_q:.4f} >= {alpha}"
                    )
                    break
            else:
                logger.info(
                    f"[{subspec}] blocks={blocks}, "
                    f"support max={len(cdf_k)-1} < Q={q_limit}"
                )

            # Expected value sanity check
            expected_total = blocks * expected_per_block
            if expected_total < 0.2 * q_limit:
                logger.debug(
                    f"Expected total surgeries ({expected_total:.2f}) "
                    f"is still far below Q={q_limit}"
                )

            # Convolve to get distribution for next block
            pmf_k = fftconvolve(pmf_k, prob_vector)
            pmf_k = np.maximum(pmf_k, 0)
            pmf_k = pmf_k / pmf_k.sum()            
            blocks += 1

        # Save final PMF for debugging / inspection 
        cum_df = pd.DataFrame({
            "num_surg": np.arange(len(pmf_k)),
            "pmf": pmf_k,
            "cdf": np.cumsum(pmf_k)
        })

        output_path = (
            self.output_dir / "distributions"
        )
        
        if not self.calculate_queues:
            os.makedirs(output_path, exist_ok=True)
            output_path = output_path / f"cumulative_distribution_{subspec}_q{q_limit}_alpha{alpha}.csv"
            cum_df.to_csv(output_path, index=False)
            logger.info(f"Final distribution saved to {output_path}")

        return blocks
    
        
    def calculate_block_demand(self, queue_policy_results: Dict[str, Any], overtime_results: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
        '''Calculate block demand based on Q-limits and number of surgeries per block.
        
        Parameters:
            queue_policy_results (Dict[str, Any]): Results from the queue policy module.
            overtime_results (Dict[str, Any]): Results from the overtime management module.
            config (Dict[str, Any]): Configuration parameters for the preprocessing blocks module.
        '''
        
        self.logger.info("Calculating block demand")
        
        block_demand = {}        
        for subspec, q_limit in queue_policy_results.items():
            if subspec in overtime_results:
                lower_q = q_limit[0]
                upper_q = q_limit[1]
                pmf_surgs = overtime_results[subspec]
                
                if lower_q == 0 and upper_q == 0:
                    self.logger.info(f"Both Q-limits are 0 for subspecialty {subspec}, setting block demand to 0.")
                    block_demand[subspec] = {
                        "upper_q_blocks": 0,
                        "lower_q_blocks": 0
                    }
                    continue
                
                # upper_q_blocks = self.find_blocks_for_q(pmf_surgs, upper_q, subspec)
                upper_q_blocks = 0
                lower_q_blocks = self.find_blocks_for_q(pmf_surgs, lower_q, subspec)
                block_demand[subspec] = {
                    "upper_q_blocks": upper_q_blocks,
                    "lower_q_blocks": lower_q_blocks
                }
                self.logger.info(f"Subspecialty: {subspec}, Upper Q blocks: {upper_q_blocks}, Lower Q blocks: {lower_q_blocks}")
            else:
                self.logger.warning(f"Subspecialty {subspec} not found in overtime results; skipping.")
        
        output_path = self.output_dir / "block_demand.csv"
        block_demand_df = pd.DataFrame.from_dict(block_demand, orient='index')
        block_demand_df.index.name = 'subspec'        
        block_demand_df.to_csv(output_path)
        self.logger.info(f"Block demand results saved to {output_path}")
        
        return block_demand

    def calculate_queue_size_in_blocks(self, queue_sizes: Dict[str, int], overtime_results: Dict[str, Any]) -> Dict[str, int]:
        '''Transform queue sizes from number of surgeries to number of blocks based on the distribution of surgeries per block.

        Parameters:
            queue_sizes (Dict[str, int]): Dictionary of queue sizes for each subspecialty.
            overtime_results (Dict[str, Any]): Results from the overtime management module.
        '''

        block_demand = {}
        for subspec, queue_size in queue_sizes.items():
            if subspec in overtime_results:
                queue_size = queue_sizes[subspec]
                pmf_surgs = overtime_results[subspec]

                if queue_size == 0:
                    self.logger.info(f"Queue size is 0 for subspecialty {subspec}, setting block demand to 0.")
                    block_demand[subspec] = 0
                    continue

                queue_size_blocks = self.find_blocks_for_q(pmf_surgs, queue_size, subspec)
                block_demand[subspec] = queue_size_blocks
                self.logger.info(f"Subspecialty: {subspec}, Queue size in blocks: {queue_size_blocks}")
            else:
                self.logger.warning(f"Subspecialty {subspec} not found in overtime results; skipping.")

        return block_demand