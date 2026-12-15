import os

import numpy as np
import pandas as pd

from common.logging import get_logger
import common.paths as paths


class OvertimeInventoryModel:
    def __init__(self, module_root: str, surv_df: pd.DataFrame, pmf_df: pd.DataFrame, subspec: str, 
                 R: float = 1.0, C: float = 1.0, seed: int = 42, long_run_mode: bool = False):
        '''Overtime Inventory Model for determining optimal number of surgeries to plan.
        Args:
            module_root (str): Root directory of the module.
            surv_df (pd.DataFrame): DataFrame with survival probabilities.
            pmf_df (pd.DataFrame): DataFrame with cancellation probabilities.
            subspec (str): Subspecialty name.
            R (float, optional): Base cost factor. Defaults to 1.0.
            C (float, optional): Cancellation cost factor. Defaults to 1.0.
            long_run_mode (bool, optional): Flag indicating whether to run in long-run mode. Defaults to False.
        '''
        
        self.logger = get_logger("overtime.inventory", log_file=paths.Paths(module_root).project_root / "logs" / "overtime.log")
        self.logger.info(f"Initializing OvertimeInventoryModel for subspecialty: {subspec}")
        self.module_root = module_root
        self.surv_df = surv_df
        self.pmf_df = pmf_df
        self.gain = R
        self.C = C
        self.subspec = subspec
        self.seed = seed
        self.long_run_mode = long_run_mode
        
        np.random.seed(self.seed)

    def gain_f(self, k: int) -> float:
        '''Expected marginal gain from adding the kth surgery: R * P(X >= k).
        Args:
            k (int): Number of surgeries planned.
        Returns:
            float: Expected gain.
        '''
        self.logger.info(f"Calculating gain for k={k}")
        prob_val = self.surv_df.loc[self.surv_df['num_surg'] == (k - 1), 'prob_x_bigger_num_surgs']
        res = 0.0
        if prob_val.empty:
            return res
        res = self.gain * prob_val.values[0] # its a single value, so we take the first element
        self.logger.info(f"Gain for k={k}: {res}")
        
        return res


    def cancel_cost_f(self, c: np.ndarray) -> np.ndarray:
        '''Cancellation cost function.
        Args:
            c (np.ndarray): Number of cancellations.
            R (float, optional): Base cost factor. Defaults to 1.0.
        Returns:
            np.ndarray: Cancellation costs.
        '''
        res = self.C * (c ** 2)
        self.logger.info(f"Cancellation costs for c={c}: {res}")
        return res


    def expected_cancel_cost(self, k: int) -> float:
        '''Expected cancellation cost when planning k surgeries.
        Args:
            k (int): Number of surgeries planned.
        Returns:
            float: Expected cancellation cost.
        '''
        
        res = 0.0
        subset = self.pmf_df[self.pmf_df['num_surgs_planned'] == k]
        if subset.empty:
            return res
        res = np.sum(self.cancel_cost_f(subset['canc'].values) * subset['prob'].values)
        self.logger.info(f"Expected cancellation cost for k={k}: {res}")
        
        return res


    def expected_value(self, k: int) -> float:
        '''Expected marginal net value: gain at k minus the cost increase from k-1 to k.
        Args:
            k (int): Number of surgeries planned.
        Returns:
            float: Expected marginal net value.
        '''
        
        marginal_cost = self.expected_cancel_cost(k) - self.expected_cancel_cost(k - 1)
        res = self.gain_f(k) - marginal_cost
        self.logger.info(f"Expected marginal net value for k={k}: {res}")
        return res


    def build_gain_cost_df(self) -> pd.DataFrame:
        '''Build a DataFrame with marginal gain, cost, and net value for different k.
        Returns:
            pd.DataFrame: DataFrame with columns 'k', 'gain', 'cost', 'net_value'.
        '''
        
        self.logger.info(f"Building gain-cost DataFrame for subspecialty: {self.subspec}")
        max_k = self.pmf_df['num_surgs_planned'].max()
        ks = np.arange(1, max_k + 1)

        data = {
            'k': ks,
            'gain': np.array([self.gain_f(k) for k in ks]),
            # No planned surgeries means no cancellation cost: Q(0) = 0.
            'cost': np.diff([self.expected_cancel_cost(k) for k in ks], prepend=0.0),
        }
        data['net_value'] = data['gain'] - data['cost']

        res_df = pd.DataFrame(data)
        
        output_dir = self.module_root / 'output' if not self.long_run_mode else paths.Paths(self.module_root).project_root.parent / 'long_run' / 'output' / f'seed_{self.seed}' / 'overtime'
        output_dir = output_dir / 'gain_cost'
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        res_df.to_csv(output_dir / f"gain_cost_{self.subspec}.csv", index=False)
        self.logger.info(f"Gain-Cost DataFrame:\n{res_df}")
        
        return res_df
    
    def find_optimal_k(self) -> pd.DataFrame:
        '''Find the largest k with nonnegative expected marginal net value.
        Returns:
            int: Optimal number of surgeries to plan.
        '''
        
        self.logger.info(f"Finding optimal number of surgeries to plan (k*) for subspecialty: {self.subspec}")
        gain_cost_df = self.build_gain_cost_df()
        
        # With fixed capacity and R, C >= 0, marginal net values decrease with k.
        optimal_rows = gain_cost_df[gain_cost_df['net_value'] >= 0]
        if optimal_rows.empty:
            self.logger.info("No positive net value found. Optimal k is 0.")
            return 0
        optimal_row = optimal_rows.iloc[-1]
        
        self.logger.info(f"Optimal number of surgeries to plan (k*): {optimal_row['k']}")
        
        res = self.pmf_df[self.pmf_df['num_surgs_planned'] == optimal_row['k']]
        self.logger.info(f"PMF for optimal k*:\n{res}")
        
        return res
