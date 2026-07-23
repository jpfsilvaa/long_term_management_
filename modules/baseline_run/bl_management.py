from pathlib import Path

from arrow import get
from common.logging import get_logger
from common import paths
from common.config import load_config

import os

import pandas as pd
import numpy as np

from typing import Dict, Any

from modules.ot_scheduling.runner import run_baseline as run_ot_scheduling_baseline

class BLManagement:
    def __init__(self, module_root='.', queue=None, seed=42, block_distributions=None) -> None:
        '''Initialize QLimits class.

        Parameters:
            module_root (str): The root directory of the module.
            queue (pd.DataFrame): The initial patient queue.
            seed (int): Random seed for reproducibility.
            block_distributions (pd.DataFrame): Prob. Dist. surgeries to happen within a block.
        '''
        
        self.module_root = Path(module_root)
        self.logger = get_logger("baseline_run.bl_management", log_file=self.module_root / "logs" / "baseline_run.log")
        self.queue = queue
        self.seed = seed
        self.block_distributions = block_distributions
        np.random.seed(seed)
        
    def run_simulation(self, simulation_months: int) -> Dict[str, Any]:
        '''Run the baseline management simulation for the specified number of months.

        Parameters:
            simulation_months (int): Number of months to simulate
        '''
        logger = self.logger
        logger.info(f"Running baseline management simulation for {simulation_months} months")
        
        for sim_month in range(len(simulation_months)):
            logger.info(f"Simulating month-{sim_month} ({simulation_months[sim_month]}) ({sim_month + 1} / {len(simulation_months)})")
            
            subspecs_all = self.queue['subspec'].unique().tolist()
            subspecs_to_schedule = []
            
            results = {}
            project_root = Path(self.module_root).parent.parent
            config_path = project_root / "config"
            bl_config = load_config(config_path / "settings.json").get("modules", {}).get("baseline_run", {})
            results[sim_month] = run_ot_scheduling_baseline(bl_config, 
                                                      project_root, subspecs_to_schedule,
                                                      simulation_months[sim_month], self.seed)
            
            logger.info(f"OT scheduling module completed for month-{sim_month} ({simulation_months[sim_month]})")
            self.decrement_queue(results[sim_month], sim_month)
            
            arrival_vals = self.define_patient_arrival_vals(subspecs_all)
            logger.info(f"Patient arrivals for month-{sim_month} ({simulation_months[sim_month]}): {arrival_vals}")
            self.increment_queue(arrival_vals, sim_month)


    def define_patient_arrival_vals(self, subspecs):
        '''Define patient arrival values for each subspecialty.'''
        
        arrival_dict = {}
        for subspec in subspecs:
            demand_file = Path(__file__).parent.parent.parent / "modules" / "queue_policy" / "input" / \
                "distributions" / "tables" / f"demand_distribution_{subspec.replace(' ', '_')}.csv"
            df_demand = pd.read_csv(demand_file)
            
            demand_values = df_demand['demand'].values
            probabilities = df_demand['probabilities'].values
            probabilities = np.clip(probabilities, 0, None)  # clip negative values to 0
            probabilities = probabilities / probabilities.sum()  # normalize to sum to 1
            
            arrival_dict[subspec] = self.pick_demand_val({'demand_values': demand_values, 'probabilities': probabilities})
            
        return arrival_dict


    def pick_demand_val(self, demand_dict: Dict[str, Any]) -> int:
        '''Randomly pick the demand value for a given subspecialty from the demand dictionary.'''
        
        demand_val = np.random.choice(
            demand_dict['demand_values'], p=demand_dict['probabilities'])
        return demand_val


    def increment_queue(self, arrival_vals: Dict[str, int], month: int) -> pd.DataFrame:
        '''Increment the patient queue based on arrival values.'''
        
        logger = get_logger("baseline_run")
        logger.info(f"Incrementing queue based on patient arrivals on month {month + 1}")
        
        for subspec, arrivals in arrival_vals.items():
            logger = get_logger("baseline_run")
            logger.info(f"Incrementing queue for subspecialty {subspec} by {arrivals} patients")
            
            self.queue.loc[self.queue['subspec'] == subspec, 'size'] += arrivals

        output_path = self.module_root.parent / "baseline_run" / "output" / f"seed_{self.seed}" / "updated_queues" / f"month_{month}"
        output_path.mkdir(parents=True, exist_ok=True)
        output_path = output_path / f"updated_queue_after_increment_month_{month}.csv"
        self.queue.to_csv(output_path, index=False)
    
    
    def decrement_queue(self, ot_scheduling_results: Dict[str, Any], month: int) -> pd.DataFrame:
        '''Decrement the patient queue based on surgeries scheduled in OT scheduling results.'''
        
        logger = get_logger("baseline_run")
        logger.info(f"Decrementing queue based on OT scheduling results for month {month + 1}")
        
        scheduled_blocks = {}
        scheduled_blocks = dict(zip(ot_scheduling_results['Specialty'].str.replace(' ', '_'), 
                                    ot_scheduling_results['Number of Blocks'].astype(int)))
        
        scheduled_blocks = {k: v for k, v in scheduled_blocks.items() 
                            if k not in ['Allocated_blocks', 'Total_blocks', 'Empty_blocks']}
        
        for subspec, blocks in scheduled_blocks.items():
            logger.info(f"Decrementing queue for subspecialty {subspec} by {blocks} surgeries")
            surgeries = self.get_num_surgs_realization(subspec, blocks, month)
            
            self.queue.loc[self.queue['subspec'] == subspec, 'size'] -= surgeries
            self.queue.loc[self.queue['subspec'] == subspec, 'size'] = max(self.queue.loc[self.queue['subspec'] == subspec, 'size'].iloc[0], 0)
            
        output_path = self.module_root.parent / "baseline_run" / "output" / f"seed_{self.seed}" / "updated_queues" / f"month_{month}"
        output_path.mkdir(parents=True, exist_ok=True)
        output_path = output_path / f"updated_queue_after_scheduling_month_{month}.csv"
        self.queue.to_csv(output_path, index=False)

    
    def get_num_surgs_realization(self, subspec: str, blocks: int, month: int) -> int:
        '''Get the number of surgeries realization for a given subspecialty and number of blocks.'''
        
        df_pmf = self.block_distributions       
        sum_surgeries_executed = 0
        planned_executed_surgs = {}
        probs = df_pmf[subspec].values
        probs = np.clip(probs, 0, None)  # clip negative values to 0
        df_pmf[subspec] = probs / probs.sum()
        default_planned_surgs_per_block = 1000 # baseline do not plan a specific number of surgeries per block, but we want to keep track of planned vs executed surgeries for record-keeping
        for b in range(1, blocks + 1):
            executed_surgs = np.random.choice(df_pmf[f'num_surgs'].values, p=df_pmf[subspec].values)
            sum_surgeries_executed += executed_surgs
            planned_executed_surgs[b] = [default_planned_surgs_per_block, executed_surgs]
        
        # save the realization for record-keeping
        output_path = self.module_root.parent / "baseline_run" / "output" / f"seed_{self.seed}" / "realization" / f"month_{month}"
        output_path.mkdir(parents=True, exist_ok=True)
        output_path = output_path / f"surgs_realization_{subspec}_month_{month}.csv"
        df_realization = pd.DataFrame.from_dict(planned_executed_surgs, orient='index', columns=['planned_surgs_per_block', 'executed_surgs'])
        df_realization.to_csv(output_path, index=False)
        
        return sum_surgeries_executed