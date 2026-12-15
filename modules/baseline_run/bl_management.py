from pathlib import Path

from arrow import get
from common.logging import get_logger
from common import paths
from common.config import load_config
from common.patient_arrivals import load_patient_arrivals
from common.timing import measure_module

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
        
    def run_simulation(self, simulation_months: list[str], timings: list[dict[str, Any]] | None = None) -> Dict[str, Any]:
        '''Run the baseline management simulation for the specified number of months.

        Parameters:
            simulation_months (list[str]): Month labels to simulate
            timings (list, optional): Collector for monthly OT scheduling runtimes.
        '''
        logger = self.logger
        logger.info(f"Running baseline management simulation for {simulation_months} months")
        self.arrivals = load_patient_arrivals(
            self.module_root.resolve().parent.parent, self.seed,
            simulation_months, self.queue['subspec'].unique().tolist(),
        )
        
        for sim_month in range(len(simulation_months)):
            logger.info(f"Simulating month-{sim_month} ({simulation_months[sim_month]}) ({sim_month + 1} / {len(simulation_months)})")
            
            subspecs_all = self.queue['subspec'].unique().tolist()
            subspecs_to_schedule = []
            queues_dict = dict(zip(self.queue['subspec'], self.queue['size']))
            queues_to_blocks_dict = self.queues_to_blocks(queues_dict)
            
            results = {}
            project_root = Path(self.module_root).parent.parent
            config_path = project_root / "config"
            bl_config = load_config(config_path / "settings.json").get("modules", {}).get("baseline_run", {})
            with measure_module(timings, "ot_scheduling", self.seed, month=simulation_months[sim_month]):
                [results[sim_month], result_dict] = run_ot_scheduling_baseline(config=bl_config,
                                                          project_root=project_root, subspecs_all=subspecs_all, subspecs_to_schedule=subspecs_to_schedule,
                                                          month_name=simulation_months[sim_month], seed=self.seed, queues=queues_to_blocks_dict)
            
            logger.info(f"OT scheduling module completed for month-{sim_month} ({simulation_months[sim_month]})")
            self.decrement_queue(results[sim_month], sim_month)
            
            arrival_vals = self.define_patient_arrival_vals(subspecs_all, simulation_months[sim_month])
            logger.info(f"Patient arrivals for month-{sim_month} ({simulation_months[sim_month]}): {arrival_vals}")
            self.increment_queue(arrival_vals, sim_month)


    def define_patient_arrival_vals(self, subspecs, month):
        '''Read this month's shared scenario without consuming random numbers.'''
        return {subspec: int(self.arrivals.loc[(month, subspec)]) for subspec in subspecs}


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


    def queues_to_blocks(self, queues: Dict[str, int]) -> Dict[str, int]:
        '''Transform the queue sizes to the number of blocks needed for each subspecialty.'''

        blocks_needed = {}
        for subspec, queue_size in queues.items():
            blocks_needed[subspec] = self.transform_queue_size_to_blocks(subspec, queue_size)

        return blocks_needed


    def transform_queue_size_to_blocks(self, subspec: str, queue_size: int) -> int:
        '''Transform the queue size to the number of blocks needed for a given subspecialty.'''

        df_pmf = self.block_distributions
        mean_surgs_per_block = np.sum(df_pmf['num_surgs'] * df_pmf[subspec])
        blocks_needed = int(np.ceil(queue_size / mean_surgs_per_block))

        return blocks_needed
