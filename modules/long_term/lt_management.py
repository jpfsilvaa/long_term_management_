from pathlib import Path
from common.logging import get_logger
from common import paths
from common.config import load_config
from common.patient_arrivals import load_patient_arrivals
from common.timing import measure_module

import pandas as pd
import numpy as np

from typing import Dict, Any

from modules.ot_scheduling.runner import run_lt as run_ot_scheduling_lt
from modules.preprocessing_blocks.block_demand_calc import BlockDemandCalc

class LTManagement:
    def __init__(self, module_root='.', queue=None, q_limits_dict=None, r_vals=None, long_run_mode=False, seed=42,
                 overtime_results=None) -> None:
        '''Initialize QLimits class.

        Parameters:
            tal (int): Waiting time constraint (months)
            alpha (float): Significance level
            module_root (Path): The root directory of the module
        '''
        
        self.module_root = Path(module_root)
        self.logger = get_logger("long_term.lt_management", log_file=self.module_root / "logs" / "long_term.log")
        self.queue = queue
        self.q_limits_dict = q_limits_dict
        self.r_vals = r_vals
        self.long_run_mode = long_run_mode
        self.seed = seed
        self.overtime_results = overtime_results
        
        # Stream 1 is for surgeries; arrivals use default_rng(seed) separately.
        # Keep this generator alive across months so the sequence advances.
        self.rng = np.random.default_rng([1, seed])

    def run_simulation(self, simulation_months: list[str], timings: list[dict[str, Any]] | None = None) -> Dict[str, Any]:
        '''Run the long term management simulation for the specified number of months.

        Parameters:
            simulation_months (list[str]): Month labels to simulate
            timings (list, optional): Collector for monthly OT scheduling runtimes.
        '''
        logger = self.logger
        logger.info(f"Running long term management simulation for {simulation_months} months")
        self.arrivals = load_patient_arrivals(
            self.module_root.resolve().parent.parent, self.seed,
            simulation_months, self.queue['subspec'].unique().tolist(),
        )
        
        for sim_month in range(len(simulation_months)):
            logger.info(f"Simulating month-{sim_month} ({simulation_months[sim_month]}) ({sim_month + 1} / {len(simulation_months)})")
            
            subspecs_all = self.queue['subspec'].unique().tolist()
            subspecs_to_schedule = []
            queue_sizes = self.queue.set_index('subspec')['size'].to_dict()
            queue_sizes_blocks = self.trasform_queue_sizes_to_blocks(queue_sizes)
            
            for subspec, r_val in self.r_vals.items():
                queue_size = self.queue[self.queue['subspec'] == subspec]['size'].iloc[0]
                if queue_size > r_val:
                    logger.info(f"{subspec} has queue size {queue_size} exceeding R={r_val}; scheduling surgeries")
                    subspecs_to_schedule.append(subspec)
                else:
                    logger.info(f"{subspec} has queue size {queue_size} within R={r_val}; no scheduling needed")
            
            results = {}
            # if subspecs_to_schedule:
            logger.info(f"Subspecialties to schedule on month-{sim_month} ({simulation_months[sim_month]}) "
                        f"({len(subspecs_to_schedule)} subspecs of {len(subspecs_all)}): {subspecs_to_schedule}")
            
            if not self.ot_scheduling_input_exists(self.module_root.parent):
                raise ValueError("To run ot_scheduling module, it requires preprocessing_blocks results first.")
            
            project_root = Path(self.module_root).parent.parent
            config_path = project_root / "config"
            lt_config = load_config(config_path / "settings.json").get("modules", {}).get("long_term", {})
            with measure_module(timings, "ot_scheduling", self.seed, month=simulation_months[sim_month]):
                [results[sim_month], result_dict] = run_ot_scheduling_lt(config=lt_config,
                                                            project_root=project_root, subspecs_all=subspecs_all, subspecs_to_schedule=subspecs_to_schedule,
                                                            month_name=simulation_months[sim_month], long_run_mode=self.long_run_mode, seed=self.seed,
                                                            queues=queue_sizes_blocks)
            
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
        
        logger = get_logger("long_term")
        logger.info(f"Incrementing queue based on patient arrivals on month {month + 1}")
        
        for subspec, arrivals in arrival_vals.items():
            logger = get_logger("long_term")
            logger.info(f"Incrementing queue for subspecialty {subspec} by {arrivals} patients")
            
            self.queue.loc[self.queue['subspec'] == subspec, 'size'] += arrivals

        output_path = ""
        if self.long_run_mode:
            output_path = self.module_root.parent / "long_run" / "output" / f"seed_{self.seed}" / "updated_queues" / f"month_{month}"
        else:
            output_path = self.module_root / "output" / "updated_queues" / f"month_{month}"
        
        output_path.mkdir(parents=True, exist_ok=True)
        output_path = output_path / f"updated_queue_after_increment_month_{month}.csv"
        self.queue.to_csv(output_path, index=False)
    
    
    def decrement_queue(self, ot_scheduling_results: Dict[str, Any], month: int) -> pd.DataFrame:
        '''Decrement the patient queue based on surgeries scheduled in OT scheduling results.'''
        
        logger = get_logger("long_term")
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
            
        output_path = ""
        if self.long_run_mode:
            output_path = self.module_root.parent / "long_run" / "output" / f"seed_{self.seed}" / "updated_queues" / f"month_{month}"
        else:
            output_path = self.module_root / "output" / "updated_queues" / f"month_{month}"
        output_path.mkdir(parents=True, exist_ok=True)
        output_path = output_path / f"updated_queue_after_scheduling_month_{month}.csv"
        self.queue.to_csv(output_path, index=False)

    
    def get_num_surgs_realization(self, subspec: str, blocks: int, month: int) -> int:
        '''Get the number of surgeries realization for a given subspecialty and number of blocks.'''
        
        if self.long_run_mode:
            demand_file = self.module_root.parent / "long_run" / "output" / f"seed_{self.seed}" / "overtime" / "pmf" / f"pmfs_optimal_surgs_per_block.csv"
        else:
            demand_file = self.module_root.parent / "overtime" / "output" / f"pmfs_optimal_surgs_per_block.csv"
        
        df_pmf = pd.read_csv(demand_file)
        df_pmf = df_pmf[df_pmf['subspec'] == subspec]
        
        sum_surgeries_executed = 0
        planned_executed_surgs = {}
        planned_surgs = df_pmf['num_surgs_planned'].values[0]
        probs = np.clip(df_pmf['prob'].values, 0, None)
        df_pmf['prob'] = probs / probs.sum()
        for b in range(1, blocks + 1):
            executed_surgs = self.rng.choice(df_pmf[f'num_surgs_i'], p=df_pmf['prob'].values)
            sum_surgeries_executed += executed_surgs
            planned_executed_surgs[b] = [planned_surgs, executed_surgs]
        
        # save the realization for record-keeping
        output_path = ""
        if self.long_run_mode:
            output_path = self.module_root.parent / "long_run" / "output" / f"seed_{self.seed}" / "realization" / f"month_{month}"
        else:
            output_path = self.module_root / "output" / "realization" / f"month_{month}"
        
        output_path.mkdir(parents=True, exist_ok=True)
        output_path = output_path / f"surgs_realization_{subspec}_month_{month}.csv"
        df_realization = pd.DataFrame.from_dict(planned_executed_surgs, orient='index', columns=['planned_surgs_per_block', 'executed_surgs'])
        df_realization.to_csv(output_path, index=False)
        
        return sum_surgeries_executed
    

    def ot_scheduling_input_exists(self, project_root: Path) -> bool:
        '''Check if the file generated by preprocessing_blocks module exists.
        Args:
            project_root (Path): The root directory of the project.
        Returns:
            bool: True if the file exists, False otherwise.
        '''
        
        if self.long_run_mode:
            block_demand_file = project_root / "long_run" / "output" / f"seed_{self.seed}" / "preprocessing_blocks" / "block_demand.csv"
        else:
            block_demand_file = project_root / "preprocessing_blocks" / "output" / "block_demand.csv"
        
        return block_demand_file.exists()

    def trasform_queue_sizes_to_blocks(self, queue_sizes: Dict[str, int]) -> Dict[str, int]:
        '''Transform queue sizes (number of patients) to number of blocks based on the average number of patients per block
        using the same approach as in the preprocessing_blocks module.
        Args:
            queue_sizes (Dict[str, int]): Dictionary of queue sizes (number of patients) for each subspecialty.
        Returns:
            Dict[str, int]: Dictionary of queue sizes transformed to number of blocks for each subspecialty.
        '''
        queue_sizes_blocks = {}
        blockCalc = BlockDemandCalc(module_root=self.module_root, seed=self.seed,
                                    long_run_mode=self.long_run_mode, calculate_queues=True)
        queue_sizes_blocks = blockCalc.calculate_queue_size_in_blocks(queue_sizes, self.overtime_results)

        return queue_sizes_blocks
