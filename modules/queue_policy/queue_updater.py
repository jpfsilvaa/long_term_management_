import pandas as pd

from common import logging
from pathlib import Path

class QueueUpdater:
    def __init__(self, module_root: Path, log: logging.Logger):
        self.module_root = module_root
        self.log = log
        self.queue = pd.read_csv(f"{module_root}/input/initial_queue.csv")
        self.subspecialties = self.queue['subspecialty'].unique()
        
    
    def decrement_queues(self, completed_cases: pd.DataFrame, month) -> None:
        '''Decrement the queues for every subspecialty based on completed cases.'''
        
        for subspec in self.subspecialties:
            completed_count = completed_cases[completed_cases['subspecialty'] == subspec].shape[0]
            self.log.info(f"Decrementing queue for subspecialty '{subspec}' by {completed_count} completed cases.")
            self.queue.loc[self.queue['subspecialty'] == subspec, 'size'] -= completed_count

        self.queue['size'] = self.queue['size'].apply(lambda x: max(x, 0))  # Ensure no negative sizes
        self.save_updated_queues(self.module_root / f"output/decremented_queue_month_{month}.csv")
    
    
    def increment_queues(self, new_referrals: pd.DataFrame, month) -> None:
        '''Increment the queues for every subspecialty based on new referrals.'''
        
        for subspec in self.subspecialties:
            referral_count = new_referrals[new_referrals['subspecialty'] == subspec].shape[0]
            self.log.info(f"Incrementing queue for subspecialty '{subspec}' by {referral_count} new referrals.")
            self.queue.loc[self.queue['subspecialty'] == subspec, 'size'] += referral_count
    
        self.save_updated_queues(self.module_root / f"output/incremented_queue_month_{month}.csv")
    
    def save_updated_queues(self, output_path: Path) -> None:
        '''Save the updated queues to the specified output path.'''
        
        self.queue.to_csv(output_path, index=False)
        self.log.info(f"Updated queues saved to {output_path}")
        
    
    