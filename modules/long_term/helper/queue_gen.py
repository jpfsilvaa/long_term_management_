import pandas as pd
import os
import numpy as np

def generate_queue(factor=1):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    surgery_demand_path = os.path.join(current_dir, '..', '..', 'queue_policy', 'input', 'distributions', 'tables')
    
    queue = {}    
    for file in os.listdir(surgery_demand_path):
        if file.endswith('.csv'):
            if 'demand_distribution_' in file:
                subspec = file.split('demand_distribution_')[1].split('.csv')[0]
                df = pd.read_csv(os.path.join(surgery_demand_path, file))
                queue[subspec] = factor * int(np.random.choice(df['demand'], p=df['probabilities']))
    queue = dict(sorted(queue.items()))
    
    return queue

def main():
    seed = 42
    np.random.seed(seed)
    factor = 6 # represents how much of the demand we want to simulate in the queue (e.g., 6 for 6 months of demand)
    queue = generate_queue(factor)
    
    df_queue = pd.DataFrame()
    df_queue['subspec'] = list(queue.keys())
    df_queue['size'] = list(queue.values())
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'input')
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    df_queue.to_csv(os.path.join(output_path, f'queue_size_{factor}_demand.csv'), index=False)

if __name__ == "__main__":
    main()