import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson
import pandas as pd
import os

src_dir = os.getcwd()
main_dir = os.path.dirname(src_dir)
data_dir = f"{main_dir}/input"
distributions_dir = f"{main_dir}/input/distributions"


def plot_demand_distribution(demand_prob_df, subspec, lambda_):
    '''Plot the demand probability distribution.

    Parameters:
        demand_prob_df (DataFrame): A DataFrame containing demand probabilities
        subspec (str): Subspec name
        lambda_ (float): Average demand (λ) for the Poisson distribution
    '''

    plt.figure()
    plt.bar(demand_prob_df['demand'], demand_prob_df['probabilities'], alpha=0.7,
            color="skyblue", label=f"Poisson (λ={lambda_})")
    plt.xlabel("Demanda")
    plt.ylabel("Probabilidade")
    plt.title(f"Distribuição de Poisson para demanda média = {lambda_} / Subespec {subspec}")
    plt.legend()
    plt.savefig(f"{distributions_dir}/figs/poisson_distribution_{subspec}.png")
    plt.close()
    # plt.show()


def truncate_low_values(pmf, threshold=1e-5):
    '''Truncate and normalize a probability mass function (PMF).

    Parameters:
        pmf (array-like): The original PMF values
        threshold (float): Values below this threshold will be set to zero
    Returns:
        pmf_trunc (array-like): The truncated PMF
    '''

    pmf_trunc = np.array(pmf)
    pmf_trunc[pmf_trunc < threshold] = 0
    return pmf_trunc


def normalize_pmf(pmf):
    '''Normalize a probability mass function (PMF).

    Parameters:
        pmf (array-like): The PMF values to be normalized
    Returns:
        pmf_normalized (array-like): The normalized PMF
    '''

    total = np.sum(pmf)
    if total > 0:
        pmf_normalized = pmf / total
    else:
        pmf_normalized = pmf
    return pmf_normalized


def create_demand_dataframe(subspec, lambda_):
    '''Create a demand probability DataFrame based on a Poisson distribution.

    Parameters:
        subspec (str): Subspec name
        lambda_ (float): Average demand (λ) for the Poisson distribution
    Returns:
        demand_prob_df (DataFrame): A DataFrame containing demand probabilities
    '''

    prob_sum = 0.999
    x_max = poisson.ppf(prob_sum, mu=lambda_)
    x = np.arange(0, int(x_max) + 1)

    pmf_raw = poisson.pmf(x, mu=lambda_)
    pmf_trunc = truncate_low_values(pmf_raw, threshold=1e-5)
    pmf_normalized = normalize_pmf(pmf_trunc)

    demand_prob_df = {'demand': x, 'probabilities': pmf_normalized}
    demand_prob_df = pd.DataFrame(demand_prob_df)

    plot_demand_distribution(demand_prob_df, subspec, lambda_)
    return demand_prob_df


def main():
    '''Main function to generate demand probability distributions for each subspecialty.'''

    demand_df = pd.read_csv(f"{data_dir}/max_surgeries_per_block.csv")
    demand_df['total_surgeries_per_month'] = demand_df['max_surgeries'] * demand_df['blocks']
    subspecs = demand_df['subspecialty'].unique()
    lambda_values = {}
    for subspec in subspecs:
        lambda_ = demand_df.loc[demand_df['subspecialty'] == subspec, 'total_surgeries_per_month'].values[0]
        factor = 1
        lambda_ = factor * lambda_
        lambda_values[subspec] = lambda_
        demand_prob_df = create_demand_dataframe(subspec, lambda_)
        demand_prob_df.to_csv(f"{distributions_dir}/tables/demand_distribution_{subspec}.csv", index=False)
        print(f"Demand distribution for subspec '{subspec}' with λ={lambda_} saved.")
    
    lambda_values_df = pd.DataFrame(list(lambda_values.items()), columns=['subspecialty', 'lambda'])
    lambda_values_df.to_csv(f"{distributions_dir}/tables/lambda_values.csv", index=False)


if __name__ == "__main__":
    if not os.path.exists(f"{distributions_dir}/tables"):
        os.makedirs(f"{distributions_dir}/tables")
    if not os.path.exists(f"{distributions_dir}/figs"):
        os.makedirs(f"{distributions_dir}/figs")
    main()
