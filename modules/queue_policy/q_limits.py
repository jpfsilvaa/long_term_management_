import sys
import pandas as pd
import os
import numpy as np
import pyomo.environ as pyo

from common.logging import get_logger
from common import paths

class QLimits:
    def __init__(self, tal=6, alpha=0.05, seed=42, module_root='.', long_run_mode=False) -> None:
        '''Initialize QLimits class.

        Parameters:
            tal (int): Waiting time constraint (months)
            alpha (float): Significance level
            seed (int): Random seed for reproducibility
            module_root (Path): The root directory of the module
            long_run_mode (bool): Flag indicating if the module is running in long-run mode
        '''
        self.tal = tal
        self.alpha = alpha
        self.seed = seed
        self.module_root = module_root
        self.long_run_mode = long_run_mode
        
        np.random.seed(self.seed)
        self.log = get_logger("queue_policy", log_file=paths.Paths(module_root).project_root / "logs" / "queue_policy.log")


    def calculate_monthly_batches_prob(self, Q, demand_probs_df, subspec):
        '''Calculate the probability of forming batches of patients based on demand probabilities.

        Parameters:
            Q (int): Patient's batch size
            demand_probs_df (DataFrame): A DataFrame containing patient's demand
            probabilities.
            subspec (str): Subspec name

        Returns:
            batches_probs_df (DataFrame): A DataFrame containing the probabilities of forming batches
        '''

        max_demand = demand_probs_df["demand"].max()
        max_batches = int(np.ceil(max_demand / Q))

        # Creating column names for all possible batch counts
        batch_cols = [f"prob_of_forming_{i}_batch" for i in range(max_batches + 1)]

        # Initializing DataFrame with proper structure
        batches_probs_df = pd.DataFrame({
            "z": range(Q),
            **{col: 0.0 for col in batch_cols}
        })

        # Vectorized calculation for each batch count and z value
        for j in range(max_batches + 1):
            for i in range(Q):
                # The idea is: Given i patients in the queue, what is the
                # probability of forming j batches of size Q according to the
                # demand probabilities?
                lower_bound = max(0, (Q * j) - i)
                upper_bound = (Q * j) + (Q - i)
                mask = (demand_probs_df["demand"] >= lower_bound) & \
                    (demand_probs_df["demand"] < upper_bound)
                prob_value = demand_probs_df.loc[mask, "probabilities"].sum()
                batches_probs_df.loc[i, f"prob_of_forming_{j}_batch"] = prob_value

        self.log.info(f"Monthly batches probabilities for Q={Q} (subspec={subspec}):\n{batches_probs_df}")
        return batches_probs_df


    def read_demands(self, file_path):
        '''Read demand probabilities from a CSV file.'''

        self.log.info(f"Reading demand probabilities from {file_path}")
        df = pd.read_csv(file_path, index_col=0).T.reset_index()
        df.columns = ["demand", "probabilities"]
        df = df.astype({"demand": int, "probabilities": float})
        print(df)
        return df


    def solve_linear_system(self, rho, transition_matrix, Q, subspec):
        '''Solve the linear system defined by the transition matrix and the
            steady-state probabilities.

            We know that pi_0 = 1 - rho,
            then we use it to find the other pi values according to the
            transition matrix.

            Parameters:
                rho (float): calculated before (1 - expected demand)
                transition_matrix (DataFrame): The transition matrix for the Markov chain
                tal (int): Waiting time constraint (months)
                Q (int): The total number of batches
                subspec (str): Subspec name

            Returns:
                list: The steady-state probabilities
        '''

        model = pyo.ConcreteModel()
        model.pi = pyo.Var(range(self.tal + 1), domain=pyo.NonNegativeReals)

        model.constraints = pyo.ConstraintList()
        model.constraints.add(model.pi[0] == 1 - rho)
        for i in range(self.tal):  # tal-1 columns are enough, bc we already have pi_0
            model.constraints.add(
                sum(transition_matrix.iloc[j, i] * model.pi[j]
                    for j in range(self.tal + 1)) == model.pi[i]
            )

        model.obj = pyo.Objective(expr=0, sense=pyo.maximize)

        solver = pyo.SolverFactory('scip')
        model.write(f"{self.module_root}/output/q_limits/{subspec}/s_states_lsys_Q-{Q}_tal-{self.tal}_subspec-{subspec}.lp")
        results = solver.solve(model)
        if results.solver.status == pyo.SolverStatus.ok:
            self.log.info(f"Solver found a solution for Q={Q}, tal={self.tal} and subspec={subspec}.")
            self.log.info([f'pi{i}: {model.pi[i].value}' for i in range(self.tal + 1)])
        else:
            self.log.warning(f"Solver did not find a solution for Q={Q}, tal={self.tal} and subspec={subspec}.")
            raise Exception("Solver did not find an optimal solution.")

        return [model.pi[i].value for i in range(self.tal + 1)]


    def define_transition_matrix(self, k_values, Q, subspec):
        '''Define the transition matrix for the Markov chain.

        Parameters:
            tal (int): Waiting time constraint (months)
            k_values (DataFrame): The k values (from the batch probabilities)
            Q (int): The total number of batches
            subspec (str): Subspec name

        Returns:
            matrix (DataFrame): The transition matrix for the Markov chain
        '''

        matrix = pd.DataFrame(
            np.zeros((self.tal + 1, self.tal + 1)),
            index=range(self.tal + 1),
            columns=range(self.tal + 1)
        )

        k_vals = k_values.loc[0].values
        num_k_vals = len(k_vals)

        for i in range(matrix.shape[0]):
            # Calculate the starting column for k values in this row
            # (the first two rows will have k values in the first two columns)
            start_col = max(0, i - 1)

            # Calculate how many k values we can fit in this row
            remaining_cols = matrix.shape[1] - start_col
            num_vals_to_place = min(num_k_vals, remaining_cols)

            # Place the k values
            matrix.iloc[i, start_col:start_col +
                        num_vals_to_place] = k_vals[:num_vals_to_place]

        self.log.info(f"Transition matrix for Q={Q} and tal={self.tal} (subspec={subspec}):\n{matrix}")
        return matrix


    def validating_k_values(self, k_values, rho):
        '''Validate k values against the expected rho.

        Parameters:
            k_values (DataFrame): The k values for the system
            rho (float): The expected rho value
        '''

        exp_k_values = sum(i * k_values.iloc[0, i]
                        for i in range(len(k_values.columns)))
        # print(f"rho (1 - exp_demand): {rho}")
        # print(f"Expected k values: {exp_k_values}")

        epsilon = 1e-10
        assert abs(rho - exp_k_values) < epsilon


    def define_k_values(self, monthly_batches_prob_df, Q, subspec):
        '''Define k values for the system.

            Parameters:
                monthly_batches_prob_df (DataFrame): The monthly batch probabilities
                Q (int): The total number of batches
                subspec (str): Subspec name

            Returns:
                k_values (DataFrame): The k values for the system
        '''

        batch_cols = [
            col for col in monthly_batches_prob_df.columns if col.startswith('prob_of_forming_')
        ]

        k_values = pd.DataFrame([{
            i: monthly_batches_prob_df[col].sum() / Q
            for i, col in enumerate(batch_cols)
        }])

        self.log.info(f"k values for Q={Q} and tal={self.tal} (subspec={subspec}):\n{k_values}")
        return k_values


    def find_Qlb(self, Q, demand_probs_df, exp_demand, subspec):
        '''Find lower bound for Q.

        Parameters:
            Q (int): The initial value of Q
            demand_probs_df (DataFrame): The demand probabilities DataFrame
            exp_demand (float): The expected demand
            tal (int): Waiting time constraint (months)
            alpha (float): The significance level
            subspec (str): Subspec name

        Returns:
            int: The lower bound for Q
        '''

        steady_state_values = []
        q_val = Q

        while not sum(steady_state_values) > (1 - self.alpha):
            self.log.info(f"Calculating for Q={q_val} and tal={self.tal} (subspec={subspec})...")

            monthly_batches_prob_df = self.calculate_monthly_batches_prob(q_val, demand_probs_df, subspec)

            # Calculating k values (sum of batch probabilities divided by Q)
            k_values = self.define_k_values(monthly_batches_prob_df, q_val, subspec)
            rho = (exp_demand / q_val)
            self.validating_k_values(k_values, rho)

            transition_matrix = self.define_transition_matrix(k_values, q_val, subspec)
            steady_state_values = self.solve_linear_system(rho, transition_matrix, q_val, subspec)

            self.log.info(f"Sum of steady-state values for Q={q_val}, tal={self.tal} \
                    and alpha={self.alpha} (subspec={subspec}): \n{sum(steady_state_values)}")
            q_val += 1

        self.log.info(f"Lower bound for Q (subspec={subspec}): {q_val - 1}")
        return q_val - 1


    def find_Qub(self, Q, demand_probs_df, exp_demand, subspec):
        '''Find upper bound for Q.

        Parameters:
            Q (int): The initial value of Q
            demand_probs_df (DataFrame): The demand probabilities DataFrame
            exp_demand (float): The expected demand
            tal (int): Waiting time constraint (months)
            alpha (float): The significance level
            subspec (str): Subspec name

        Returns:
            int: The upper bound for Q
        '''

        k_0 = 0
        q_val = Q

        while k_0**(self.tal) < self.alpha:
            self.log.info(f"Calculating for Q={q_val} and tal={self.tal} (subspec={subspec})...")

            monthly_batches_prob_df = self.calculate_monthly_batches_prob(
                q_val, demand_probs_df, subspec)

            # Calculating k values (sum of batch probabilities divided by Q)
            k_values = self.define_k_values(monthly_batches_prob_df, q_val, subspec)
            rho = (exp_demand / q_val)
            self.validating_k_values(k_values, rho)

            k_0 = k_values.iloc[0, 0]
            self.log.info(f"k_0 for Q={q_val}, tal={self.tal} and alpha={self.alpha} (subspec={subspec}): {k_0}")
            self.log.info(f'k_0^(tal) (subspec={subspec}): {k_0**(self.tal)}')
            q_val += 1

        # Q_val - 2 because: -1 for the last increment (while)
        # and -1 because we need the last time that k_0^(tal) < alpha
        self.log.info(f"Upper bound for Q (subspec={subspec}): {q_val - 2}")
        return q_val - 2


    def get_q_limits(self, demand_probs_df=None, subspec="general"):
        '''Calculate lower and upper bounds for Q.

        Parameters:
            tal (int): Waiting time constraint (months)
            alpha (float): Significance level
            demand_probs_df (DataFrame): A DataFrame containing demand probabilities
            subspec (str): Subspec name
        '''

        exp_demand = (demand_probs_df["demand"] * demand_probs_df["probabilities"]).sum()

        initial_Q = int(np.ceil(exp_demand))
        self.log.info(f"Expected demand (subspec={subspec}): {exp_demand}, initial Q: {initial_Q}")

        if initial_Q == 0:
            self.log.info(f"Initial Q (exp_demand) is 0 for subspec={subspec}, setting Q-limits to (0,0).")
            return 0, 0
        
        Qlb = self.find_Qlb(initial_Q, demand_probs_df, exp_demand, subspec)
        # Qub = self.find_Qub(Qlb, demand_probs_df, exp_demand, subspec)
        Qub = 0

        return Qlb, Qub


    def create_directories(self, subspecs):
        '''Create necessary directories for output.

        Parameters:
            subspecs (list): List of subspecialties
        '''

        if not os.path.exists(f"{self.module_root}/output"):
            os.mkdir(f"{self.module_root}/output")

        if not os.path.exists(f"{self.module_root}/output/q_limits"):
            os.mkdir(f"{self.module_root}/output/q_limits")
        for subspec in subspecs:
            if not os.path.exists(f"{self.module_root}/output/q_limits/{subspec}"):
                os.mkdir(f"{self.module_root}/output/q_limits/{subspec}")


    def get_q_limits_loop(self):
        '''Loop through all subspecs and calculate Q-limits.

        Parameters:
            tal (int): Waiting time constraint (months)
            alpha (float): Significance level
        '''
                
        subspecs = pd.read_csv(f"{self.module_root}/input/max_surgeries_per_block.csv")['subspecialty'].unique()
        self.create_directories(subspecs)
        q_limits_dict = {}
        
        for subspec in subspecs:
            self.log.info(f"------------Calculating Q-limits for subspec '{subspec}' with tal={self.tal} and alpha={self.alpha}...")
            subspec_df = pd.read_csv(f"{self.module_root}/input/distributions/tables/demand_distribution_{subspec}.csv")
            q_limits = self.get_q_limits(subspec_df, subspec)
            self.log.info(f"Q-limits for {subspec}: {q_limits}")
            q_limits_dict[subspec] = q_limits

            q_limits_df = pd.DataFrame([q_limits], columns=["Q_lb", "Q_ub"])
            q_limits_df.to_csv(f"{self.module_root}/output/q_limits/{subspec}/q_limits.csv", index=False)
        
        self.log.info("Saving full Q-limits table for all subspecs...")
        self.log.info(f"Q-limits dict: {q_limits_dict}")
        q_limits_full = pd.DataFrame.from_dict(q_limits_dict, orient='index', columns=["Q_lb", "Q_ub"])
        q_limits_full.reset_index(inplace=True)
        q_limits_full.rename(columns={'index': 'subspec'}, inplace=True)
        q_limits_full.to_csv(f"{self.module_root}/output/q_limits/q_limits_all_subspecs.csv", index=False)
        
        if self.long_run_mode:
            self.log.info("Long-run mode enabled: saving output in long-run path...")
            long_run_path = paths.Paths(self.module_root).project_root.parent / "long_run" / "output" / f'seed_{self.seed}' / "queue_policy"
            long_run_path.mkdir(parents=True, exist_ok=True)
            q_limits_full.to_csv(long_run_path / "q_limits_all_subspecs.csv", index=False)
        
        return q_limits_dict
