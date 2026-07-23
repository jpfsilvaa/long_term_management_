import os
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict

from common import paths

from common.logging import get_logger
from scipy.signal import fftconvolve


@dataclass
class Params:
    BLOCK_SIZE_MINUTES: int
    BIN_SIZE_MINUTES: int
    SUB_SPEC: str
    OVERTIME_COST: float
    IDLETIME_COST: float
    T_STAR: int = 0

class NewsvendorConv():
    
    def __init__(self, seed, module_root=None, long_run_mode=False):
        '''Initialize the NewsvendorConv class.
        Args:
            seed (int): Random seed for reproducibility.
            module_root (str, optional): Root directory of the module. Defaults to None.
            long_run_mode (bool): Flag indicating whether to run in long-term mode.
        '''
        
        self.seed = seed
        np.random.seed(self.seed)
        
        self.module_root = module_root
        self.logger = get_logger("overtime.newsvendor", log_file=paths.Paths(module_root).project_root / "logs" / "overtime.log")
        self.surgeries_file = paths.Paths(module_root).project_root / "input" / "surgeries_modified_fixed.csv"
        self.surgeries_list = pd.read_csv(self.surgeries_file, low_memory=False)['especialidade_escala'].unique()
        self.surgeries_list = self.surgeries_list[(~pd.isna(self.surgeries_list)) & \
            (self.surgeries_list != 'NULL_BLOCK') & (self.surgeries_list != 'eef') & (self.surgeries_list != 'eef local')]
        self.surgeries_list = [s.replace(' ', '_').replace('/', '_') for s in self.surgeries_list]
        self.logger.info(f"Subspecialties found: {self.surgeries_list} / size: {len(self.surgeries_list)}")
        
        self.output_dir = self.module_root / 'output' if not long_run_mode else paths.Paths(self.module_root).project_root.parent / 'long_run' / 'output' / f'seed_{self.seed}' / 'overtime'
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        

    # Pré-processamento de dados
    def data_prep(self, file_path: str) -> pd.DataFrame:
        '''Read the CSV file and perform initial preprocessing.
        Args:
            file_path (str): Path to the CSV file.
        Returns:
            pd.DataFrame: Preprocessed DataFrame.'''
            
        self.logger.info(f"Reading data from {file_path}")
        df = pd.read_csv(file_path, low_memory=False)
        df['nome_especialidade'] = df['nome_especialidade'].str.strip()
        df['cid_pos_oper'] = df['cid_pos_oper'].astype(str).str.strip().str.replace('.', '', regex=False)
        return df


    def filter_surgeries(self, df: pd.DataFrame) -> pd.DataFrame:
        '''Filter elective surgeries performed as inpatient with entry in the room and not canceled.
        Args:
            df (pd.DataFrame): DataFrame with raw data.
        Returns:
            pd.DataFrame: Filtered DataFrame.'''

        self.logger.info("Filtering surgeries: elective, performed, inpatient, with entry time, not canceled")
        return df[(df['classif_cir'] == 'ELE') &
                (df['status_cir'] == 'Realizada') &
                (df['plano'] == 'Internacao') &
                (df['dthr_entrada_sala'].notna()) &
                (df['data_cancel'].isna())].copy()


    def filter_by_subspec(self, df: pd.DataFrame, subspec: str) -> pd.DataFrame:
        '''Filter surgeries by subspecialty and calculate duration.
        Args:
            df (pd.DataFrame): DataFrame with filtered data.
            subspec (str): Subspecialty to filter.
        Returns:
            pd.DataFrame: DataFrame filtered by subspecialty with calculated duration.'''
        
        self.logger.info(f"Filtering surgeries for subspecialty: {subspec}")
        
        
        
        out = df[df['especialidade_escala'] == subspec][[
            'data_cir', 'especialidade_escala', 'nome_especialidade',
            'dthr_inicio_cir', 'dthr_fim_cir'
        ]].copy()
        
        out['data_cir'] = pd.to_datetime(out['data_cir'], format='%d/%m/%Y')
        out['dthr_inicio_cir'] = pd.to_datetime(out['dthr_inicio_cir'], format='%d/%m/%Y %H:%M:%S')
        out['dthr_fim_cir'] = pd.to_datetime(out['dthr_fim_cir'], format='%d/%m/%Y %H:%M:%S')
        out['duracao'] = (out['dthr_fim_cir'] - out['dthr_inicio_cir']).dt.total_seconds() / 60
        
        return out


    # Aggregations
    def aggregate_monthly(self, df: pd.DataFrame) -> pd.DataFrame:
        '''Aggregate the number of surgeries per month.
        Args:
            df (pd.DataFrame): DataFrame with filtered data.
        Returns:
            pd.DataFrame: DataFrame with the number of surgeries per month.'''

        out = df.copy()
        self.logger.info(f"Aggregating surgeries monthly, total records: {len(out)}")
        out['month'] = out['data_cir'].dt.to_period('M').astype(str)
        return out.groupby('month').size().reset_index(name='n')


    def aggregate_surgs(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        '''Aggregate surgery durations and calculate frequencies.
        Args:
            df (pd.DataFrame): DataFrame with filtered data.
        Returns:
            Dict[str, pd.DataFrame]: Dictionary with aggregated data and frequencies.'''
        
        data_agg = df[['duracao']].rename(columns={'duracao': 'duracao_cir'}).copy()
        freqs = (
            data_agg
            .value_counts()
            .reset_index(name='freq')
            .rename(columns={'duracao_cir': 'duracao_cir'})
            .sort_values('duracao_cir')
        )
        freqs['prob'] = freqs['freq'] / freqs['freq'].sum()
        
        self.logger.info(f"Aggregated surgery durations, total unique durations: {len(freqs)}")
        
        return {
            'data_aggregated': data_agg,
            'surgs_dur_freqs': freqs
        }


    # Convolution
    def conv_surg_dist(self, p_dist: np.ndarray) -> np.ndarray:
        '''Calculate the convolution of the probability distribution.
        Args:
            p_dist (np.ndarray): Probability vector.
        Returns:
            np.ndarray: Convolved probability vector.'''
        
        self.logger.info("Calculating convolution of the probability distribution")
        if np.isnan(p_dist).any():
            raise ValueError('p_dist contains NA values')
        result = np.convolve(p_dist, p_dist)
        result[result < 1e-5] = 0
        if result.sum() == 0:
            raise ValueError('Normalization failed')
        return result / result.sum()


    # Grouping into bins
    def group_surgs_by_bin(self, freqs: pd.DataFrame, bin_size: int, max_time: int) -> pd.DataFrame:
        '''Group surgery durations into bins.
        Args:
            freqs (pd.DataFrame): DataFrame with duration frequencies.
            bin_size (int): Bin size in minutes.
            max_time (int): Maximum time to group.
        Returns:
            pd.DataFrame: DataFrame with durations grouped into bins and their probabilities.'''
        
        self.logger.info(f"Grouping surgery durations into bins of size {bin_size} minutes up to max time {max_time} minutes")
        df = freqs.copy()
        df['duracao_agrupada'] = (df['duracao_cir'] / bin_size).round().astype(int) * bin_size
        df = df.groupby('duracao_agrupada', as_index=False)['freq'].sum()

        full = pd.DataFrame({'duracao_agrupada': np.arange(0, max_time + 1, bin_size)})
        df = full.merge(df, on='duracao_agrupada', how='left').fillna(0)
        df['prob'] = df['freq'] / df['freq'].sum()
        df['bin_idx'] = np.arange(len(df))
        
        return df


    # Newsvendor / Probabilities
    def calculate_t_star(self, freqs: pd.DataFrame, overtime_cost, idletime_cost) -> int:
        '''Calculate the value of T* (newsvendor model) based on the cumulative distribution.
        Args:
            freqs (pd.DataFrame): DataFrame with duration frequencies.
        Returns:
            int: Value of T*.'''

        self.logger.info("Calculating T* using the newsvendor model")
        cdf = freqs['prob'].cumsum()
        ratio = (overtime_cost / idletime_cost) / (1 + (overtime_cost / idletime_cost))    
        t_star = int(np.argmax(cdf >= ratio))
        self.logger.info(f"Calculated T*: {t_star}")
        return t_star


    def survival_to_pmf(self, prob_df: pd.DataFrame, sub_spec: str) -> pd.DataFrame:
        """Convert probabilities from survival P(X > n) to mass probabilities P(X = n).
        Args:
            prob_df (pd.DataFrame): DataFrame with:
                - num_surg (n)
                - prob_x_bigger_num_surgs = P(X > n)
        Returns:
            pd.DataFrame: DataFrame with mass probabilities.
        """

        self.logger.info(f"Converting survival probabilities to PMF for subspecialty {sub_spec} with data:\n{prob_df}")
        max_m = prob_df['num_surg'].max()
        rows = []
        for m in range(max_m, 0, -1):  # m = planned surgeries
            for n in range(0, m + 1):  # n = performed surgeries
                if n == 0:
                    p_x_n = 0.0
                    canc = 0
                else:
                    if n >= m:
                        # P(X = n) = P(X > n-1), since P(X > n) = 0
                        p_x_n = prob_df.loc[
                            prob_df['num_surg'] == n - 1,
                            'prob_x_bigger_num_surgs'
                        ].values[0]
                    else:
                        # P(X = n) = P(X > n-1) - P(X > n)
                        p_prev = prob_df.loc[
                            prob_df['num_surg'] == n - 1,
                            'prob_x_bigger_num_surgs'
                        ].values[0]
                        p_curr = prob_df.loc[
                            prob_df['num_surg'] == n,
                            'prob_x_bigger_num_surgs'
                        ].values[0]
                        p_x_n = p_prev - p_curr
                    canc = m - n

                rows.append({
                    'num_surgs_planned': m,
                    'num_surgs_i': n,
                    'prob': p_x_n,
                    'canc': canc
                })

            self.logger.info(f"Converted survival to PMF ({sub_spec}) for m={m}. Results:\n{pd.DataFrame(rows)}")
            
            # Checking consistency
            self.check_calc_consistency(prob_df, rows, m)

        res = pd.DataFrame(rows)
        pmf_path = self.output_dir / 'pmf'
        os.makedirs(pmf_path, exist_ok=True)
        res.to_csv(pmf_path / f'newsvendor_pmf_{sub_spec}.csv', index=False)
        self.logger.info(f"Final PMF DataFrame for {sub_spec}:\n{res}")
        return res


    def check_calc_consistency(self, prob_df: pd.DataFrame, pmf_df: list, m: int) -> None:
        '''Check the consistency of the calculations between survival and PMF.
        Args:
            prob_df (pd.DataFrame): DataFrame with survival probabilities.
            pmf_df (list): List of dictionaries with PMF data.
            m (int): Number of planned surgeries.'''
        
        surv_sum = prob_df.loc[
            prob_df['num_surg'] < m,
            'prob_x_bigger_num_surgs'
        ].sum()

        pmf_df = pd.DataFrame(pmf_df)
        subset_m = pmf_df[pmf_df['num_surgs_planned'] == m]
        expected_val = (subset_m['prob'] * subset_m['num_surgs_i']).sum()
        self.logger.info(f"Checking consistency for m={m}: sum P(X>n)={surv_sum}, E[X]={expected_val}")

        if not np.isclose(surv_sum, expected_val, atol=1e-6):
            raise ValueError(
                f"Mismatch for m={m}: sum P(X>n)={surv_sum}, E[X]={expected_val}"
            )

        prob_sum = subset_m['prob'].sum()
        self.logger.info(f"Sum of probabilities for m={m}: {prob_sum}")
        if not (0.999 <= prob_sum <= 1.001):
            raise ValueError(
                f"Probabilities do not sum to 1 for m={m}: {prob_sum}"
            )


    def run_newsvendor(self, cumulative_conv: np.ndarray, params: Params, k: int) -> float:
        '''Calculate the probability of exceeding the number of surgeries using the Newsvendor model.
        Args:
            cumulative_conv (np.ndarray): Convolved cumulative probability vector.
            params (Params): Model parameters.
            k (int): Number of convolutions performed.
        Returns:
            float: Probability of exceeding the number of surgeries.'''
        
        self.logger.info(f"Calculating probability for k={k} convolutions")
        T_star = params.T_STAR // params.BIN_SIZE_MINUTES
        BLOCK = params.BLOCK_SIZE_MINUTES // params.BIN_SIZE_MINUTES
        cdf = cumulative_conv.cumsum()
        idx = BLOCK - T_star
        return cdf[idx] if idx < len(cdf) else 0.0


    def run_pipeline(self, sub_spec: str, overtime_cost: float, idle_time_cost: float, block_size_hours: int, bin_size_minutes: int) -> pd.DataFrame:
        '''Execute the complete pipeline from preprocessing to probability calculation.
        Args:
            sub_spec (str): Subspecialty to filter.
        Returns:
            pd.DataFrame: DataFrame with the number of surgeries and their associated mass probabilities.'''
        
        self.logger.info(f"Running pipeline for subspecialty: {sub_spec}")
        df_raw = self.data_prep(self.surgeries_file)
        df_filt = self.filter_surgeries(df_raw)
        df_filt['especialidade_escala'] = (
            df_filt['especialidade_escala']
            .str.replace(' ', '_')
            .str.replace('/', '_')
        )
        
        params = Params(
            BLOCK_SIZE_MINUTES=block_size_hours*60,
            BIN_SIZE_MINUTES=bin_size_minutes,
            SUB_SPEC=sub_spec,
            OVERTIME_COST=overtime_cost,
            IDLETIME_COST=idle_time_cost,
        )

        df_spec = self.filter_by_subspec(df_filt, sub_spec)
        df_spec = df_spec.dropna(subset=['duracao'])

        agg = self.aggregate_surgs(df_spec)
        freqs = agg['surgs_dur_freqs']

        freqs['duracao_cir'] += 30  # setup/cleanup
        params.T_STAR = self.calculate_t_star(freqs, params.OVERTIME_COST, params.IDLETIME_COST) # calculate T* (newsvendor model)

        max_time = int(max(freqs['duracao_cir'].max(), params.BLOCK_SIZE_MINUTES))
        bins = self.group_surgs_by_bin(freqs, params.BIN_SIZE_MINUTES, max_time)

        prob_vector = np.zeros(max_time + 1)
        prob_vector[bins['bin_idx']] = bins['prob']

        cumulative = prob_vector.copy()
        probs = [1.0]
        k = 0

        while True:
            val = self.run_newsvendor(cumulative, params, k)
            
            self.logger.info(f"Calculated probability for k={k}: {val}")            
            if val < 1e-5:
                break
            probs.append(val)
            cumulative = fftconvolve(cumulative, prob_vector)
            cumulative = cumulative / cumulative.sum()
            self.logger.info(f"Cumulative vector length after convolution for k={k}: {len(cumulative)}")
            k += 1
        
        survival_probs = pd.DataFrame({
            'num_surg': np.arange(len(probs)),
            'prob_x_bigger_num_surgs': probs
        })
        
        survival_path = self.output_dir / 'survival'
        os.makedirs(survival_path, exist_ok=True)
        survival_probs.to_csv(survival_path / f'newsvendor_survival_{sub_spec}.csv', index=False)
        self.logger.info(f"Survival probabilities:\n{survival_probs}")      
        
        pmf = self.survival_to_pmf(pd.DataFrame({
            'num_surg': np.arange(len(probs)),
            'prob_x_bigger_num_surgs': probs
        }), sub_spec)
        
        return survival_probs, pmf