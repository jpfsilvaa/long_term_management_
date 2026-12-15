import pandas as pd
import itertools

from common.paths import Paths
from pathlib import Path
from common.logging import get_logger


class ModelParameters:
    def __init__(self, operRooms=list(),
                 monthDays=list(), dayTimes=list(),
                 specialties=list(), subspecs_to_schedule=list(), up_q=dict(), revenue=dict(),
                 cost=dict(), infra=dict(), low_q=dict(),
                 anestAvailab=dict(), teamsAvailab=dict(), allowedRooms=dict(),
                 priorities=dict(), needAnest=dict(), module_root=None,
                 transplantSubspecs=list(), lt_mode = False, baseline=False, queues=None, second_round_on=False):
        self.module_root = module_root
        self.operRooms = operRooms
        self.monthDays = monthDays
        self.dayTimes = dayTimes
        self.blockIds = []
        self.specialties = specialties
        self.subspecs_above_r = subspecs_to_schedule
        self.prioritySpecialties = []
        self.up_q = up_q
        self.revenue = revenue
        self.cost = cost
        self.infra = infra
        self.low_q = low_q
        self.anestAvailab = anestAvailab
        self.teamsAvailab = teamsAvailab
        self.allowedRooms = allowedRooms
        self.priority = priorities
        self.needAnest = needAnest
        self.instance = ''
        self.epsOF1 = 1
        self.epsOF2 = 1
        self.epsOF3 = 0.0001
        self.month = ''
        self.year = ''
        self.transplantSubspecialties = transplantSubspecs
        self.lt_mode = lt_mode
        self.baseline = baseline
        self.queues = queues if queues is not None else {}
        # self.second_round_on = second_round_on
        self.subspecs_to_schedule = None
        
        if lt_mode:
            self.logger = get_logger("ot_scheduling_lt.parameters", log_file=self.module_root / ".." / "long_term" /"logs" / "ot_scheduling_lt.log")
        elif baseline:
            self.logger = get_logger("ot_scheduling_baseline.parameters", log_file=self.module_root / "logs" / "ot_scheduling_baseline.log")
        else:
            self.logger = get_logger("ot_scheduling.parameters", log_file=self.module_root / "logs" / "ot_scheduling.log")
        
    def string_prep(self, s: str) -> str:
        '''Prepare strings by stripping, lowering case, and replacing spaces with underscores.'''
        return s.strip().replace('_', ' ')
    
    def setPrioritySpecialties(self, prioritySpecialties):
        '''Set the list of priority specialties.'''
        self.logger.info(f'Setting priority specialties: {prioritySpecialties}')
        self.prioritySpecialties = prioritySpecialties


    def set_q_parameters(self, block_demand_file):
        '''Set the Q parameters by reading the block demand CSV file.'''
        if self.baseline:
            self.logger.info("Baseline mode: Q values will not be used; setting default values.")
            for subspec in self.specialties:
                subspec_key = self.string_prep(subspec)
                self.low_q[subspec_key] = 0
                self.up_q[subspec_key] = self.queues[subspec.replace(' ', '_')]
                if subspec == 'uro tx' or subspec == 'uro_tx':
                    if self.up_q[subspec] % 2 != 0:
                        self.logger.warning(f"Upper Q value for {subspec} is odd ({self.up_q[subspec]}). Adjusting to even number.")
                        self.up_q[subspec] += 1
            return
        
        self.logger.info(f'Setting Q parameters from block demand file: {block_demand_file}')
        df_block_demand = pd.read_csv(block_demand_file)
        for _, row in df_block_demand.iterrows():
            subspec = self.string_prep(row['subspec'])
            self.up_q[subspec] = self.queues[subspec.replace(' ', '_')]
            if subspec == 'uro tx' or subspec == 'uro_tx':
                if self.up_q[subspec] % 2 != 0:
                    self.logger.warning(f"Upper Q value for {subspec} is odd ({self.up_q[subspec]}). Adjusting to even number.")
                    self.up_q[subspec] += 1

            if subspec not in self.subspecs_above_r:
                self.low_q[subspec] = 0
            else:
                self.low_q[subspec] = row['lower_q_blocks']
                if self.low_q[subspec] > self.up_q[subspec]:
                    self.logger.warning(f"Lower Q value for {subspec} exceeds upper Q value. Adjusting lower Q to match upper Q.")
                    self.low_q[subspec] = self.up_q[subspec]
            # print(f"Set Q parameters for {subspec}: low_q = {self.low_q[subspec]}, up_q = {self.up_q[subspec]}")
        # print("---------------------------------\n\n")

    def setParametersFromInstance(self, instance, month, year, block_demand_file):
        '''Set model parameters by reading data from CSV files for a given instance, month, and year.'''
        self.logger.info(f'Setting parameters from instance: {instance}, month: {month}, year: {year}')
        
        self.instance = instance
        self.month = month
        self.year = int(year)
        self.subspecs_to_schedule = None

        if self.lt_mode:
            self.subspecs_above_r = [s.replace('_', ' ') for s in self.subspecs_above_r]
            self.specialties = [s.replace('_', ' ') for s in self.specialties]
            # self.subspecs_to_schedule = self.specialties if self.second_round_on else self.subspecs_above_r
            self.subspecs_to_schedule = self.specialties
            self.logger.info(f'LONG_TERM: Specialties above threshold: {self.subspecs_above_r}')
            # if self.second_round_on:
                # self.logger.info(f'LONG_TERM: Second round of allocation: '
                                #  f'using preallocated blocks for OT scheduling to allocate the '
                                #  f'remaining resources.')
        
        instancePath = Path(self.module_root) / f'instances/{instance}'
        df_infra = pd.read_csv(f'{instancePath}/infra_salas(psi).csv', sep=',')
        self.operRooms = df_infra.columns[1:].tolist()

        df_espec = pd.read_csv(f'{instancePath}/especialidades.csv', sep=',')
        
        if not self.lt_mode:
            self.logger.info('No specialties specified for scheduling; using all specialties from instance.')
            self.specialties = df_espec['sub-especialidades'].tolist()
            self.subspecs_to_schedule = self.specialties
        
        self.set_q_parameters(block_demand_file)
        
        self.priority = {s: df_espec.loc[df_espec['sub-especialidades']
                                         == s, 'prioridade'].values[0] for s in self.subspecs_to_schedule}
        self.needAnest = {s: df_espec.loc[df_espec['sub-especialidades']
                                          == s, 'precisa anestesista'].values[0] for s in self.subspecs_to_schedule}

        infra = {}
        for i in self.operRooms:
            infra[i] = {}
            for k in self.subspecs_to_schedule:
                infra[i][k] = df_infra.loc[df_infra['sub-especialidade/sala']
                                           == k, i].values[0]
        self.infra = infra

        prioritySpecialties = []
        for s in self.subspecs_to_schedule:
            if self.priority[s] == 1:
                prioritySpecialties.append(s)
        
        if not self.lt_mode:
            self.setPrioritySpecialties(prioritySpecialties)
        else:
            self.setPrioritySpecialties([s for s in prioritySpecialties if s in self.subspecs_to_schedule])

        # Tidying the data for using it as a parameter - teams availability
        df_disp_times = pd.read_csv(
            f'{instancePath}/disp_times(lambda).csv', sep=',')
        self.monthDays = df_disp_times['dia_mes'].tolist()
        for i in range(df_disp_times.shape[0]):
            if str(df_disp_times.loc[i, 'dia_mes']) == 'nan':
                df_disp_times.loc[i,
                                  'dia_mes'] = df_disp_times.loc[i-1, 'dia_mes']
        self.monthDays = [int(x) for x in self.monthDays if str(x) != 'nan']
        self.dayTimes = df_disp_times['turno'].tolist()[:2]
        for elem in itertools.product(self.monthDays, self.dayTimes):
            self.blockIds.append(elem)

        teamsAvailab = {}
        for k in self.subspecs_to_schedule:
            teamsAvailab[k] = {}
            for j in self.monthDays:
                for i in self.dayTimes:
                    day_time = (j, i)
                    teamsAvailab[k][day_time] = df_disp_times.loc[(
                        df_disp_times['dia_mes'] == j) & (df_disp_times['turno'] == i), k].values[0]
        self.teamsAvailab = teamsAvailab

        # Tidying the data for using it as a parameter - allowed rooms
        df_allowed_rooms = pd.read_csv(
            f'{instancePath}/permissao_sala(alpha).csv', sep=',')
        dfs_per_room = {}
        for r in self.operRooms:
            dfs_per_room[r] = df_allowed_rooms[[
                col for col in df_allowed_rooms.columns if '_'.join(col.split('_')[1:]) == r]]
            dfs_per_room[r].columns = [
                col.split('_')[0] for col in dfs_per_room[r].columns]
            dfs_per_room[r] = pd.concat(
                [df_allowed_rooms.iloc[:, :3], dfs_per_room[r]], axis=1)

        dict_allowed_rooms = {}
        for r in self.operRooms:
            dict_allowed_rooms[r] = {}
            for i in range(dfs_per_room[r].shape[0]):
                if str(dfs_per_room[r].loc[i, 'dia_mes']) == 'nan':
                    dfs_per_room[r].loc[i,
                                        'dia_mes'] = dfs_per_room[r].loc[i-1, 'dia_mes']
            for b in self.blockIds:
                dict_allowed_rooms[r][b] = {}
                for k in self.subspecs_to_schedule:
                    dict_allowed_rooms[r][b][k] = dfs_per_room[r].loc[(
                        dfs_per_room[r]['dia_mes'] == b[0]) & (dfs_per_room[r]['turno'] == b[1]), k].values[0]
        self.allowedRooms = dict_allowed_rooms

        df_disp_anest = pd.read_csv(
            f'{instancePath}/disp_anestesista(A).csv', sep=',')
        for i in range(df_disp_anest.shape[0]):
            if str(df_disp_anest.loc[i, 'dia_mes']) == 'nan':
                df_disp_anest.loc[i,
                                  'dia_mes'] = df_disp_anest.loc[i-1, 'dia_mes']

        anestAvailab = {}
        for day, time in self.blockIds:
            anestAvailab[day, time] = df_disp_anest.loc[(df_disp_anest['dia_mes'] == day)
                                                        & (df_disp_anest['turno'] == time),
                                                        'anestesistas - total'].values[0]
        self.anestAvailab = anestAvailab

        self.revenue = {s: 1 for s in self.subspecs_to_schedule}
        self.cost = {s: 0 for s in self.subspecs_to_schedule}

    def __str__(self):
        classStr = "ModelParameters:\n"
        classStr += "operRooms: " + str(self.operRooms) + "\n"
        classStr += "blockIds: " + str(self.blockIds) + "\n"
        classStr += "specialties: " + str(self.specialties) + "\n"
        classStr += "revenue: " + str(self.revenue) + "\n"
        classStr += "cost: " + str(self.cost) + "\n"
        classStr += "infra: " + str(self.infra) + "\n"
        classStr += "anestAvailab: " + str(self.anestAvailab) + "\n"
        classStr += "teamsAvailab: " + str(self.teamsAvailab) + "\n"
        classStr += "priority: " + str(self.priority) + "\n"
        classStr += "needAnest: " + str(self.needAnest) + "\n"
        return classStr
