import os

import pyomo.environ as pyo
import pandas as pd
import time
from datetime import datetime

from common.logging import get_logger
from common.paths import Paths
from pathlib import Path

import io
import contextlib

class OT_Model:
    def __init__(self, modelParams, module_root, lt_mode = False, long_run_mode=False, seed=42, baseline=False):
        self.module_root = module_root
        self.modelParams = modelParams
        self.lt_mode = lt_mode
        self.long_run_mode = long_run_mode
        self.seed = seed
        self.baseline = baseline
        
        self.lt_mode = lt_mode
        if lt_mode:
            self.logger = get_logger("ot_scheduling_lt.model", log_file=module_root / ".." / "long_term" / "logs" / "ot_scheduling_lt.log")
        elif baseline:
            self.logger = get_logger("baseline_run.model", log_file=module_root / ".." / "baseline_run" / "logs" / "ot_scheduling_baseline.log")
        else:
            self.logger = get_logger("ot_scheduling.model", log_file=module_root / "logs" / "ot_scheduling.log")
        

    def createBaseModel(self, params):
        """Create the model, variables and objective functions of the problem
        Args:
            params: ModelParameters object
        Returns:
            model: Pyomo ConcreteModel object
            objFunctions: list of objective functions
        """

        logger = self.logger
        logger.info("Creating base model and variables")
        
        model = pyo.ConcreteModel()
        T = params.operRooms
        D = params.monthDays
        # N = params.dayTimes
        B = params.blockIds
        S = params.subspecs_to_schedule
        S_prio = params.prioritySpecialties
        S_above_R = params.subspecs_above_r
        S_subset = list()
        for s in S:
            for b in B:
                if params.teamsAvailab[s][b] == 0:
                    S_subset.append(s)

        model.x = pyo.Var(T, B, S, domain=pyo.Binary)

        # used to represent whether a specialty is using the same room in two consecutive blocks of the same day
        model.y = pyo.Var(T, D, S, domain=pyo.Binary)

        # used to force parity in the number of blocks allocated to transplant specialties
        model.w = pyo.Var(B, S, domain=pyo.NonNegativeIntegers)
        # used to minimize and balance the deficit
        model.L = pyo.Var(domain=pyo.NonNegativeReals)

        # slack variable for extra team's availability
        model.h = pyo.Var(B, S, domain=pyo.NonNegativeIntegers)
        
        # slack variable for anesthetists availability
        model.a = pyo.Var(B, domain=pyo.NonNegativeIntegers)
        anest_constant = len(T) * len(B) * len(S)

        fFeasibilityExpr = sum(sum(model.h[b, s] for b in B) for s in S) + sum(model.a[b] for b in B) * anest_constant

        fGradeExpr = sum(
                        sum(
                            sum(
                                model.x[t, b, s]
                                if params.allowedRooms[t][b][s] == 0 else 0 
                            for s in S) 
                        for b in B) 
                    for t in T)

        fPrioExpr = sum(sum(sum(model.x[t, b, s] for s in S_prio) for b in B) for t in T)

        fBigQueuesExpr = sum(sum(sum(model.x[t, b, s] for s in S_above_R) for b in B) for t in T)

        fAllExpr = sum(sum(sum(model.x[t, b, s] for s in S) for b in B) for t in T)

        fAllDayExpr = sum(sum(sum(model.y[t, day, s] for s in S) for day in D) for t in T)

        return model, [fFeasibilityExpr, fGradeExpr, fPrioExpr, fBigQueuesExpr, fAllExpr, fAllDayExpr]


    def setPreallocatedBlocks(self, model, preallocated_blocks):
        """Set the preallocated blocks in the model.
        Args:
            model: Pyomo ConcreteModel object
            preallocated_blocks: Dictionary with preallocated blocks for each specialty
        """
        logger = self.logger
        logger.info("Setting preallocated blocks in the model")

        for t in preallocated_blocks:
            for b in preallocated_blocks[t]:
                for s in preallocated_blocks[t][b]:
                    model.x[t, b, s].fix(1)


    def createAllocConstraints(self, model, params, demand_constaints_on=True):
        """Create the constraints related to priority block's allocation (ObjF1)
        Args:
            model: Pyomo ConcreteModel object
            params: ModelParameters object
        """

        self.logger.info("Creating allocation constraints")
        T = params.operRooms
        B = params.blockIds
        S = params.subspecs_to_schedule
        
        # only consider transplant subspecialties that are in the instance specialties list:
        S_tx = list(set(S) & set(params.transplantSubspecialties))

        model.UpperQBlocks = pyo.ConstraintList()
        for s in S:
            model.UpperQBlocks.add(
                sum(model.x[t, b, s] for t in T for b in B) <= params.up_q[s])
            
        model.LowerQBlocks = pyo.ConstraintList()
        for s in S:
            model.LowerQBlocks.add(
                sum(model.x[t, b, s] for t in T for b in B) >= params.low_q[s])

        model.BlockSpecialty = pyo.ConstraintList()
        for t in T:
            for b in B:
                model.BlockSpecialty.add(sum(model.x[t, b, s] for s in S) <= 1)

        model.Anesthetists = pyo.ConstraintList()
        for b in B:
            model.Anesthetists.add(sum(
                params.needAnest[s] * model.x[t, b, s] for t in T for s in S) <= params.anestAvailab[b] + model.a[b])

        # TODO: INSTEAD OF FIXING IN ZERO, DON'T CREATE THE VARIABLE IN THE FIRST PLACE
        model.Infra = pyo.ConstraintList()
        for t in T:
            for s in S:
                if params.infra[t][s] == 0:
                    model.Infra.add(sum(model.x[t, b, s] for b in B) == 0)
        
        model.CCA = pyo.ConstraintList()
        for t in ["cca_1", "cca_2"]:
            for b in B:
                if b[1] == "tarde":
                    model.CCA.add(sum(model.x[t, b, s] for s in S) == 0)
        
        # TODO: TEMPORARILY REMOVED FOR TESTING A MORE FLEXIBLE ALLOCATION
        model.SpecialtyPerBlock = pyo.ConstraintList()
        for b in B:
            for s in S:
                model.SpecialtyPerBlock.add(
                    sum(model.x[t, b, s] for t in T) <= params.teamsAvailab[s][b] + model.h[b, s])
        
        # model.AllowedRooms = pyo.ConstraintList()
        # for t in T:
        #     for b in B:
        #         for s in S:
        #             if params.allowedRooms[t][b][s] == 0:
        #                 model.x[t, b, s].fix(0)

        model.TransplantRooms = pyo.ConstraintList()
        for b in B:
            for s in S_tx:
                model.TransplantRooms.add(
                    sum(model.x[t, b, s] for t in T) == 2 * model.w[b, s])

        year = params.year
        month = params.month
        month = datetime.strptime(month.lower(), '%B').month
        weekdays_specialties = {
            0: ['ort coluna', 'orl', 'neuro', 'ccard'],
            1: ['gast eed', 'ccard', 'ort mao'],
            2: ['ccard'],
            3: ['ccard', 'gast gdp', 'vasc', 'neuro'],
            4: ['procto', 'neuro']
        }

        model.entireDay = pyo.ConstraintList()
        for o in T:
            for i in range(0, len(B), 2):
                monthDay = B[i][0]
                weekday = datetime(year, month, monthDay).weekday()
                if weekday in weekdays_specialties:
                    for s in weekdays_specialties[weekday]:
                        if s in S:
                            model.entireDay.add(
                                model.x[o, B[i], s] == model.x[o, B[i+1], s])


    def createBalanceConstraints(self, model, params):
        '''Create the deficit balance constraints (ObjF2)
        Args:
            model: Pyomo ConcreteModel object
            params: ModelParameters object'''
        
        self.logger.info("Creating deficit balance constraints")
        model.DeficitBalance = pyo.ConstraintList()
        for s in params.subspecs_to_schedule:
            if params.low_q[s] > 0 and params.up_q[s] > params.low_q[s] + 1:
                # up_q - x_tbs
                expr = (params.up_q[s] - sum(sum(model.x[t, b, s] for t in params.operRooms) 
                            for b in params.blockIds))/(params.up_q[s] - params.low_q[s]) >= model.L
                model.DeficitBalance.add(expr)
                
                # linearizando modulo: precisa repensar... se for negativo, estou obrigando a 
                # alocar mais ao usar o modulo, e talvez a alocação ja esteja no limite em relaçao a
                # outra restrição...
                # avg_q = (params.up_q[s] + params.low_q[s]) / 2
                # expr_pos = (sum(sum(model.x[t, b, s] for t in params.operRooms) 
                #             for b in params.blockIds) - avg_q)/(params.up_q[s] - params.low_q[s]) >= model.L
                # expr_neg = (avg_q - sum(sum(model.x[t, b, s] for t in params.operRooms) 
                #             for b in params.blockIds))/(params.up_q[s] - params.low_q[s]) >= model.L
                # model.DeficitBalancePos.add(expr_pos)
                # model.DeficitBalanceNeg.add(expr_neg)
                    


    def createSequentialBlocksConstraints(self, model, params):
        '''Create the sequential blocks constraints (ObjF3)
        Args:
            model: Pyomo ConcreteModel object
            params: ModelParameters object'''
        
        self.logger.info("Creating sequential blocks constraints")
        T = params.operRooms
        B = params.blockIds
        S = params.subspecs_to_schedule

        model.sequentialBlocks_1 = pyo.ConstraintList()
        for t in T:
            for i in range(0, len(B)):
                if i % 2 == 0:
                    for s in S:
                        model.sequentialBlocks_1.add(
                            model.x[t, B[i], s] + model.x[t, B[i+1], s] - 1 <= model.y[t, B[i][0], s])

        model.sequentialBlocks_2 = pyo.ConstraintList()
        for t in T:
            for i in range(0, len(B)):
                if i % 2 == 0:
                    for s in S:
                        model.sequentialBlocks_2.add(
                            model.x[t, B[i], s] + model.x[t, B[i+1], s] >= 2 * model.y[t, B[i][0], s])


    def changeObjFunctionAndSolve(self, model, params, objFunction, sense, ordinalObj, solver):
        '''Change the objective function of the model and solve it.
        Args:
            model: Pyomo ConcreteModel object
            params: ModelParameters object
            objFunction: new objective function expression
            sense: pyo.maximize or pyo.minimize
            ordinalObj: integer representing the ordinal number of the objective function
            solver: Pyomo solver object
        Returns:
            results: Pyomo solver results object
        '''
        
        if hasattr(model, 'obj'):
            model.del_component(model.obj)
        model.obj = pyo.Objective(rule=objFunction, sense=sense)

        initTime = time.time()
        if self.lt_mode:
            log_path = self.module_root / ".." / "long_term" / "logs" / params.instance / f"solver_obj{ordinalObj}.log"
        else:
            log_path = self.module_root / "logs" / f"solver_obj{ordinalObj}.log"
            
        if not log_path.parent.exists():
                log_path.parent.mkdir(parents=True, exist_ok=True)
        
        tl = 60 if ordinalObj >= 4 else 3600
                
        results = solver.solve(model, tee=False, logfile=str(log_path), timelimit=tl)
        finishTime = time.time()

        [blocks_count, results_dict] = self.checkAndSaveResults(model, results, params,
                            finishTime - initTime, ordinalObj)
        self.logger.info(f'Finished solving Obj{ordinalObj}')
        self.logger.info(f'Blocks count for Obj{ordinalObj}:\n{blocks_count}')
        return [blocks_count, results_dict]


    def checkAndSaveResults(self, model, results, params, time, ordinalObj=0):
        '''Check the solver results and save the results to output files.
        Args:
            model: Pyomo ConcreteModel object
            results: Pyomo solver results object
            params: ModelParameters object
            time: time taken to solve the model
            ordinalObj: integer representing the ordinal number of the objective function
        '''
        
        if self.lt_mode:
            path = self.module_root / ".." / "long_term" / "output" / "ot_scheduling" / params.instance / f'F{ordinalObj}'
        else:
            path = self.module_root / "output" / params.instance / f'F{ordinalObj}'       
        
        if not Path(path).exists():
            Path(path).mkdir(parents=True, exist_ok=True)

        model.write(f'{path}/model_F{ordinalObj}.lp', 
                    io_options={'symbolic_solver_labels': True})
        
        self.logger.info(f'Checking and saving results for Obj{ordinalObj}')
        self.logger.info(f'Obj{ordinalObj} finished with status: {results.solver.status}')
        self.logger.info(f'Solver termination condition: {results.solver.termination_condition}')
        self.logger.info('Displaying model at model logger:')

        results_dict = None
        if (results.solver.status == pyo.SolverStatus.ok) and \
            ((results.solver.termination_condition == pyo.TerminationCondition.optimal) or \
             (results.solver.termination_condition == pyo.TerminationCondition.maxTimeLimit)):
            self.logger.info(f'Time to solve Obj{ordinalObj}: {time}')
            self.logger.info(f'Obj{ordinalObj} value: {pyo.value(model.obj)}')
        
            if self.lt_mode:
                model_logger = get_logger("ot_scheduling_lt.model_display", log_file=self.module_root / ".." / "long_term" / "logs" / params.instance / f"model_display_obj{ordinalObj}.log")
            else:
                model_logger = get_logger("ot_scheduling.model_display", log_file=self.module_root / "logs" / f"model_display_obj{ordinalObj}.log")
            
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                model.display()
            model_logger.info('---------------------')
            model_logger.info('Model display output:')
            model_logger.info(buf.getvalue())
            buf.close()

            df_count = None
            results_dict = None
            self.logger.info('Optimal solution found')
            self.logger.info(f'Objective value: {pyo.value(model.obj)}')
            if self.long_run_mode:
                outputPath = self.module_root / ".." / "long_run" / "output" / f'seed_{self.seed}' / 'ot_scheduling' / params.instance
            elif self.lt_mode and not self.long_run_mode:
                outputPath = self.module_root / ".." / "long_term" / "output" / "ot_scheduling" / params.instance
            elif self.baseline:
                outputPath = self.module_root / ".." / "baseline_run" / "output" / f'seed_{self.seed}' / 'ot_scheduling' / params.instance
            else:
                outputPath = self.module_root / "output" / params.instance
            os.makedirs(outputPath, exist_ok=True)
            df_count, results_dict = self.saveResults(model, params, outputPath, ordinalObj)
        else:
            self.logger.info('No solution found')
            results_dict = None
            df_count = None
        
        self.logger.info(f'Finished checking and saving results for Obj{ordinalObj}')
        self.logger.info(f'df_count:\n{df_count}')
        return [df_count, results_dict]


    def saveResults(self, m, params, outputPath, ordinalObj=0):
        '''Save the results of the model to output files.
        Args:
            m: Pyomo ConcreteModel object
            params: ModelParameters object
            outputPath: Path object representing the output directory
            ordinalObj: integer representing the ordinal number of the objective function
        Returns:
            df_count: DataFrame with the count of blocks per specialty
        '''
        
        self.logger.info(f'Saving results for Obj{ordinalObj}')
        
        path = outputPath / f'F{ordinalObj}'
        if not Path(path).exists():
            Path(path).mkdir(parents=True, exist_ok=True)

        m.write(f'{path}/model_F{ordinalObj}.lp',
                io_options={'symbolic_solver_labels': True})
        result = {}

        # saving schedule result
        for o in params.operRooms:
            result[o] = {}
            for b in params.blockIds:
                result[o][b] = [
                    s for s in params.subspecs_to_schedule if m.x[o, b, s].value > 0.9]

        df = pd.DataFrame(result)

        for column in df.columns:
            df[column] = df[column].apply(lambda x: x[0] if len(x) > 0 else '')

        df.to_csv(f'{path}/hc_output_F{ordinalObj}.csv')

        # saving count of blocks per specialty
        count_blocks = {}
        # unmet_demand = {}
        for o in params.operRooms:
            for b in params.blockIds:
                for s in params.subspecs_to_schedule:
                    if m.x[o, b, s].value > 0.9:
                        count_blocks[s] = count_blocks.get(s, 0) + 1
                    else:
                        count_blocks[s] = count_blocks.get(s, 0)
                    # unmet_demand[s] = int(m.z[s].value)

        total_blocks = len(params.blockIds)*len(params.operRooms[:-2]) + (
            len(params.blockIds)*(len(params.operRooms[-2:])))/2
        allocated_blocks = sum(count_blocks.values())
        count_blocks['Empty blocks'] = total_blocks - sum(count_blocks.values())
        count_blocks['Allocated blocks'] = allocated_blocks        
        count_blocks['Total blocks'] = total_blocks
        
        df_count = pd.DataFrame({
            'Specialty': list(count_blocks.keys()),
            'Number of Blocks': list(count_blocks.values())
            # 'Unmet Demand': [unmet_demand.get(s, 0) for s in count_blocks.keys()]
        })
        df_count.to_csv(f'{path}/hc_output_count.csv')

        # saving a table with the colunms: Specialty, up_q, low_q, allocated blocks
        df_balance = pd.DataFrame(params.up_q, params.low_q, columns=[
                                'Specialty', 'up_q', 'low_q'])

        df_balance['Allocated'] = df_balance['Specialty'].apply(
            lambda x: count_blocks.get(x, 0))

        df_balance.to_csv(f'{path}/hc_output_allocation_balance.csv')

        # saving the number of extra anaesthetists needed per block (from variable a[b])
        anesthetists_needed = {}
        for b in params.blockIds:
            anesthetists_needed[b] = int(m.a[b].value)
        df_anest = pd.DataFrame({
            'Block': list(anesthetists_needed.keys()),
            'Extra Anesthetists Needed': list(anesthetists_needed.values())
        })
        df_anest.to_csv(f'{path}/hc_output_extra_anesthetists.csv')

        #  saving, per specialty, the number of extra teams needed per block and per specialty (from variable h[b, s])
        extra_teams_needed = {}
        for b in params.blockIds:
            for s in params.subspecs_to_schedule:
                extra_teams_needed[(b, s)] = int(m.h[b, s].value)
        df_teams = pd.DataFrame({
            'Block': [b for b, s in extra_teams_needed.keys()],
            'Specialty': [s for b, s in extra_teams_needed.keys()],
            'Extra Teams Needed': list(extra_teams_needed.values())
        })
        df_teams.to_csv(f'{path}/hc_output_extra_teams.csv')

        if ordinalObj in [0, 1, 2, 3]:
            # saving variables y[room, day, specialty]
            result_y = {}
            dayUsedCounter = 0
            for o in params.operRooms:
                result_y[o] = {}
                for d in params.monthDays:
                    result_y[o][d] = [
                        1 for s in params.subspecs_to_schedule if m.y[o, d, s].value > 0.9]
                    dayUsedCounter += sum(
                        [1 for s in params.subspecs_to_schedule if m.y[o, d, s].value > 0.9])

            df_y = pd.DataFrame(result_y)
            for column in df_y.columns:
                df_y[column] = df_y[column].apply(
                    lambda x: x[0] if len(x) > 0 else '')

            df_y = df_y.astype(object)
            df_y.loc['Total de dias utilizados por somente uma especialidade'] = ''
            df_y.loc['Total de dias utilizados por somente uma especialidade',
                    params.operRooms[0]] = dayUsedCounter
            df_y.to_csv(f'{path}/hc_output_sequential_blocks.csv')
            
        self.logger.info(f'Results for Obj{ordinalObj} saved in {path}')
        self.logger.info(f'df_count:\n{df_count}')
        return df_count, result
