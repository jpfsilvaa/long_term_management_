# import sys
# import os
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.logging import get_logger
from common.paths import Paths
from pathlib import Path
import os

import time
import pyomo.environ as pyo
from pyomo.opt import check_available_solvers
from modules.ot_scheduling.src.pyomo_solver.parameters import ModelParameters
from modules.ot_scheduling.src.pyomo_solver.model import OT_Model

class OT_Solver:
    def __init__(self, solverName, instance, month, year, transplant_subspecs, block_demand_file, 
                 module_root, subspecs_to_schedule = None, lt_mode = False, long_run_mode=False, 
                 seed=42, baseline=False) -> None:
        self.module_root = module_root
        self.solverName = solverName
        self.instance = instance
        self.month = month
        self.year = year
        self.modelParams = ModelParameters(module_root=self.module_root, transplantSubspecs=transplant_subspecs, 
                                           specialties=subspecs_to_schedule, lt_mode=lt_mode, baseline=baseline)
        self.modelParams.setParametersFromInstance(instance, month, year, block_demand_file)
        self.ot_model = OT_Model(self.modelParams, module_root=self.module_root, lt_mode=lt_mode, 
                                 long_run_mode=long_run_mode, seed=seed, baseline=baseline)
        self.model_obj, self.objFunctions = self.ot_model.createBaseModel(self.modelParams)
        self.lt_mode = lt_mode
        self.long_run_mode = long_run_mode
        self.seed = seed
        self.baseline = baseline

        if lt_mode and not long_run_mode:
            os.makedirs(self.module_root / ".." / "long_term" / "logs", exist_ok=True)
            self.logger = get_logger("ot_scheduling_lt.solver", log_file=self.module_root / ".." / "long_term" /"logs" / "ot_scheduling_lt.log")
        elif baseline:
            os.makedirs(self.module_root / ".." / "baseline_run" / "logs", exist_ok=True)
            self.logger = get_logger("ot_scheduling_baseline.solver", log_file=self.module_root / ".." / "baseline_run" / "logs" / "ot_scheduling_baseline.log")
        else:
            self.logger = get_logger("ot_scheduling.solver", log_file=self.module_root / "logs" / "ot_scheduling.log")

    def solve(self):
        logger = self.logger
        logger.info(f'Preparing to solve OT scheduling model for instance {self.instance}, month \
            {self.month}, year {self.year} using solver {self.solverName}')
        
        if check_available_solvers(self.solverName):
            solver = pyo.SolverFactory(self.solverName)
            objFunctionNum = 0
            
            self.ot_model.createAllocConstraints(self.model_obj, self.modelParams)
            self.logger.info('------------------------------Solving Feasibility Obj---------------------------------')
            initTime_general = time.time()
            # self.ot_model.createBalanceConstraints(self.model_obj, self.modelParams)
            self.ot_model.createSequentialBlocksConstraints(self.model_obj, self.modelParams)
            expr = self.objFunctions[objFunctionNum]
            results = self.ot_model.changeObjFunctionAndSolve(self.model_obj, self.modelParams, expr, pyo.minimize, ordinalObj=objFunctionNum, solver=solver)
            
            self.logger.info('------------------------------Solving Obj1 (grade)---------------------------------')
            f0Result = pyo.value(self.model_obj.obj)
            self.model_obj.objF0Constraint = pyo.ConstraintList()
            self.model_obj.objF0Constraint.add(self.objFunctions[objFunctionNum] <= f0Result)
            objFunctionNum = 1
            expr = self.objFunctions[objFunctionNum]
            results = self.ot_model.changeObjFunctionAndSolve(self.model_obj, self.modelParams, expr, pyo.minimize, ordinalObj=objFunctionNum, solver=solver)
            
            self.logger.info('------------------------------Solving Obj2---------------------------------')
            f1Result = pyo.value(self.model_obj.obj)
            self.model_obj.objF1Constraint = pyo.ConstraintList()
            self.model_obj.objF1Constraint.add(self.objFunctions[objFunctionNum] <= f1Result)
            objFunctionNum = 2
            expr = self.objFunctions[objFunctionNum]
            results = self.ot_model.changeObjFunctionAndSolve(self.model_obj, self.modelParams, expr, pyo.maximize, ordinalObj=objFunctionNum, solver=solver)

            self.logger.info('------------------------------Solving Obj3---------------------------------')
            f2Result = pyo.value(self.model_obj.obj)
            self.model_obj.objF2Constraint = pyo.ConstraintList()
            self.model_obj.objF2Constraint.add(self.objFunctions[objFunctionNum] >= f2Result)
            objFunctionNum = 3
            expr = self.objFunctions[objFunctionNum]
            results = self.ot_model.changeObjFunctionAndSolve(self.model_obj, self.modelParams, expr, pyo.maximize, ordinalObj=objFunctionNum, solver=solver)

            # self.logger.info('------------------------------Solving Obj4---------------------------------')
            # f3Result = pyo.value(self.model_obj.obj)
            # self.model_obj.objF3Constraint = pyo.ConstraintList()
            # self.model_obj.objF3Constraint.add(self.objFunctions[objFunctionNum] >= f3Result)
            # objFunctionNum = 4
            # expr = self.objFunctions[objFunctionNum]
            # results = self.ot_model.changeObjFunctionAndSolve(self.model_obj, self.modelParams, expr, pyo.maximize, ordinalObj=objFunctionNum, solver=solver)

            self.logger.info('------------------------------Solving Obj4---------------------------------')
            f4Result = pyo.value(self.model_obj.obj)
            self.model_obj.objF4Constraint = pyo.ConstraintList()
            self.model_obj.objF4Constraint.add(self.objFunctions[objFunctionNum] >= f4Result)
            objFunctionNum = 4
            expr = self.objFunctions[objFunctionNum]
            results = self.ot_model.changeObjFunctionAndSolve(self.model_obj, self.modelParams, expr, pyo.maximize, ordinalObj=objFunctionNum, solver=solver)

            self.logger.info('---------------------------Hierarchical Sol.-------------------------------')
            finishTime_general = time.time()
            self.logger.info(f'Total time to solve hierarchical model: {finishTime_general - initTime_general}')
            
            return results
        else:
            self.logger.error(f'Solver {self.solverName} not available...')
        
