from pathlib import Path


class Paths:
    def __init__(self, project_root: Path) -> None:
        '''Manage common paths within the project structure.'''
        
        self.project_root = project_root
        self.config_dir = project_root / "config"
        self.outputs_dir = project_root / "output"
        self.input_dir = project_root / "input"
        
    def module_root(self, module_name: str) -> Path:
        '''Get the root directory path for a specific module.'''
        return self.project_root / "modules" / module_name

    def module_output(self, module_name: str) -> Path:
        '''Get the output directory path for a specific module.'''
        return self.outputs_dir / module_name

    def module_data(self, module_name: str) -> Path:
        '''Get the input data directory path for a specific module.'''
        return self.input_dir / module_name
