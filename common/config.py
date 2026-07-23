import json
from pathlib import Path
from typing import Any, Dict


class Config:
    '''Configuration wrapper for accessing config data.'''
    
    def __init__(self, data: Dict[str, Any]) -> None:
        self.data = data

    def get(self, key: str, default: Any = None) -> Any:
        '''Get a configuration value by key with an optional default.'''
        
        return self.data.get(key, default)

    def module(self, name: str) -> Dict[str, Any]:
        '''Get configuration for a specific module by name.'''
        
        return self.data.get("modules", {}).get(name, {})


def load_config(path: Path) -> Config:
    '''Load configuration from a JSON file.'''
    
    with path.open() as f:
        data = json.load(f)
    return Config(data)
