import logging
from pathlib import Path
from typing import Optional


def get_logger(name: str = "ltm", log_level: str = "INFO", log_file: Optional[Path] = None) -> logging.Logger:
    '''Get a configured logger.'''
    
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    level = getattr(logging, log_level.upper(), logging.INFO)
    logger.setLevel(level)

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s - %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.removeHandler(stream_handler)
    else:
        logger.addHandler(stream_handler)

    logger.propagate = False
    return logger

def del_logger(name: str) -> None:
    '''Delete a logger by name.'''
    
    logger = logging.getLogger(name)
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logging.Logger.manager.loggerDict.pop(name, None)