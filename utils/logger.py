"""
Logger Module

Configurable logging setup for the trading bot.
"""

import sys
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str,
    level: str = "INFO",
    log_file: Optional[str] = None,
    console: bool = True,
) -> 'Logger':
    """
    Set up a logger with file and console handlers.
    
    Args:
        name: Logger name
        level: Log level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path
        console: Whether to output to console
        
    Returns:
        Logger instance
    """
    try:
        from loguru import logger
        
        # Remove default handler
        logger.remove()
        
        # Add console handler
        if console:
            logger.add(
                sys.stderr,
                format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - <level>{message}</level>",
                level=level,
                filter=lambda record: record["extra"].get("name", "") == name,
            )
        
        # Add file handler
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            logger.add(
                log_file,
                format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name} - {message}",
                level=level,
                rotation="10 MB",
                retention="7 days",
                filter=lambda record: record["extra"].get("name", "") == name,
            )
        
        # Bind the name
        return logger.bind(name=name)
        
    except ImportError:
        # Fallback to standard logging
        import logging
        
        logger = logging.getLogger(name)
        logger.setLevel(getattr(logging, level.upper()))
        
        formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        if console:
            console_handler = logging.StreamHandler(sys.stderr)
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)
        
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        
        return logger


class Logger:
    """Simple logger wrapper for type hints."""
    
    def __init__(self, name: str):
        self.name = name
        self._logger = setup_logger(name)
    
    def debug(self, message: str) -> None:
        self._logger.debug(message)
    
    def info(self, message: str) -> None:
        self._logger.info(message)
    
    def warning(self, message: str) -> None:
        self._logger.warning(message)
    
    def error(self, message: str) -> None:
        self._logger.error(message)
    
    def critical(self, message: str) -> None:
        self._logger.critical(message)
