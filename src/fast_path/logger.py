"""
Structured logging with rotation for the fast-path.
"""

import os
import sys
import time
import json
import logging
import threading
import queue
from typing import Dict, Optional, Any, List
from datetime import datetime
from pathlib import Path
from logging.handlers import TimedRotatingFileHandler, RotatingFileHandler
from dataclasses import dataclass, asdict


@dataclass
class DecisionLogEntry:
    """Log entry for a decision made by the fast-path."""
    timestamp: str
    flow_id: str
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    action: str
    xgboost_prediction: int
    xgboost_confidence: float
    autoencoder_mse: float
    autoencoder_is_anomaly: bool
    inference_time_us: float
    decision_time_us: float
    total_latency_us: float
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict())
    
    def to_text(self) -> str:
        return (
            f"{self.timestamp} | {self.flow_id} | {self.action} | "
            f"XGB:{self.xgboost_prediction}({self.xgboost_confidence:.3f}) | "
            f"AE:{self.autoencoder_mse:.6f}({'A' if self.autoencoder_is_anomaly else 'N'}) | "
            f"{self.total_latency_us:.1f}µs"
        )


@dataclass
class PerformanceLogEntry:
    """Log entry for performance metrics."""
    timestamp: str
    packets_per_second: float
    flows_per_second: float
    avg_latency_us: float
    max_latency_us: float
    min_latency_us: float
    xgboost_inference_us: float
    autoencoder_inference_us: float
    action_distribution: Dict[str, int]
    active_flows: int
    memory_usage_mb: float
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict())


class JsonFormatter(logging.Formatter):
    """JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            'timestamp': datetime.utcnow().isoformat() + 'Z',
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage()
        }
        
        if hasattr(record, 'extra_data'):
            log_data.update(record.extra_data)
        
        return json.dumps(log_data)


class FastPathLogger:
    """Async logger with separate decision, performance, and error streams."""
    
    def __init__(
        self,
        log_level: str = "INFO",
        console_enabled: bool = True,
        file_enabled: bool = True,
        decisions_path: str = "logs/fast_path/decisions.log",
        performance_path: str = "logs/fast_path/performance.log",
        errors_path: str = "logs/fast_path/errors.log",
        decisions_rotation: str = "hourly",
        performance_rotation: str = "hourly",
        errors_rotation: str = "daily",
        decisions_max_files: int = 24,
        performance_max_files: int = 24,
        errors_max_files: int = 7,
        log_format: str = "json"
    ):
        self.log_level = getattr(logging, log_level.upper(), logging.INFO)
        self.console_enabled = console_enabled
        self.file_enabled = file_enabled
        self.log_format = log_format
        
        for path in [decisions_path, performance_path, errors_path]:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        self._log_queue: queue.Queue = queue.Queue(maxsize=10000)
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None
        
        self._decisions_logged = 0
        self._performance_logged = 0
        self._errors_logged = 0
        
        self._decisions_logger = self._create_logger(
            "fast_path.decisions",
            decisions_path,
            decisions_rotation,
            decisions_max_files
        )
        
        self._performance_logger = self._create_logger(
            "fast_path.performance",
            performance_path,
            performance_rotation,
            performance_max_files
        )
        
        self._errors_logger = self._create_logger(
            "fast_path.errors",
            errors_path,
            errors_rotation,
            errors_max_files
        )
        
        self._main_logger = logging.getLogger("fast_path")
        self._main_logger.setLevel(self.log_level)
        
        if console_enabled and not self._main_logger.handlers:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(self.log_level)
            console_handler.setFormatter(logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            ))
            self._main_logger.addHandler(console_handler)
    
    def _create_logger(
        self,
        name: str,
        path: str,
        rotation: str,
        max_files: int
    ) -> logging.Logger:
        """
        Create a logger with file handler and rotation.
            Configured logger
        """
        logger = logging.getLogger(name)
        logger.setLevel(self.log_level)
        logger.propagate = False  # Don't propagate to root logger
        
        if not self.file_enabled:
            return logger
        
        if rotation == "hourly":
            handler = TimedRotatingFileHandler(
                path,
                when='H',
                interval=1,
                backupCount=max_files,
                encoding='utf-8'
            )
        elif rotation == "daily":
            handler = TimedRotatingFileHandler(
                path,
                when='midnight',
                interval=1,
                backupCount=max_files,
                encoding='utf-8'
            )
        else:
            handler = RotatingFileHandler(
                path,
                maxBytes=100 * 1024 * 1024,  # 100MB
                backupCount=max_files,
                encoding='utf-8'
            )
        
        if self.log_format == "json":
            handler.setFormatter(JsonFormatter())
        else:
            handler.setFormatter(logging.Formatter(
                '%(asctime)s | %(message)s'
            ))
        
        logger.addHandler(handler)
        return logger
    
    def start(self) -> None:
        """Start the async logging worker thread."""
        if self._running:
            return
        
        self._running = True
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name="FastPathLogger-Worker"
        )
        self._worker_thread.start()
    
    def stop(self) -> None:
        """Stop the logger and flush remaining entries."""
        self._running = False
        
        while not self._log_queue.empty():
            try:
                log_type, entry = self._log_queue.get_nowait()
                self._write_log(log_type, entry)
            except queue.Empty:
                break
        
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=5)
    
    def _worker_loop(self) -> None:
        """Worker thread for async logging."""
        while self._running:
            try:
                log_type, entry = self._log_queue.get(timeout=0.1)
                self._write_log(log_type, entry)
                self._log_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                self._errors_logger.error(f"Logging error: {e}")
    
    def _write_log(self, log_type: str, entry: Any) -> None:
        """Write log entry to appropriate logger."""
        try:
            if log_type == "decision":
                if self.log_format == "json":
                    self._decisions_logger.info(entry.to_json())
                else:
                    self._decisions_logger.info(entry.to_text())
                self._decisions_logged += 1
            
            elif log_type == "performance":
                self._performance_logger.info(entry.to_json())
                self._performance_logged += 1
            
            elif log_type == "error":
                self._errors_logger.error(entry)
                self._errors_logged += 1
        
        except Exception as e:
            self._errors_logger.error(f"Failed to write log: {e}")
    
    def log_decision(
        self,
        flow_id: str,
        src_ip: str,
        dst_ip: str,
        src_port: int,
        dst_port: int,
        protocol: int,
        action: str,
        xgboost_prediction: int,
        xgboost_confidence: float,
        autoencoder_mse: float,
        autoencoder_is_anomaly: bool,
        inference_time_us: float,
        decision_time_us: float,
        total_latency_us: float
    ) -> None:
        """
        Log a packet/flow decision (async).
        """
        entry = DecisionLogEntry(
            timestamp=datetime.utcnow().isoformat() + 'Z',
            flow_id=flow_id,
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=src_port,
            dst_port=dst_port,
            protocol=protocol,
            action=action,
            xgboost_prediction=xgboost_prediction,
            xgboost_confidence=xgboost_confidence,
            autoencoder_mse=autoencoder_mse,
            autoencoder_is_anomaly=autoencoder_is_anomaly,
            inference_time_us=inference_time_us,
            decision_time_us=decision_time_us,
            total_latency_us=total_latency_us
        )
        
        try:
            self._log_queue.put_nowait(("decision", entry))
        except queue.Full:
            pass  # Drop log entry if queue is full
    
    def log_performance(
        self,
        packets_per_second: float,
        flows_per_second: float,
        avg_latency_us: float,
        max_latency_us: float,
        min_latency_us: float,
        xgboost_inference_us: float,
        autoencoder_inference_us: float,
        action_distribution: Dict[str, int],
        active_flows: int,
        memory_usage_mb: float
    ) -> None:
        """
        Log performance metrics (async).
        """
        entry = PerformanceLogEntry(
            timestamp=datetime.utcnow().isoformat() + 'Z',
            packets_per_second=packets_per_second,
            flows_per_second=flows_per_second,
            avg_latency_us=avg_latency_us,
            max_latency_us=max_latency_us,
            min_latency_us=min_latency_us,
            xgboost_inference_us=xgboost_inference_us,
            autoencoder_inference_us=autoencoder_inference_us,
            action_distribution=action_distribution,
            active_flows=active_flows,
            memory_usage_mb=memory_usage_mb
        )
        
        try:
            self._log_queue.put_nowait(("performance", entry))
        except queue.Full:
            pass
    
    def log_error(self, message: str, exc_info: bool = False) -> None:
        """
        Log an error (async).
        """
        if exc_info:
            import traceback
            message = f"{message}\n{traceback.format_exc()}"
        
        try:
            self._log_queue.put_nowait(("error", message))
        except queue.Full:
            self._errors_logger.error(message)
    
    def info(self, message: str) -> None:
        """Log info message."""
        self._main_logger.info(message)
    
    def warning(self, message: str) -> None:
        """Log warning message."""
        self._main_logger.warning(message)
    
    def error(self, message: str, exc_info: bool = False) -> None:
        """Log error message."""
        self._main_logger.error(message, exc_info=exc_info)
        self.log_error(message, exc_info)
    
    def debug(self, message: str) -> None:
        """Log debug message."""
        self._main_logger.debug(message)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get logging statistics."""
        return {
            'decisions_logged': self._decisions_logged,
            'performance_logged': self._performance_logged,
            'errors_logged': self._errors_logged,
            'queue_size': self._log_queue.qsize(),
            'log_level': logging.getLevelName(self.log_level),
            'console_enabled': self.console_enabled,
            'file_enabled': self.file_enabled,
            'format': self.log_format
        }


def create_logger(config: Dict[str, Any]) -> FastPathLogger:
    """
    Factory function to create FastPathLogger from configuration.
        Configured FastPathLogger instance
    """
    logging_config = config.get('logging', {})
    decisions_config = logging_config.get('decisions', {})
    performance_config = logging_config.get('performance', {})
    errors_config = logging_config.get('errors', {})
    
    return FastPathLogger(
        log_level=logging_config.get('level', 'INFO'),
        console_enabled=logging_config.get('console_enabled', True),
        file_enabled=logging_config.get('file_enabled', True),
        decisions_path=decisions_config.get('path', 'logs/fast_path/decisions.log'),
        performance_path=performance_config.get('path', 'logs/fast_path/performance.log'),
        errors_path=errors_config.get('path', 'logs/fast_path/errors.log'),
        decisions_rotation=decisions_config.get('rotation', 'hourly'),
        performance_rotation=performance_config.get('rotation', 'hourly'),
        errors_rotation=errors_config.get('rotation', 'daily'),
        decisions_max_files=decisions_config.get('max_files', 24),
        performance_max_files=performance_config.get('max_files', 24),
        errors_max_files=errors_config.get('max_files', 7),
        log_format=decisions_config.get('format', 'json')
    )


