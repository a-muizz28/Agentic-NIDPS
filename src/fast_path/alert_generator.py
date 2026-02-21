"""
Async alert generation for detected threats.
"""

import os
import time
import json
import threading
import queue
from typing import Dict, Optional, Any, List
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
import logging
from logging.handlers import TimedRotatingFileHandler
import hashlib

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None

from .decision_engine import Decision, Action
from .flow_manager import FlowStatistics


@dataclass
class Alert:
    alert_id: str = ""
    
    timestamp: str = ""
    timestamp_epoch: float = 0.0
    
    src_ip: str = ""
    dst_ip: str = ""
    src_port: int = 0
    dst_port: int = 0
    protocol: int = 0
    flow_id: str = ""
    
    attack_type: str = "unknown"
    severity: int = 1  # 1-5
    
    xgboost_prediction: int = 0
    xgboost_confidence: float = 0.0
    autoencoder_mse: float = 0.0
    autoencoder_is_anomaly: bool = False
    
    action: str = ""
    secondary_action: str = ""
    reason: str = ""
    
    flow_features: Optional[List[float]] = None
    
    inference_time_us: float = 0.0
    decision_time_us: float = 0.0
    
    def __post_init__(self):
        """Generate alert_id and timestamp if not set."""
        if not self.timestamp:
            now = datetime.utcnow()
            self.timestamp = now.isoformat() + "Z"
            self.timestamp_epoch = time.time()
        
        if not self.alert_id:
            content = f"{self.timestamp}{self.src_ip}{self.dst_ip}{self.src_port}{self.dst_port}"
            self.alert_id = hashlib.md5(content.encode()).hexdigest()[:16]
        
        if not self.flow_id:
            self.flow_id = f"{self.src_ip}-{self.dst_ip}-{self.src_port}-{self.dst_port}-{self.protocol}"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert alert to dictionary."""
        d = asdict(self)
        if d['flow_features'] is None:
            del d['flow_features']
        return d
    
    def to_json(self) -> str:
        """Convert alert to JSON string."""
        return json.dumps(self.to_dict())


class AlertGenerator:
    """Async alert generator with Redis/file backends."""
    
    def __init__(
        self,
        enabled: bool = True,
        backend: str = "file",
        file_directory: str = "data/alerts",
        file_rotation: str = "hourly",
        max_file_size_mb: int = 100,
        redis_host: str = "localhost",
        redis_port: int = 6379,
        redis_db: int = 0,
        redis_queue_name: str = "firewall:alerts",
        redis_password: str = "",
        redis_timeout: int = 5,
        redis_max_queue_size: int = 100000,
        batch_enabled: bool = True,
        batch_size: int = 100,
        flush_interval_ms: int = 1000
    ):
        """
        Initialize the alert generator.
        """
        self.enabled = enabled
        self.backend = backend.lower()
        self.file_directory = file_directory
        self.file_rotation = file_rotation
        self.max_file_size_mb = max_file_size_mb
        self.batch_enabled = batch_enabled
        self.batch_size = batch_size
        self.flush_interval_ms = flush_interval_ms
        
        self.redis_host = redis_host
        self.redis_port = redis_port
        self.redis_db = redis_db
        self.redis_queue_name = redis_queue_name
        self.redis_password = redis_password
        self.redis_timeout = redis_timeout
        self.redis_max_queue_size = redis_max_queue_size
        
        self._alert_queue: queue.Queue = queue.Queue(maxsize=10000)
        self._batch_buffer: List[Alert] = []
        self._last_flush = time.time()
        
        self._redis_client: Optional[Any] = None
        self._redis_available = False
        
        self._current_file: Optional[Any] = None
        self._current_file_path: Optional[str] = None
        
        self._alerts_generated = 0
        self._alerts_written = 0
        self._alerts_dropped = 0
        self._write_errors = 0
        
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None
        
        self._logger = logging.getLogger("fast_path.alert_generator")
        
        if enabled:
            self._init_backends()
    
    def _init_backends(self) -> None:
        """Initialize configured backends."""
        if self.backend in ("file", "both"):
            Path(self.file_directory).mkdir(parents=True, exist_ok=True)
            self._rotate_file()
        
        if self.backend in ("redis", "both"):
            self._connect_redis()
    
    def _connect_redis(self) -> None:
        """Connect to Redis server."""
        if not REDIS_AVAILABLE:
            self._logger.warning("Redis not available. Install with: pip install redis")
            self._redis_available = False
            return
        
        try:
            self._redis_client = redis.Redis(
                host=self.redis_host,
                port=self.redis_port,
                db=self.redis_db,
                password=self.redis_password if self.redis_password else None,
                socket_timeout=self.redis_timeout,
                decode_responses=True
            )
            self._redis_client.ping()
            self._redis_available = True
            self._logger.info(f"Connected to Redis at {self.redis_host}:{self.redis_port}")
        except Exception as e:
            self._logger.warning(f"Failed to connect to Redis: {e}")
            self._redis_available = False
    
    def _rotate_file(self) -> None:
        """Rotate to a new alert file."""
        if self._current_file:
            try:
                self._current_file.close()
            except:
                pass
        
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        filename = f"alerts_{timestamp}.jsonl"
        self._current_file_path = os.path.join(self.file_directory, filename)
        
        try:
            self._current_file = open(self._current_file_path, 'a', encoding='utf-8')
        except Exception as e:
            self._logger.error(f"Failed to open alert file: {e}")
            self._current_file = None
    
    def start(self) -> None:
        """Start the alert generator worker thread."""
        if not self.enabled or self._running:
            return
        
        self._running = True
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name="AlertGenerator-Worker"
        )
        self._worker_thread.start()
    
    def stop(self) -> None:
        """Stop the alert generator and flush remaining alerts."""
        self._running = False
        
        self._flush_batch()
        
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=5)
        
        if self._current_file:
            try:
                self._current_file.close()
            except:
                pass
    
    def _worker_loop(self) -> None:
        """Worker thread main loop."""
        while self._running:
            try:
                alert = self._alert_queue.get(timeout=0.1)
                
                if self.batch_enabled:
                    if len(self._batch_buffer) >= self.batch_size * 2:
                        self._flush_batch()
                    self._batch_buffer.append(alert)
                    
                    if (len(self._batch_buffer) >= self.batch_size or
                        time.time() - self._last_flush > self.flush_interval_ms / 1000):
                        self._flush_batch()
                else:
                    self._write_alert(alert)
                
                self._alert_queue.task_done()
                
            except queue.Empty:
                if self.batch_enabled and self._batch_buffer:
                    if time.time() - self._last_flush > self.flush_interval_ms / 1000:
                        self._flush_batch()
            except Exception as e:
                self._logger.error(f"Error in alert worker: {e}")
    
    def _flush_batch(self) -> None:
        """Flush buffered alerts to backends."""
        if not self._batch_buffer:
            return
        
        for alert in self._batch_buffer:
            self._write_alert(alert)
        
        self._batch_buffer.clear()
        self._last_flush = time.time()
    
    def _write_alert(self, alert: Alert) -> None:
        """Write alert to configured backends."""
        alert_json = alert.to_json()
        
        if self.backend in ("file", "both") and self._current_file:
            try:
                self._current_file.write(alert_json + "\n")
                self._current_file.flush()
                self._alerts_written += 1
                
                if self._should_rotate_file():
                    self._rotate_file()
            except Exception as e:
                self._logger.error(f"Failed to write alert to file: {e}")
                self._write_errors += 1
        
        if self.backend in ("redis", "both") and self._redis_available:
            try:
                queue_len = self._redis_client.llen(self.redis_queue_name)
                if queue_len < self.redis_max_queue_size:
                    self._redis_client.rpush(self.redis_queue_name, alert_json)
                    self._alerts_written += 1
                else:
                    self._alerts_dropped += 1
            except Exception as e:
                self._logger.error(f"Failed to push alert to Redis: {e}")
                self._write_errors += 1
                self._connect_redis()
    
    def _should_rotate_file(self) -> bool:
        """Check if file rotation is needed."""
        if not self._current_file_path or not os.path.exists(self._current_file_path):
            return False
        
        if self.file_rotation == "size":
            size_mb = os.path.getsize(self._current_file_path) / (1024 * 1024)
            return size_mb >= self.max_file_size_mb
        
        elif self.file_rotation == "hourly":
            file_time = os.path.getctime(self._current_file_path)
            file_hour = datetime.fromtimestamp(file_time).hour
            current_hour = datetime.now().hour
            return file_hour != current_hour
        
        elif self.file_rotation == "daily":
            file_time = os.path.getctime(self._current_file_path)
            file_day = datetime.fromtimestamp(file_time).day
            current_day = datetime.now().day
            return file_day != current_day
        
        return False
    
    def generate_alert(
        self,
        decision: Decision,
        flow: FlowStatistics,
        features: Optional[List[float]] = None
    ) -> Optional[Alert]:
        """Generate alert for detected threat (non-blocking)."""
        if not self.enabled:
            return None
        
        if decision.action == Action.ALLOW and decision.secondary_action is None:
            return None
        
        self._alerts_generated += 1
        
        alert = Alert(
            src_ip=flow.src_ip,
            dst_ip=flow.dst_ip,
            src_port=flow.src_port,
            dst_port=flow.dst_port,
            protocol=flow.protocol,
            attack_type=decision.attack_type,
            severity=decision.severity,
            xgboost_prediction=decision.xgboost_prediction,
            xgboost_confidence=decision.xgboost_confidence,
            autoencoder_mse=decision.autoencoder_mse,
            autoencoder_is_anomaly=decision.autoencoder_is_anomaly,
            action=decision.action.name,
            secondary_action=decision.secondary_action.name if decision.secondary_action else "",
            reason=decision.reason,
            flow_features=list(features) if features is not None else None,
            decision_time_us=decision.decision_time_us
        )
        
        try:
            self._alert_queue.put_nowait(alert)
            return alert
        except queue.Full:
            self._alerts_dropped += 1
            self._logger.warning("Alert queue full, dropping alert")
            return None
    
    def generate_alert_simple(
        self,
        src_ip: str,
        dst_ip: str,
        src_port: int,
        dst_port: int,
        protocol: int,
        attack_type: str,
        severity: int,
        action: str,
        reason: str
    ) -> Optional[Alert]:
        """
        Generate a simple alert without full decision/flow objects.
            Generated Alert or None
        """
        if not self.enabled:
            return None
        
        self._alerts_generated += 1
        
        alert = Alert(
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=src_port,
            dst_port=dst_port,
            protocol=protocol,
            attack_type=attack_type,
            severity=severity,
            action=action,
            reason=reason
        )
        
        try:
            self._alert_queue.put_nowait(alert)
            return alert
        except queue.Full:
            self._alerts_dropped += 1
            return None
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get alert generator statistics.
        """
        return {
            'enabled': self.enabled,
            'backend': self.backend,
            'alerts_generated': self._alerts_generated,
            'alerts_written': self._alerts_written,
            'alerts_dropped': self._alerts_dropped,
            'write_errors': self._write_errors,
            'queue_size': self._alert_queue.qsize(),
            'batch_buffer_size': len(self._batch_buffer),
            'redis_available': self._redis_available,
            'current_file': self._current_file_path
        }


def create_alert_generator(config: Dict[str, Any]) -> AlertGenerator:
    """
    Factory function to create AlertGenerator from configuration.
        Configured AlertGenerator instance
    """
    alerts_config = config.get('alerts', {})
    redis_config = alerts_config.get('redis', {})
    batch_config = alerts_config.get('batching', {})
    
    return AlertGenerator(
        enabled=alerts_config.get('enabled', True),
        backend=alerts_config.get('backend', 'file'),
        file_directory=alerts_config.get('file_directory', 'data/alerts'),
        file_rotation=alerts_config.get('file_rotation', 'hourly'),
        max_file_size_mb=alerts_config.get('max_file_size_mb', 100),
        redis_host=redis_config.get('host', 'localhost'),
        redis_port=redis_config.get('port', 6379),
        redis_db=redis_config.get('db', 0),
        redis_queue_name=redis_config.get('queue_name', 'firewall:alerts'),
        redis_password=redis_config.get('password', ''),
        redis_timeout=redis_config.get('timeout', 5),
        redis_max_queue_size=redis_config.get('max_queue_size', 100000),
        batch_enabled=batch_config.get('enabled', True),
        batch_size=batch_config.get('batch_size', 100),
        flush_interval_ms=batch_config.get('flush_interval_ms', 1000)
    )


if __name__ == "__main__":
    from .decision_engine import Decision, Action, DecisionMetrics
    from .flow_manager import FlowStatistics
    
    generator = AlertGenerator(
        enabled=True,
        backend="file",
        file_directory="data/alerts"
    )
    generator.start()
    
    print("Alert Generator Test")
    print("=" * 50)
    
    for i in range(5):
        flow = FlowStatistics(
            flow_key=(f"192.168.1.{i}", "10.0.0.1", 12345 + i, 80, 6)
        )
        flow.src_ip = f"192.168.1.{i}"
        flow.dst_ip = "10.0.0.1"
        flow.src_port = 12345 + i
        flow.dst_port = 80
        flow.protocol = 6
        
        decision = Decision(
            action=Action.BLOCK if i % 2 == 0 else Action.RATE_LIMIT,
            reason=f"Test alert {i}",
            rule_triggered="TEST_SAMPLE",
            confidence=0.85,
            metrics=DecisionMetrics(
                xgb_confidence=0.85,
                xgb_prediction=1,
                ae_mse=0.008,
                ae_threshold=0.005591,
                ae_mse_ratio=0.008 / 0.005591,
            ),
            attack_type="test_attack",
            severity=3 + (i % 3),
        )
        
        alert = generator.generate_alert(decision, flow)
        if alert:
            print(f"Generated alert: {alert.alert_id}")
    
    time.sleep(2)
    
    stats = generator.get_stats()
    print(f"\nAlert Generator Stats:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    generator.stop()
