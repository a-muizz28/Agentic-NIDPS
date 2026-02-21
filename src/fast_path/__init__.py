"""
Fast-path data plane for real-time IDS/IPS.
"""

from .packet_capture import PacketCapture, PacketInfo, CaptureMode, create_packet_capture
from .flow_manager import FlowManager, FlowStatistics, create_flow_manager
from .feature_extractor import (
    FeatureExtractor, 
    AnomalyFeatureExtractor,
    FEATURE_NAMES,
    NUM_FEATURES,
    create_feature_extractor
)
from .ml_engine import (
    MLEngine,
    XGBoostPrediction,
    AutoencoderPrediction,
    EnsemblePrediction,
    create_ml_engine
)
from .decision_engine import (
    DecisionEngine,
    Decision,
    DecisionMetrics,
    Action,
    PolicyMode,
    ThresholdConfig,
    create_decision_engine,
    create_decision_engine_from_config,
)
from .action_handler import (
    ActionHandler,
    ActionResult,
    TokenBucket,
    create_action_handler
)
from .alert_generator import (
    AlertGenerator,
    Alert,
    create_alert_generator
)
from .logger import (
    FastPathLogger,
    DecisionLogEntry,
    PerformanceLogEntry,
    create_logger
)

__all__ = [
    'PacketCapture',
    'PacketInfo', 
    'CaptureMode',
    'create_packet_capture',
    
    'FlowManager',
    'FlowStatistics',
    'create_flow_manager',
    
    'FeatureExtractor',
    'AnomalyFeatureExtractor',
    'FEATURE_NAMES',
    'NUM_FEATURES',
    'create_feature_extractor',
    
    'MLEngine',
    'XGBoostPrediction',
    'AutoencoderPrediction',
    'EnsemblePrediction',
    'create_ml_engine',
    
    'DecisionEngine',
    'Decision',
    'DecisionMetrics',
    'Action',
    'PolicyMode',
    'ThresholdConfig',
    'create_decision_engine',
    'create_decision_engine_from_config',
    
    'ActionHandler',
    'ActionResult',
    'TokenBucket',
    'create_action_handler',
    
    'AlertGenerator',
    'Alert',
    'create_alert_generator',
    
    'FastPathLogger',
    'DecisionLogEntry',
    'PerformanceLogEntry',
    'create_logger',
]

__version__ = "1.0.0"
__author__ = "Agentic Firewall IDS"
