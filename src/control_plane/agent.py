"""Main Control Plane agent orchestrating LLM-powered security analysis."""

import os
import sys
import json
import time
import signal
import logging
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional, Callable, Tuple
from dataclasses import dataclass, field, asdict

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from .knowledge_base import KnowledgeBase, IncidentRecord, ConfigChangeRecord
from .llm_engine import LLMEngine, LLMConfig, LLMResponse
from .agent_workflow import (
    build_workflow_graph,
    create_initial_state,
    AnalysisContext,
    WorkflowState
)

logger = logging.getLogger(__name__)


@dataclass
class AgentConfig:
    """Configuration for the Control Plane Agent."""
    raw_config: Dict[str, Any] = field(default_factory=dict)

    analysis_interval_seconds: int = 480  # 8 minutes
    lookback_window_seconds: int = 3600   # 1 hour
    min_alerts_for_analysis: int = 10
    continuous_mode: bool = True
    
    llm_model: str = "llama3.2:1b"
    llm_temperature: float = 0.3
    llm_max_tokens: int = 2048
    llm_timeout: int = 60
    ollama_base_url: str = "http://localhost:11434"
    llm_retry_attempts: int = 3
    llm_retry_delay: int = 2
    llm_verbose: bool = False
    
    rag_similarity_threshold: float = 0.7
    rag_max_similar_incidents: int = 5
    chroma_persist_dir: str = "data/control_plane/chroma_db"
    rag_cache_embeddings: bool = True
    rag_max_cache_size: int = 1000
    
    max_threshold_change: float = 0.5
    require_validation: bool = True
    max_validation_attempts: int = 3
    safety_dry_run_mode: bool = False
    safety_blocked_operations: List[str] = field(default_factory=list)
    safety_require_human_approval_for: List[str] = field(default_factory=list)
    
    generate_html_reports: bool = True
    include_llm_reasoning: bool = True
    reporting_formats: List[str] = field(default_factory=lambda: ["json", "markdown"])
    reporting_include_visualizations: bool = True
    reporting_retention_days: int = 30
    
    fast_path_log_dir: str = "logs/fast_path"
    alerts_dir: str = "data/alerts"
    decision_log_path: str = "logs/control_plane/llm_decisions.log"
    policies_dir: str = "configs/policies"
    fast_path_config_path: str = "configs/fast_path_config.yaml"
    
    notifications: Dict[str, Any] = field(default_factory=dict)
    performance: Dict[str, Any] = field(default_factory=dict)
    debug: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def from_yaml(cls, config_path: str) -> "AgentConfig":
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config_data = yaml.safe_load(f) or {}
        
        analysis_cfg = config_data.get("analysis", {})
        llm_cfg = config_data.get("llm", {})
        rag_cfg = config_data.get("rag", {})
        safety_cfg = config_data.get("safety", {})
        reporting_cfg = config_data.get("reporting", {})
        paths_cfg = config_data.get("paths", {})
        notifications_cfg = config_data.get("notifications", {})
        performance_cfg = config_data.get("performance", {})
        debug_cfg = config_data.get("debug", {})

        return cls(
            raw_config=config_data,
            analysis_interval_seconds=analysis_cfg.get("interval_seconds", 480),
            lookback_window_seconds=analysis_cfg.get("lookback_window_seconds", 3600),
            min_alerts_for_analysis=analysis_cfg.get("min_alerts_for_analysis", 10),
            continuous_mode=analysis_cfg.get("continuous_mode", True),
            
            llm_model=llm_cfg.get("model", "llama3.2:1b"),
            llm_temperature=llm_cfg.get("temperature", 0.3),
            llm_max_tokens=llm_cfg.get("max_tokens", 2048),
            llm_timeout=llm_cfg.get("timeout", 60),
            ollama_base_url=llm_cfg.get("base_url", "http://localhost:11434"),
            llm_retry_attempts=llm_cfg.get("max_retries", 3),
            llm_retry_delay=llm_cfg.get("retry_delay", 2),
            llm_verbose=llm_cfg.get("verbose", False),
            
            rag_similarity_threshold=rag_cfg.get("similarity_threshold", 0.7),
            rag_max_similar_incidents=rag_cfg.get("max_similar_incidents", 5),
            chroma_persist_dir=rag_cfg.get("persist_dir", "data/control_plane/chroma_db"),
            rag_cache_embeddings=rag_cfg.get("cache_embeddings", True),
            rag_max_cache_size=rag_cfg.get("max_cache_size", 1000),
            
            max_threshold_change=safety_cfg.get("max_threshold_change", 0.5),
            require_validation=safety_cfg.get("require_validation", True),
            max_validation_attempts=safety_cfg.get("max_validation_attempts", 3),
            safety_dry_run_mode=safety_cfg.get("dry_run_mode", False),
            safety_blocked_operations=safety_cfg.get("blocked_operations", []) or [],
            safety_require_human_approval_for=safety_cfg.get("require_human_approval_for", []) or [],
            
            generate_html_reports=reporting_cfg.get("generate_html", True),
            include_llm_reasoning=reporting_cfg.get("include_llm_reasoning", True),
            reporting_formats=reporting_cfg.get("formats", ["json", "markdown"]),
            reporting_include_visualizations=reporting_cfg.get("include_visualizations", True),
            reporting_retention_days=reporting_cfg.get("retention_days", 30),
            
            fast_path_log_dir=paths_cfg.get("fast_path_logs", "logs/fast_path"),
            alerts_dir=paths_cfg.get("alerts", "data/alerts"),
            decision_log_path=paths_cfg.get("decision_log", "logs/control_plane/llm_decisions.log"),
            policies_dir=paths_cfg.get("policies", "configs/policies"),
            fast_path_config_path=paths_cfg.get("fast_path_config", "configs/fast_path_config.yaml"),
            
            notifications=notifications_cfg,
            performance=performance_cfg,
            debug=debug_cfg
        )


@dataclass
class AnalysisResult:
    """Result of a single analysis cycle."""
    timestamp: str
    cycle_number: int
    statistics: Dict[str, Any]
    threat_level: str
    proposed_changes: List[Dict[str, Any]]
    applied_changes: List[Dict[str, Any]]
    decision: str
    llm_reasoning: Dict[str, Any]
    similar_incidents_count: int
    workflow_duration_ms: float
    node_timings: Dict[str, float]
    errors: List[str]
    dry_run: bool
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2, default=str)


class LogAnalyzer:
    """
    Analyzes Fast Path logs to compute statistics.
    
    Reads alert files and aggregates metrics for the analysis window.
    """
    
    def __init__(self, alerts_dir: str = "data/alerts"):
        """Initialize the log analyzer."""
        self.alerts_dir = Path(alerts_dir)
    
    def get_statistics(
        self,
        lookback_seconds: int = 3600,
        end_time: Optional[datetime] = None
    ) -> Dict[str, Any]:
        """
        Compute statistics from alert logs for the given time window.
        
        Args:
            lookback_seconds: How far back to analyze
            end_time: End of analysis window (default: now)
            
        Returns:
            Dictionary with computed statistics
        """
        end_time = end_time or datetime.now()
        start_time = end_time - timedelta(seconds=lookback_seconds)
        
        alerts = self._load_alerts(start_time, end_time)
        
        if not alerts:
            return self._empty_statistics(start_time, end_time)
        
        return self._compute_statistics(alerts, start_time, end_time)
    
    def _load_alerts(
        self,
        start_time: datetime,
        end_time: datetime
    ) -> List[Dict[str, Any]]:
        """Load alerts from JSONL files within the time window."""
        alerts = []
        
        if not self.alerts_dir.exists():
            logger.warning(f"Alerts directory not found: {self.alerts_dir}")
            return alerts
        
        for alert_file in sorted(self.alerts_dir.glob("alerts_*.jsonl")):
            try:
                with open(alert_file, 'r') as f:
                    for line in f:
                        if line.strip():
                            try:
                                alert = json.loads(line)
                                ts_str = alert.get("timestamp", "")
                                if ts_str:
                                    ts_str = ts_str.replace("Z", "+00:00")
                                    try:
                                        ts = datetime.fromisoformat(ts_str)
                                        if ts.tzinfo:
                                            ts = ts.replace(tzinfo=None)
                                    except:
                                        ts = datetime.now()
                                    
                                    if start_time <= ts <= end_time:
                                        alert["parsed_timestamp"] = ts
                                        alerts.append(alert)
                            except json.JSONDecodeError:
                                continue
            except Exception as e:
                logger.warning(f"Error reading {alert_file}: {e}")
        
        return alerts
    
    def _compute_statistics(
        self,
        alerts: List[Dict[str, Any]],
        start_time: datetime,
        end_time: datetime
    ) -> Dict[str, Any]:
        """Compute statistics from loaded alerts."""
        total = len(alerts)
        
        action_counts = {}
        severity_counts = {}
        attack_type_counts = {}
        source_ip_counts = {}
        
        xgboost_confidences = []
        ae_mse_values = []
        inference_times = []
        decision_times = []
        
        for alert in alerts:
            action = alert.get("action", "UNKNOWN")
            action_counts[action] = action_counts.get(action, 0) + 1
            
            severity = alert.get("severity", 0)
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
            
            attack_type = alert.get("attack_type", "unknown")
            attack_type_counts[attack_type] = attack_type_counts.get(attack_type, 0) + 1
            
            src_ip = alert.get("src_ip", "unknown")
            source_ip_counts[src_ip] = source_ip_counts.get(src_ip, 0) + 1
            
            if "xgboost_confidence" in alert:
                xgboost_confidences.append(alert["xgboost_confidence"])
            if "autoencoder_mse" in alert:
                ae_mse_values.append(alert["autoencoder_mse"])
            if "inference_time_us" in alert:
                inference_times.append(alert["inference_time_us"])
            if "decision_time_us" in alert:
                decision_times.append(alert["decision_time_us"])
        
        def safe_avg(values):
            return sum(values) / len(values) if values else 0.0
        
        top_sources = sorted(
            source_ip_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]
        
        return {
            "analysis_window": {
                "start": start_time.isoformat(),
                "end": end_time.isoformat(),
                "duration_seconds": (end_time - start_time).total_seconds()
            },
            "total_alerts": total,
            "alerts_per_minute": total / max((end_time - start_time).total_seconds() / 60, 1),
            "action_distribution": action_counts,
            "block_count": action_counts.get("BLOCK", 0),
            "rate_limit_count": action_counts.get("RATE_LIMIT", 0),
            "allow_count": action_counts.get("ALLOW", 0),
            "block_rate": action_counts.get("BLOCK", 0) / max(total, 1),
            "rate_limit_rate": action_counts.get("RATE_LIMIT", 0) / max(total, 1),
            "severity_distribution": severity_counts,
            "attack_type_distribution": attack_type_counts,
            "top_source_ips": dict(top_sources),
            "unique_source_ips": len(source_ip_counts),
            "model_metrics": {
                "avg_xgboost_confidence": safe_avg(xgboost_confidences),
                "avg_autoencoder_mse": safe_avg(ae_mse_values),
                "max_autoencoder_mse": max(ae_mse_values) if ae_mse_values else 0,
                "avg_inference_time_us": safe_avg(inference_times),
                "avg_decision_time_us": safe_avg(decision_times)
            },
            "high_severity_count": sum(v for k, v in severity_counts.items() if k >= 3),
            "anomaly_count": sum(v for k, v in attack_type_counts.items() if "anomaly" in str(k).lower())
        }
    
    def _empty_statistics(
        self,
        start_time: datetime,
        end_time: datetime
    ) -> Dict[str, Any]:
        """Return empty statistics structure."""
        return {
            "analysis_window": {
                "start": start_time.isoformat(),
                "end": end_time.isoformat(),
                "duration_seconds": (end_time - start_time).total_seconds()
            },
            "total_alerts": 0,
            "alerts_per_minute": 0,
            "action_distribution": {},
            "block_count": 0,
            "rate_limit_count": 0,
            "allow_count": 0,
            "block_rate": 0,
            "rate_limit_rate": 0,
            "severity_distribution": {},
            "attack_type_distribution": {},
            "top_source_ips": {},
            "unique_source_ips": 0,
            "model_metrics": {},
            "high_severity_count": 0,
            "anomaly_count": 0,
            "message": "No alerts found in time window"
        }


class ConversationMemory:
    """
    Maintains conversation context across analysis cycles.
    
    Allows the agent to reference previous analyses and decisions.
    """
    
    def __init__(self, max_cycles: int = 10):
        """Initialize conversation memory."""
        self._history: List[AnalysisResult] = []
        self._max_cycles = max_cycles
    
    def add_result(self, result: AnalysisResult) -> None:
        """Add an analysis result to memory."""
        self._history.append(result)
        
        if len(self._history) > self._max_cycles:
            self._history = self._history[-self._max_cycles:]
    
    def get_context_summary(self) -> str:
        """Get a summary of recent analysis history for LLM context."""
        if not self._history:
            return "This is the first analysis cycle in this session."
        
        summary_parts = [f"Previous {len(self._history)} analysis cycles:"]
        
        for i, result in enumerate(self._history[-5:], 1):
            summary_parts.append(
                f"- Cycle {result.cycle_number} ({result.timestamp}): "
                f"Threat={result.threat_level}, "
                f"Decision={result.decision}, "
                f"Changes={len(result.applied_changes)}"
            )
        
        threat_levels = [r.threat_level for r in self._history[-5:]]
        if all(t == "NORMAL" for t in threat_levels):
            summary_parts.append("Pattern: Consistently normal traffic observed.")
        elif all(t in ["HIGH", "CRITICAL"] for t in threat_levels):
            summary_parts.append("Pattern: Sustained elevated threat level - ongoing incident.")
        elif threat_levels and threat_levels[-1] != threat_levels[0]:
            summary_parts.append(f"Pattern: Threat level changed from {threat_levels[0]} to {threat_levels[-1]}.")
        
        return "\n".join(summary_parts)
    
    def get_recent_decisions(self) -> List[Dict[str, Any]]:
        """Get recent decisions for reference."""
        return [
            {
                "cycle": r.cycle_number,
                "timestamp": r.timestamp,
                "threat_level": r.threat_level,
                "decision": r.decision,
                "changes": r.applied_changes
            }
            for r in self._history[-5:]
        ]
    
    def find_similar_past_cycle(self, current_stats: Dict[str, Any]) -> Optional[AnalysisResult]:
        """
        Find a past cycle with similar statistics.
        
        Returns the most similar past cycle if found.
        """
        if not self._history:
            return None
        
        current_block_rate = current_stats.get("block_rate", 0)
        current_anomaly_count = current_stats.get("anomaly_count", 0)
        
        best_match = None
        best_similarity = 0
        
        for result in self._history:
            past_block_rate = result.statistics.get("block_rate", 0)
            past_anomaly_count = result.statistics.get("anomaly_count", 0)
            
            block_rate_sim = 1 - abs(current_block_rate - past_block_rate)
            anomaly_sim = 1 / (1 + abs(current_anomaly_count - past_anomaly_count))
            
            similarity = (block_rate_sim + anomaly_sim) / 2
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = result
        
        return best_match if best_similarity > 0.8 else None


class ControlPlaneAgent:
    """
    Main Control Plane Agent orchestrating LLM-powered security analysis.
    
    Features:
    - LangGraph workflow for structured decision making
    - RAG-based historical pattern matching with ChromaDB
    - Ollama integration for local LLM inference
    - Conversation memory across analysis cycles
    - Automatic threshold tuning with safety validation
    - Comprehensive logging and explainability
    """
    
    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        config_path: Optional[str] = None
    ):
        """
        Initialize the Control Plane Agent.
        
        Args:
            config: AgentConfig instance
            config_path: Path to YAML configuration file
        """
        if config is not None:
            self.config = config
        else:
            resolved_path = config_path or "configs/control_plane_config.yaml"
            if not Path(resolved_path).exists():
                raise FileNotFoundError(
                    f"Control-plane config file required but not found at {resolved_path}"
                )
            self.config = AgentConfig.from_yaml(resolved_path)
            config_path = resolved_path
        
        logger.info("Initializing Control Plane Agent...")
        self.system_prompt = self._build_system_prompt()
        
        self.knowledge_base = KnowledgeBase(
            persist_directory=self.config.chroma_persist_dir,
            embedding_model="all-MiniLM-L6-v2"
        )
        logger.info("Knowledge base initialized")
        
        self.llm_engine = LLMEngine(
            config=LLMConfig(
                model=self.config.llm_model,
                temperature=self.config.llm_temperature,
                max_tokens=self.config.llm_max_tokens,
                timeout=self.config.llm_timeout,
                base_url=self.config.ollama_base_url,
                verbose=self.config.llm_verbose,
                system_prompt=self.system_prompt
            )
        )
        logger.info(f"LLM engine initialized with model: {self.config.llm_model}")
        
        self.log_analyzer = LogAnalyzer(alerts_dir=self.config.alerts_dir)
        
        self.memory = ConversationMemory(max_cycles=10)

        from .config_manager import ConfigManager
        config_dir = Path(config_path).parent if config_path else Path("configs")
        self.config_manager = ConfigManager(
            config_dir=str(config_dir),
            data_dir="data/policies"
        )
        self.config_manager.fast_path_config = Path(self.config.fast_path_config_path)
        
        self._context = AnalysisContext(
            knowledge_base=self.knowledge_base,
            llm_engine=self.llm_engine,
            config={
                "rag": {
                    "similarity_threshold": self.config.rag_similarity_threshold,
                    "max_similar_incidents": self.config.rag_max_similar_incidents
                },
                "safety": {
                    "max_threshold_change": self.config.max_threshold_change,
                    "require_validation": self.config.require_validation
                }
            },
            log_analyzer=self.log_analyzer,
            config_manager=self.config_manager
        )
        
        self.workflow = build_workflow_graph(self._context)
        logger.info("LangGraph workflow initialized")
        
        self._cycle_number = 0
        self._running = False
        self._stop_event = threading.Event()
        
        self._setup_decision_logger()

    def _build_system_prompt(self) -> str:
        """
        Few-shot system prompt to steer the LLM toward decisive, schema-faithful outputs
        tailored to this environment.
        """
        return (
            "You are the Control Plane LLM for Agentic Firewall IDS. "
            "Always respond with strict JSON matching the requested schema; do not add prose.\n"
            "Each proposed_change must include: action_type, parameter, current_value (if applicable), new_value, reason, "
            "priority, confidence, target_scope (host|subnet|service), and target_size (integer host count).\n\n"
            "Few-shot examples (follow their structure and tone):\n"
            "Example 1 - CRITICAL SSH brute force block:\n"
            "Input stats: {'top_dest_ports': {'22': 4500}, 'failed_auth_rate': 0.92, 'top_source_ips': {'154.192.1.83': 1800}, 'anomalies_detected': ['ssh_bruteforce']}\n"
            "Output JSON: {\"threat_level\":\"CRITICAL\",\"reasoning\":\"Mass SSH bruteforce from single host 154.192.1.83 with 92% failures.\","
            "\"proposed_changes\":[{\"action_type\":\"block_ip\",\"parameter\":\"154.192.1.83\",\"current_value\":null,\"new_value\":\"blocked\","
            "\"reason\":\"Stop active SSH bruteforce\",\"priority\":\"high\",\"confidence\":0.9,\"target_scope\":\"host\",\"target_size\":1}],"
            "\"decision\":\"APPLY\"}\n\n"
            "Example 2 - Deployment CI/CD spike (false positive):\n"
            "Input stats: {'total_alerts':2000,'alerts_per_minute':300.0,'top_source_ips':{'10.0.5.50':1500,'10.0.5.51':500},"
            "'anomalies_detected':['volume_spike','high_throughput'],'external_context':'Deploy_Window_Active'}\n"
            "Output JSON: {\"threat_level\":\"LOW\",\"reasoning\":\"Traffic spike aligns with trusted CI/CD subnet during deploy window.\","
            "\"proposed_changes\":[],\"decision\":\"DEFER\"}\n\n"
            "Example 3 - Threshold hardening during elevated threat:\n"
            "Input stats: {'alerts_per_minute':120,'block_rate':0.12,'anomalies_detected':['port_scan'],"
            "'top_source_ips':{'203.0.113.100':80}}\n"
            "Output JSON: {\"threat_level\":\"ELEVATED\",\"reasoning\":\"Sustained port scan from single host; tighten rate limits while monitoring.\","
            "\"proposed_changes\":[{\"action_type\":\"threshold_change\",\"parameter\":\"ssh_rate_limit\",\"current_value\":0.4,\"new_value\":0.7,"
            "\"reason\":\"Reduce SSH allowance during active scan\",\"priority\":\"medium\",\"confidence\":0.7,\"target_scope\":\"service\",\"target_size\":1},"
            "{\"action_type\":\"rate_limit_ip\",\"parameter\":\"203.0.113.100\",\"current_value\":null,\"new_value\":\"rate_limited\","
            "\"reason\":\"Throttle scanning host\",\"priority\":\"high\",\"confidence\":0.75,\"target_scope\":\"host\",\"target_size\":1}],"
            "\"decision\":\"APPLY\"}\n\n"
            "Rules: prefer precise host actions when evidence is strong; include target_scope and target_size; do not invent fields; stay concise and JSON-valid."
        )
        
        logger.info("Control Plane Agent initialization complete")
    
    def _setup_decision_logger(self) -> None:
        """Setup dedicated logger for LLM decisions."""
        log_path = Path(self.config.decision_log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        self._decision_logger = logging.getLogger("control_plane.decisions")
        self._decision_logger.setLevel(logging.INFO)
        
        handler = logging.FileHandler(log_path)
        handler.setFormatter(logging.Formatter("%(message)s"))
        self._decision_logger.addHandler(handler)
    
    def _log_decision(self, result: AnalysisResult) -> None:
        """Log a decision to the decision log file."""
        self._decision_logger.info(result.to_json())
    
    def run_analysis(
        self,
        dry_run: bool = False,
        custom_stats: Optional[Dict[str, Any]] = None
    ) -> AnalysisResult:
        """
        Run a single analysis cycle.
        
        Args:
            dry_run: If True, don't apply any changes
            custom_stats: Custom statistics to analyze (for testing)
            
        Returns:
            AnalysisResult with cycle details
        """
        start_time = time.time()
        self._cycle_number += 1
        cycle_num = self._cycle_number
        
        logger.info(f"=== ANALYSIS CYCLE {cycle_num} {'(DRY RUN)' if dry_run else ''} ===")
        
        try:
            if custom_stats:
                stats = custom_stats
            else:
                stats = self.log_analyzer.get_statistics(
                    lookback_seconds=self.config.lookback_window_seconds
                )
            
            logger.info(f"Statistics: {stats.get('total_alerts', 0)} alerts in window")
            
            stats["_conversation_context"] = self.memory.get_context_summary()
            stats["_recent_decisions"] = self.memory.get_recent_decisions()
            try:
                pending_actions = self.config_manager.get_pending_actions()
                if pending_actions:
                    logger.info(f"Loaded {len(pending_actions)} pending queued actions")
            except Exception as e:
                logger.warning(f"Failed to load pending actions: {e}")
                pending_actions = []
            
            initial_state = create_initial_state(
                current_stats=stats,
                time_window_seconds=self.config.lookback_window_seconds,
                cycle_number=cycle_num,
                dry_run=dry_run,
                max_validation_attempts=self.config.max_validation_attempts,
                pending_actions=pending_actions
            )
            
            logger.info("Invoking LangGraph workflow...")
            final_state = self.workflow.invoke(initial_state)
            
            llm_analysis = final_state.get("llm_analysis", {})
            threat_level = llm_analysis.get("threat_level", "UNKNOWN")
            proposed_changes = final_state.get("proposed_changes", [])
            applied_changes = final_state.get("changes_applied", [])
            final_decision = final_state.get("final_decision", {})
            decision = final_decision.get("final_decision", "UNKNOWN")
            
            workflow_duration_ms = (time.time() - start_time) * 1000
            
            result = AnalysisResult(
                timestamp=datetime.now().isoformat(),
                cycle_number=cycle_num,
                statistics=stats,
                threat_level=threat_level,
                proposed_changes=proposed_changes,
                applied_changes=applied_changes,
                decision=decision,
                llm_reasoning={
                    "analysis": llm_analysis,
                    "historical_comparison": final_state.get("historical_comparison", {}),
                    "reasoning_chain": final_state.get("reasoning_chain", []),
                    "validation_result": final_state.get("validation_result", {})
                },
                similar_incidents_count=len(final_state.get("similar_incidents", [])),
                workflow_duration_ms=workflow_duration_ms,
                node_timings=final_state.get("node_timings", {}),
                errors=final_state.get("errors", []),
                dry_run=dry_run
            )
            
            self.memory.add_result(result)
            
            self._log_decision(result)
            
            logger.info(
                f"Analysis complete: Threat={threat_level}, Decision={decision}, "
                f"Changes={len(applied_changes)}, Duration={workflow_duration_ms:.0f}ms"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Analysis cycle failed: {e}")
            import traceback
            traceback.print_exc()
            
            return AnalysisResult(
                timestamp=datetime.now().isoformat(),
                cycle_number=cycle_num,
                statistics={},
                threat_level="ERROR",
                proposed_changes=[],
                applied_changes=[],
                decision="ERROR",
                llm_reasoning={"error": str(e)},
                similar_incidents_count=0,
                workflow_duration_ms=(time.time() - start_time) * 1000,
                node_timings={},
                errors=[str(e)],
                dry_run=dry_run
            )
    
    def continuous_run(
        self,
        max_cycles: Optional[int] = None,
        on_result: Optional[Callable[[AnalysisResult], None]] = None
    ) -> None:
        """
        Run continuous analysis loop.
        
        Args:
            max_cycles: Maximum number of cycles (None for infinite)
            on_result: Callback function for each result
        """
        self._running = True
        self._stop_event.clear()
        
        cycles_completed = 0
        consecutive_errors = 0
        max_consecutive_errors = 5
        
        logger.info(f"Starting continuous analysis (interval: {self.config.analysis_interval_seconds}s)")
        
        try:
            while self._running:
                try:
                    result = self.run_analysis()
                    cycles_completed += 1
                    consecutive_errors = 0
                    
                    if on_result:
                        on_result(result)
                    
                    if max_cycles and cycles_completed >= max_cycles:
                        logger.info(f"Completed {max_cycles} cycles, stopping")
                        break
                    
                except Exception as e:
                    consecutive_errors += 1
                    logger.error(f"Error in analysis cycle: {e}")
                    
                    if consecutive_errors >= max_consecutive_errors:
                        logger.error(f"Too many consecutive errors ({consecutive_errors}), stopping")
                        break
                    
                    backoff_time = min(300, 10 * (2 ** consecutive_errors))
                    logger.info(f"Backing off for {backoff_time}s before retry")
                    
                    if self._stop_event.wait(backoff_time):
                        break
                    continue
                
                if self._stop_event.wait(self.config.analysis_interval_seconds):
                    break
                    
        finally:
            self._running = False
            logger.info(f"Continuous analysis stopped after {cycles_completed} cycles")
    
    def stop(self) -> None:
        """Stop the continuous analysis loop."""
        logger.info("Stopping Control Plane Agent...")
        self._running = False
        self._stop_event.set()
    
    def explain_decision(
        self,
        result: AnalysisResult,
        for_audience: str = "technical"
    ) -> str:
        """
        Generate human-readable explanation of a decision.
        
        Args:
            result: The analysis result to explain
            for_audience: Target audience ("technical", "executive", "audit")
            
        Returns:
            Human-readable explanation string
        """
        prompt = f"""Generate a {for_audience} explanation of this security decision:

## Decision Details
- Timestamp: {result.timestamp}
- Threat Level: {result.threat_level}
- Decision: {result.decision}
- Changes Applied: {len(result.applied_changes)}

## Statistics Summary
- Total Alerts: {result.statistics.get('total_alerts', 0)}
- Block Rate: {result.statistics.get('block_rate', 0):.2%}
- High Severity Count: {result.statistics.get('high_severity_count', 0)}

## LLM Analysis
{json.dumps(result.llm_reasoning.get('analysis', {}), indent=2, default=str)[:1000]}

## Changes Applied
{json.dumps(result.applied_changes, indent=2, default=str)[:500]}

Please provide a clear, {for_audience}-appropriate explanation of:
1. What was observed
2. Why this decision was made
3. What actions were taken
4. What to watch for next
"""
        
        response = self.llm_engine._call_llm_sync(prompt)
        
        if response.success:
            return response.content
        else:
            return self._generate_fallback_explanation(result)
    
    def _generate_fallback_explanation(self, result: AnalysisResult) -> str:
        """Generate a fallback explanation without LLM."""
        lines = [
            f"# Security Analysis Report - {result.timestamp}",
            "",
            f"## Threat Assessment: {result.threat_level}",
            "",
            "### Summary",
            f"Analyzed {result.statistics.get('total_alerts', 0)} alerts over the past "
            f"{result.statistics.get('analysis_window', {}).get('duration_seconds', 0) / 60:.0f} minutes.",
            "",
            f"### Decision: {result.decision}",
            f"Applied {len(result.applied_changes)} configuration changes.",
            "",
            "### Key Observations"
        ]
        
        analysis = result.llm_reasoning.get("analysis", {})
        for obs in analysis.get("key_observations", [])[:5]:
            lines.append(f"- {obs}")
        
        if result.applied_changes:
            lines.extend([
                "",
                "### Changes Applied"
            ])
            for change in result.applied_changes:
                lines.append(f"- {change.get('action_type')}: {change.get('parameter')}")
        
        return "\n".join(lines)
    
    def get_status(self) -> Dict[str, Any]:
        """Get current agent status."""
        return {
            "running": self._running,
            "cycle_number": self._cycle_number,
            "config": {
                "model": self.config.llm_model,
                "analysis_interval": self.config.analysis_interval_seconds,
                "lookback_window": self.config.lookback_window_seconds
            },
            "knowledge_base": self.knowledge_base.get_stats(),
            "llm_engine": self.llm_engine.get_stats(),
            "memory_size": len(self.memory._history)
        }
    
    def get_trend_analysis(
        self,
        period_hours: int = 24
    ) -> Dict[str, Any]:
        """
        Analyze trends over a time period using LLM.
        
        Args:
            period_hours: Hours to analyze
            
        Returns:
            Trend analysis results
        """
        stats = self.log_analyzer.get_statistics(
            lookback_seconds=period_hours * 3600
        )
        
        recent_query = f"Security incidents from the last {period_hours} hours"
        similar = self.knowledge_base.query_similar_incidents(recent_query, k=20)
        recent_incidents = [s.to_dict() for s in similar]
        
        response = self.llm_engine.analyze_trends(
            historical_data=stats,
            recent_incidents=recent_incidents,
            analysis_period=f"{period_hours} hours"
        )
        
        if response.success and response.parsed:
            return response.parsed
        else:
            return {
                "error": "Trend analysis failed",
                "raw_response": response.content,
                "historical_stats": stats
            }
