"""LangGraph workflow implementation for the Control Plane agent."""

import json
import logging
from datetime import datetime
from typing import Dict, List, Any, Optional, TypedDict, Annotated, Literal
from dataclasses import dataclass, field, asdict
import operator
from uuid import uuid4

import time
import ipaddress
from collections import defaultdict

from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages

logger = logging.getLogger(__name__)


class PerformanceMonitor:
    """Lightweight performance tracker for workflow cycles."""

    def __init__(self):
        self.cycle_times = []
        self.validation_results = defaultdict(int)
        self.token_usage = []
        self.filtered_ips = defaultdict(int)

    def record_cycle(self, cycle_data):
        self.cycle_times.append(cycle_data["duration"])
        self.validation_results[cycle_data["decision"]] += 1
        self.token_usage.append(cycle_data.get("tokens_used", 0))

    def record_filtered_ip(self, ip):
        self.filtered_ips[ip] += 1

    def get_stats(self):
        if not self.cycle_times:
            return "No data yet"
        return {
            "avg_cycle_time": sum(self.cycle_times) / len(self.cycle_times),
            "min_cycle_time": min(self.cycle_times),
            "max_cycle_time": max(self.cycle_times),
            "validation_success_rate": self.validation_results["ACCEPT"] / sum(self.validation_results.values()) if sum(self.validation_results.values()) else 0.0,
            "avg_tokens_per_cycle": sum(self.token_usage) / len(self.token_usage) if self.token_usage else 0.0,
            "most_filtered_ips": dict(sorted(self.filtered_ips.items(), key=lambda x: x[1], reverse=True)[:5])
        }

    def print_report(self):
        stats = self.get_stats()
        print("\n" + "=" * 60)
        print("AGENT PERFORMANCE REPORT")
        print("=" * 60)
        if stats == "No data yet":
            print(stats)
            print("=" * 60 + "\n")
            return
        print(f"Average Cycle Time: {stats['avg_cycle_time']:.2f}s")
        print(f"Fastest Cycle: {stats['min_cycle_time']:.2f}s")
        print(f"Slowest Cycle: {stats['max_cycle_time']:.2f}s")
        print(f"Validation Success Rate: {stats['validation_success_rate'] * 100:.1f}%")
        print(f"Average Tokens/Cycle: {stats['avg_tokens_per_cycle']:.0f}")
        print(f"\nMost Filtered IPs:")
        for ip, count in stats['most_filtered_ips'].items():
            print(f"  {ip}: {count} occurrences")
        print("=" * 60 + "\n")


class WorkflowState(TypedDict, total=False):
    """
    State schema for the Control Plane agent workflow.
    
    This state flows through all nodes and accumulates information
    as the workflow progresses.
    """
    current_stats: Dict[str, Any]
    time_window_seconds: int
    cycle_number: int
    dry_run: bool
    
    similar_incidents: List[Dict[str, Any]]
    llm_analysis: Dict[str, Any]
    historical_comparison: Dict[str, Any]
    trend_analysis: Dict[str, Any]
    
    proposed_changes: List[Dict[str, Any]]
    pending_actions: List[Dict[str, Any]]
    pending_residuals: List[Dict[str, Any]]
    
    validation_result: Dict[str, Any]
    validation_passed: bool
    validation_attempts: int
    max_validation_attempts: int
    
    final_decision: Dict[str, Any]
    decision_approved: bool
    
    execution_result: Dict[str, Any]
    changes_applied: List[Dict[str, Any]]
    
    workflow_start_time: str
    workflow_end_time: str
    node_timings: Dict[str, float]
    errors: List[str]
    
    reasoning_chain: List[Dict[str, Any]]


@dataclass
class AnalysisContext:
    """Context passed between workflow nodes."""
    knowledge_base: Any  # KnowledgeBase instance
    llm_engine: Any  # LLMEngine instance
    config: Dict[str, Any]
    log_analyzer: Any  # LogAnalyzer instance
    config_manager: Any  # ConfigManager instance (for applying changes)


class WorkflowNodes:
    """Contains all node implementations for the Control Plane workflow."""
    
    def __init__(self, context: AnalysisContext):
        """Initialize workflow nodes with required context."""
        self.context = context
        self.kb = context.knowledge_base
        self.llm = context.llm_engine
        self.config = context.config

        self.monitor = PerformanceMonitor()

        self.IGNORED_IPS = {
            "169.254.169.254",
            "169.254.169.253",
            "fd00:ec2::254",
            "127.0.0.1",
            "::1",
            "0.0.0.0",
        }
        self.IGNORED_IP_RANGES = []  # Add CIDRs if needed
        self.MAX_DELTA = self.config.get("safety", {}).get("max_threshold_change", 0.5)
        self.live_state_cache: Dict[str, Any] = {}

    def normalize_llm_response(self, response):
        if isinstance(response, list):
            if len(response) > 0:
                return response[0]
            else:
                return {
                    "decision": "DEFER",
                    "reasoning": "LLM returned empty response",
                    "confidence": 0.0,
                    "proposed_changes": {}
                }
        if isinstance(response, dict):
            return response
        return {
            "decision": "DEFER",
            "reasoning": f"LLM returned unexpected type: {type(response)}",
            "confidence": 0.0,
            "proposed_changes": {}
        }

    def is_whitelisted_ip(self, ip_address):
        if ip_address in self.IGNORED_IPS:
            return True
        return False

    def validate_delta(self, parameter_name, current_value, new_value, max_delta=None):
        """
        Validate a threshold delta with optional override for max_delta.
        """
        max_allowed = self.MAX_DELTA if max_delta is None else max_delta
        if current_value is None or new_value is None:
            return {
                "valid": False,
                "error": f"{parameter_name}: missing current or new value"
            }
        try:
            delta = abs(float(new_value) - float(current_value))
        except (TypeError, ValueError):
            return {
                "valid": False,
                "error": f"{parameter_name}: non-numeric values provided"
            }
        if delta > max_allowed:
            return {
                "valid": False,
                "error": (
                    f"{parameter_name}: Delta {delta:.3f} exceeds maximum {max_allowed}. "
                    f"Current: {current_value}, Proposed: {new_value}. "
                    f"Maximum allowed change: {current_value - max_allowed} to {current_value + max_allowed}"
                )
            }
        return {"valid": True, "error": None}

    def validate_proposed_changes(self, proposed_changes):
        errors = []
        for adjustment in proposed_changes.get("threshold_adjustments", []):
            param = adjustment.get("parameter")
            current = adjustment.get("current_value")
            new = adjustment.get("new_value")
            if None in (param, current, new):
                errors.append(f"Missing required fields in adjustment: {adjustment}")
                continue
            validation = self.validate_delta(param, current, new)
            if not validation["valid"]:
                errors.append(validation["error"])
                break
        if errors:
            return {"valid": False, "errors": errors, "message": "Validation failed - see errors"}
        return {"valid": True, "errors": [], "message": "All validations passed"}

    def validate_llm_output_format(self, response):
        errors = []
        if isinstance(response, list):
            errors.append("Response is a list - should be a single object")
            if len(response) > 0:
                response = response[0]
            else:
                return {"valid": False, "errors": ["Response is an empty list"], "sanitized_response": None}
        required_fields = ["decision", "proposed_changes", "reasoning", "confidence"]
        for field in required_fields:
            if field not in response:
                errors.append(f"Missing required field: {field}")
        valid_decisions = ["ACCEPT", "REJECT", "DEFER"]
        decision = response.get("decision", "")
        if decision not in valid_decisions:
            errors.append(f"Invalid decision '{decision}' - must be one of {valid_decisions}")
        confidence = response.get("confidence", -1)
        if not (0.0 <= confidence <= 1.0):
            errors.append(f"Confidence {confidence} out of range [0.0, 1.0]")
        for adj in response.get("proposed_changes", {}).get("threshold_adjustments", []):
            delta = adj.get("delta", 0)
            if abs(delta) > self.MAX_DELTA:
                errors.append(f"Delta {delta} exceeds limit {self.MAX_DELTA} for {adj.get('parameter')}")
        return {"valid": len(errors) == 0, "errors": errors, "sanitized_response": response}

    def _extract_json_from_text(self, text: str) -> Optional[Dict[str, Any]]:
        try:
            return self.llm._extract_json(text)
        except Exception as e:
            logger.debug(f"JSON extraction failed: {e}")
            return None

    def parse_llm_response(
        self,
        response,
        required_fields: Optional[List[str]] = None,
        fallback: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Normalize LLM responses:
        - Prefer parsed payload
        - Fall back to JSON extraction from raw content (handles markdown code blocks)
        - Coerce list responses to first element
        - Attach validation_errors when required fields are missing
        """
        if response is None:
            return fallback or {"error": "Empty LLM response"}

        parsed = getattr(response, "parsed", None)
        if not parsed and getattr(response, "content", None):
            parsed = self._extract_json_from_text(response.content)

        if isinstance(parsed, list):
            parsed = parsed[0] if parsed else {}

        if parsed is None:
            parsed = {}

        if not isinstance(parsed, dict):
            parsed = {
                "error": f"Unexpected LLM response type: {type(parsed)}",
                "raw_response": getattr(response, "content", "")
            }

        if fallback:
            for k, v in fallback.items():
                parsed.setdefault(k, v)

        if required_fields:
            missing = [f for f in required_fields if parsed.get(f) is None]
            if missing:
                parsed.setdefault("validation_errors", []).append(
                    f"Missing required fields: {', '.join(missing)}"
                )
        return parsed

    def _map_change_for_config_manager(self, change: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Translate a proposed change into ConfigManager parameters.
        Returns None if the action type is not supported by ConfigManager.
        """
        action_type = change.get("action_type")
        parameter = change.get("parameter")
        new_value = change.get("new_value")

        if action_type == "threshold_change":
            return {"threshold_name": parameter, "new_value": new_value}

        if action_type == "block_ip":
            return {
                "ip": parameter,
                "duration": change.get("duration", "permanent")
            }

        if action_type == "unblock_ip":
            return {"ip": parameter}

        if action_type == "rate_limit_ip":
            return {
                "ip": parameter,
                "limit": change.get("limit", new_value if isinstance(new_value, (int, float)) else 100),
                "window": change.get("window", 60)
            }

        if action_type == "remove_rate_limit":
            return {"ip": parameter}

        if action_type in ["increase_monitoring", "decrease_monitoring"]:
            return {
                "target": parameter or "global",
                "level": new_value or change.get("level", "medium")
            }

        return None

    # --- Data sanitization & progressive execution helpers -----------------

    def _load_live_thresholds(self) -> Dict[str, Any]:
        """
        Pull current threshold values from the live system once per cycle.
        """
        if "thresholds" not in self.live_state_cache:
            try:
                cm = getattr(self.context, "config_manager", None)
                self.live_state_cache["thresholds"] = cm.get_current_thresholds() if cm else {}
            except Exception as e:
                logger.warning(f"Failed to load live thresholds: {e}")
                self.live_state_cache["thresholds"] = {}
        return self.live_state_cache.get("thresholds", {})

    def _sanitize_change_values(self, change: Dict[str, Any], state: WorkflowState) -> Dict[str, Any]:
        """
        Ensure required numeric fields are present before math operations.
        Missing values are backfilled from live system state when possible.
        """
        sanitized = dict(change)
        action_type = sanitized.get("action_type")

        if action_type == "threshold_change":
            thresholds = self._load_live_thresholds()
            parameter = sanitized.get("parameter")

            if sanitized.get("current_value") is None and thresholds:
                sanitized["current_value"] = thresholds.get(parameter)
            if sanitized.get("new_value") is None and thresholds:
                sanitized["new_value"] = thresholds.get(parameter)

            if sanitized.get("current_value") is None:
                warning = f"Missing current_value for {parameter}; using 0.0 fallback"
                sanitized["current_value"] = 0.0
                state["errors"] = state.get("errors", []) + [warning]
                logger.warning(warning)

            if sanitized.get("new_value") is None:
                warning = f"Missing new_value for {parameter}; defaulting to current_value"
                sanitized["new_value"] = sanitized.get("current_value", 0.0)
                state["errors"] = state.get("errors", []) + [warning]
                logger.warning(warning)

        return sanitized

    def _safe_float(self, value: Any) -> Optional[float]:
        """Best-effort float conversion."""
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _cap_and_queue_threshold_change(
        self,
        change: Dict[str, Any],
        threat_level: str,
        max_delta: float,
        pending_residuals: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Apply cap-and-queue: cap immediate delta to max_delta and enqueue residual.
        Returns the immediate (capped) change; appends residual to pending_residuals.
        """
        parameter = change.get("parameter")
        current_val = self._safe_float(change.get("current_value"))
        target_val = self._safe_float(change.get("new_value"))

        if current_val is None or target_val is None:
            warning = f"Unable to coerce numeric values for {parameter}; skipping cap logic"
            logger.warning(warning)
            change.setdefault("notes", []).append(warning)
            return change

        delta = target_val - current_val
        if abs(delta) <= max_delta:
            return change

        capped_value = current_val + max_delta * (1 if delta > 0 else -1)

        capped_change = {**change}
        capped_change["current_value"] = current_val
        capped_change["new_value"] = capped_value
        capped_change["cap_applied"] = True
        capped_change["cap_limit"] = max_delta
        capped_change["original_target"] = target_val
        capped_change.setdefault("notes", []).append(
            f"Delta {delta:.3f} exceeds {max_delta}; capped to {capped_value:.3f}"
        )

        residual_change = {**change}
        residual_change["current_value"] = capped_value
        residual_change["new_value"] = target_val
        residual_change["original_target"] = target_val
        residual_change["cap_applied"] = False
        residual_change["origin"] = "residual_queue"
        residual_change["pending_id"] = residual_change.get("pending_id") or f"pending_{change.get('change_id', uuid4().hex)}"
        residual_change["queued_at"] = datetime.now().isoformat()
        residual_change["source_change_id"] = change.get("change_id")
        residual_change["pending_reason"] = (
            f"Residual after cap at {max_delta} from target {target_val}"
        )

        capped_change["residual_pending_id"] = residual_change["pending_id"]
        pending_residuals.append(residual_change)
        return capped_change
    def analyze_node(self, state: WorkflowState) -> WorkflowState:
        """
        Node 1: Analyze current statistics.
        
        Takes current stats and performs initial analysis to identify
        patterns and potential issues.
        """
        start_time = time.time()
        logger.info("=== ANALYZE NODE ===")
        try:
            stats = state.get("current_stats", {})
            time_window = state.get("time_window_seconds", 3600)
            if not stats:
                logger.warning("No statistics provided for analysis")
                state["errors"] = state.get("errors", []) + ["No statistics provided"]
                return state
            if "alerts" in stats:
                filtered_alerts = [a for a in stats["alerts"] if not self.is_whitelisted_ip(a.get("source_ip", ""))]
                filtered_count = len(stats["alerts"]) - len(filtered_alerts)
                if filtered_count > 0:
                    logger.info(f"Filtered {filtered_count} alerts from whitelisted IPs")
                    for a in stats["alerts"]:
                        if self.is_whitelisted_ip(a.get("source_ip", "")):
                            self.monitor.record_filtered_ip(a.get("source_ip", ""))
                stats["alerts"] = filtered_alerts
            analysis_response = self.llm.analyze_statistics(stats, time_window)
            llm_analysis = self.parse_llm_response(
                analysis_response,
                required_fields=["threat_level"],
                fallback={
                    "pattern_summary": "",
                    "recommended_actions": []
                }
            )
            if not llm_analysis.get("pattern_summary") and getattr(analysis_response, "content", None):
                llm_analysis["pattern_summary"] = analysis_response.content[:500]
            if not llm_analysis.get("threat_level"):
                llm_analysis["threat_level"] = "UNKNOWN"
            llm_analysis.setdefault("recommended_actions", [])
            if getattr(analysis_response, "error", None):
                state["errors"] = state.get("errors", []) + [f"Analysis error: {analysis_response.error}"]
            logger.info(f"Analysis complete. Threat level: {llm_analysis.get('threat_level', 'UNKNOWN')}")
            state["llm_analysis"] = llm_analysis
            reasoning_chain = state.get("reasoning_chain", [])
            reasoning_chain.append({
                "node": "analyze",
                "timestamp": datetime.now().isoformat(),
                "input": f"Statistics with {stats.get('total_flows', 0)} flows",
                "output": f"Threat level: {llm_analysis.get('threat_level', 'UNKNOWN')}",
                "details": llm_analysis.get("pattern_summary", "")
            })
            state["reasoning_chain"] = reasoning_chain
        except Exception as e:
            logger.error(f"Error in analyze_node: {e}")
            state["errors"] = state.get("errors", []) + [str(e)]
        node_timings = state.get("node_timings", {})
        node_timings["analyze"] = time.time() - start_time
        state["node_timings"] = node_timings
        return state
    
    def retrieve_context_node(self, state: WorkflowState) -> WorkflowState:
        """
        Node 2: Retrieve historical context using RAG.
        
        Queries the knowledge base for similar past incidents
        to inform decision making.
        """
        import time
        start_time = time.time()
        
        logger.info("=== RETRIEVE CONTEXT NODE ===")
        
        try:
            llm_analysis = state.get("llm_analysis", {})
            stats = state.get("current_stats", {})
            
            situation_parts = []
            if llm_analysis.get("pattern_summary"):
                situation_parts.append(llm_analysis["pattern_summary"])
            if llm_analysis.get("threat_level"):
                situation_parts.append(f"Threat level: {llm_analysis['threat_level']}")
            if llm_analysis.get("anomalies_detected"):
                # Fix: handle anomalies_detected as list of dicts or strings
                anomalies = llm_analysis["anomalies_detected"]
                if anomalies and isinstance(anomalies[0], dict):
                    anomalies_str = ', '.join([str(a.get('description', a)) for a in anomalies[:3]])
                else:
                    anomalies_str = ', '.join([str(a) for a in anomalies[:3]])
                situation_parts.append(f"Anomalies: {anomalies_str}")
            
            if stats.get("block_rate"):
                situation_parts.append(f"Block rate: {stats['block_rate']:.2%}")
            
            situation_description = ". ".join(situation_parts) if situation_parts else "Normal traffic patterns"
            
            rag_config = self.config.get("rag", {})
            k = rag_config.get("max_similar_incidents", 5)
            min_similarity = rag_config.get("similarity_threshold", 0.5)
            
            similar_incidents = self.kb.query_similar_incidents(
                situation_description,
                k=k,
                min_similarity=min_similarity
            )
            
            incidents_data = [inc.to_dict() for inc in similar_incidents]
            
            logger.info(f"Found {len(incidents_data)} similar past incidents")
            
            state["similar_incidents"] = incidents_data
            
            if incidents_data:
                comparison_response = self.llm.compare_with_history(
                    situation_description,
                    incidents_data
                )
                comparison = self.parse_llm_response(
                    comparison_response,
                    required_fields=["pattern_classification"],
                    fallback={"pattern_classification": "UNKNOWN"}
                )
                if getattr(comparison_response, "content", None) and "raw_response" not in comparison:
                    comparison["raw_response"] = comparison_response.content
                state["historical_comparison"] = comparison
            else:
                state["historical_comparison"] = {
                    "pattern_classification": "NOVEL_PATTERN",
                    "message": "No similar historical incidents found"
                }
            
            reasoning_chain = state.get("reasoning_chain", [])
            reasoning_chain.append({
                "node": "retrieve_context",
                "timestamp": datetime.now().isoformat(),
                "input": situation_description[:100],
                "output": f"Found {len(incidents_data)} similar incidents",
                "details": state.get("historical_comparison", {}).get("pattern_classification", "")
            })
            state["reasoning_chain"] = reasoning_chain
            
        except Exception as e:
            logger.error(f"Error in retrieve_context_node: {e}")
            state["errors"] = state.get("errors", []) + [str(e)]
            state["similar_incidents"] = []
            state["historical_comparison"] = {}
        
        node_timings = state.get("node_timings", {})
        node_timings["retrieve_context"] = time.time() - start_time
        state["node_timings"] = node_timings
        
        return state
    
    def reasoning_node(self, state: WorkflowState) -> WorkflowState:
        """
        Node 3: Reasoning and change proposal.
        
        Uses LLM to analyze all gathered information and propose
        specific configuration changes.
        """
        import time
        start_time = time.time()
        
        logger.info("=== REASONING NODE ===")
        
        try:
            llm_analysis = state.get("llm_analysis", {})
            historical_comparison = state.get("historical_comparison", {})
            similar_incidents = state.get("similar_incidents", [])
            
            recommended_actions = llm_analysis.get("recommended_actions", []) or []
            
            proposed_changes = []
            filtered_actions = []
            for action in recommended_actions:
                if action.get("action_type") == "no_action":
                    filtered_actions.append({**action, "filter_reason": "explicit no_action"})
                    continue
                change = {
                    "change_id": f"chg_{datetime.now().strftime('%Y%m%d%H%M%S')}_{len(proposed_changes)}",
                    "action_type": action.get("action_type"),
                    "parameter": action.get("parameter"),
                    "current_value": action.get("current_value"),
                    "new_value": action.get("recommended_value"),
                    "reason": action.get("reason"),
                    "priority": action.get("priority", "medium"),
                    "confidence": action.get("confidence", 0.5),
                    "source": "llm_analysis"
                }
                if historical_comparison.get("recommended_approach"):
                    change["historical_basis"] = historical_comparison["recommended_approach"].get("based_on_incident")
                proposed_changes.append(change)
            threat_level = llm_analysis.get("threat_level", "NORMAL")
            if not proposed_changes and threat_level in ["HIGH", "CRITICAL"]:
                proposed_changes.append({
                    "change_id": f"chg_{datetime.now().strftime('%Y%m%d%H%M%S')}_auto",
                    "action_type": "increase_monitoring",
                    "parameter": "monitoring_level",
                    "current_value": "normal",
                    "new_value": "enhanced",
                    "reason": f"Automatic escalation due to {threat_level} threat level",
                    "priority": "high",
                    "confidence": 0.7,
                    "source": "auto_escalation"
                })
            logger.info(f"Proposed {len(proposed_changes)} configuration changes")
            state["proposed_changes"] = proposed_changes
            if filtered_actions:
                state["filtered_actions"] = filtered_actions
            
            if proposed_changes:
                decision_summary = f"{len(proposed_changes)} changes proposed based on {threat_level} threat level"
                
                reasoning_response = self.llm.generate_reasoning(
                    decision_summary=decision_summary,
                    analysis_results=llm_analysis,
                    historical_comparison=historical_comparison,
                    proposed_changes=proposed_changes
                )
                
                if reasoning_response:
                    detailed = self.parse_llm_response(
                        reasoning_response,
                        required_fields=["confidence_score"],
                        fallback={}
                    )
                    confidence = detailed.get("confidence_score", 5)
                    state["llm_analysis"]["detailed_reasoning"] = detailed
                    state["llm_analysis"]["confidence_score"] = confidence
            
            reasoning_chain = state.get("reasoning_chain", [])
            reasoning_chain.append({
                "node": "reasoning",
                "timestamp": datetime.now().isoformat(),
                "input": f"Threat level {threat_level}, {len(similar_incidents)} historical incidents",
                "output": f"Proposed {len(proposed_changes)} changes",
                "details": json.dumps([c.get("action_type") for c in proposed_changes])
            })
            state["reasoning_chain"] = reasoning_chain
            
        except Exception as e:
            logger.error(f"Error in reasoning_node: {e}")
            state["errors"] = state.get("errors", []) + [str(e)]
            state["proposed_changes"] = []
        
        node_timings = state.get("node_timings", {})
        node_timings["reasoning"] = time.time() - start_time
        state["node_timings"] = node_timings
        
        return state
    
    def validation_node(self, state: WorkflowState) -> WorkflowState:
        """
        Node 4: Safety validation of proposed changes.
        
        Checks each proposed change for safety using LLM validation
        and constraint checking.
        """
        import time
        start_time = time.time()
        
        logger.info("=== VALIDATION NODE ===")
        self.live_state_cache.clear()
        
        try:
            proposed_changes = state.get("proposed_changes", []) or []
            pending_queue = state.get("pending_actions", []) or []

            # Ensure pending items carry identifiers
            for item in pending_queue:
                item.setdefault("origin", "pending_queue")
                item.setdefault("pending_id", f"pending_{item.get('change_id', uuid4().hex)}")

            combined_changes = pending_queue + proposed_changes
            validation_attempts = state.get("validation_attempts", 0) + 1
            max_attempts = state.get("max_validation_attempts", 3)
            state["validation_attempts"] = validation_attempts
            if not combined_changes:
                logger.info("No changes to validate")
                state["validation_result"] = {
                    "validation_result": "APPROVED",
                    "message": "No changes proposed",
                    "safety_score": 1.0
                }
                state["validation_passed"] = True
                return state
            current_state = {
                "current_stats": state.get("current_stats", {}),
                "threat_level": state.get("llm_analysis", {}).get("threat_level", "UNKNOWN"),
                "active_changes_count": len(combined_changes)
            }
            current_stats = current_state.get("current_stats", {})
            all_validations = []
            all_passed = True
            pending_residuals: List[Dict[str, Any]] = []
            validated_changes: List[Dict[str, Any]] = []

            def _coerce_validation(change_dict, validation):
                """
                Normalize inconsistent validator outputs and allow safe host-level containment
                during clear single-source attacks.
                """
                raw = validation.get("raw_response", "") or ""
                reasons = validation.get("rejection_reasons", []) or []
                # If validator said NEEDS_MODIFICATION but raw_response indicates APPROVED and reasons are vague
                if validation.get("validation_result") == "NEEDS_MODIFICATION":
                    if ("validation_result: APPROVED" in raw) and (not reasons or all("validation process failed" in r.lower() for r in reasons)):
                        validation["validation_result"] = "APPROVED"
                # Auto-approve host-only containment when a single source dominates traffic
                if change_dict.get("target_scope") == "host":
                    alerts_per_min = current_stats.get("alerts_per_minute", 0)
                    top_ips = current_stats.get("top_source_ips", {}) or {}
                    total_alerts = current_stats.get("total_alerts", 0)
                    dominant = max(top_ips.values()) if top_ips else 0
                    dominance_ratio = (dominant / total_alerts) if total_alerts else 0
                    if alerts_per_min >= 200 and dominance_ratio >= 0.9 and validation.get("validation_result") != "APPROVED":
                        validation["validation_result"] = "APPROVED"
                        validation.setdefault("notes", []).append(
                            "auto-override: host containment under high-volume single-source attack"
                        )
                return validation

            def _annotate_scope(change_dict):
                """Annotate change with target scope to avoid misclassifying single IPs as broad subnets."""
                if change_dict.get("action_type") in ["block_ip", "rate_limit_ip"]:
                    param = str(change_dict.get("parameter", ""))
                    try:
                        net = ipaddress.ip_network(param, strict=False)
                        change_dict["target_scope"] = "host" if net.num_addresses == 1 else f"subnet-/{net.prefixlen}"
                        change_dict["target_size"] = int(net.num_addresses)
                    except ValueError:
                        change_dict["target_scope"] = "unknown"
                return change_dict

            threat_level = current_state.get("threat_level", "NORMAL")
            for change in combined_changes:
                is_pending = change in pending_queue
                change = self._sanitize_change_values(change, state)
                change["origin"] = change.get("origin") or ("pending_queue" if is_pending else "new_proposal")
                change = _annotate_scope(change)
                # Whitelist metadata IP
                if change.get("action_type") in ["block_ip", "rate_limit_ip"]:
                    ip = change.get("parameter")
                    try:
                        network = ipaddress.ip_network(str(ip), strict=False)
                        change["target_scope"] = "host" if network.num_addresses == 1 else f"subnet-/{network.prefixlen}"
                        change["target_size"] = int(network.num_addresses)
                        if change["target_size"] > 1024:
                            all_passed = False
                            all_validations.append({
                                "change_id": change.get("change_id"),
                                "validation": {
                                    "validation_result": "REJECTED",
                                    "safety_score": 0.0,
                                    "rejection_reasons": [
                                        f"Subnet too broad: {change['target_size']} hosts affected; limit is 1024"
                                    ]
                                }
                            })
                            continue
                    except ValueError:
                        all_passed = False
                        all_validations.append({
                            "change_id": change.get("change_id"),
                            "validation": {
                                "validation_result": "REJECTED",
                                "safety_score": 0.0,
                                "rejection_reasons": [f"Invalid IP/CIDR format: {ip}"]
                            }
                        })
                        continue
                    if self.is_whitelisted_ip(ip):
                        logger.info(f"Skipping validation for whitelisted metadata IP: {ip}")
                        continue
                # Adaptive delta validation
                if change.get("action_type") == "threshold_change":
                    current_val = self._safe_float(change.get("current_value"))
                    target_val = self._safe_float(change.get("new_value"))
                    if current_val is None or target_val is None:
                        all_passed = False
                        all_validations.append({
                            "change_id": change.get("change_id"),
                            "validation": {
                                "validation_result": "REJECTED",
                                "safety_score": 0.0,
                                "rejection_reasons": [f"Missing numeric values for {change.get('parameter')}"]
                            }
                        })
                        continue
                    if str(threat_level).upper() in ["CRITICAL", "HIGH"]:
                        max_delta = 0.8
                    elif str(threat_level).upper() == "ELEVATED":
                        max_delta = 0.6
                    else:
                        max_delta = self.MAX_DELTA
                    change = self._cap_and_queue_threshold_change(
                        change, threat_level, max_delta, pending_residuals
                    )
                    # Refresh numeric values after potential cap
                    current_val = self._safe_float(change.get("current_value"))
                    target_val = self._safe_float(change.get("new_value"))
                    delta_check = self.validate_delta(
                        change.get("parameter"),
                        current_val,
                        target_val,
                        max_delta=max_delta
                    )
                    if not delta_check["valid"]:
                        all_passed = False
                        all_validations.append({
                            "change_id": change.get("change_id"),
                            "validation": {
                                "validation_result": "REJECTED",
                                "safety_score": 0.0,
                                "rejection_reasons": [delta_check["error"]]
                            }
                        })
                        continue
                validation_response = self.llm.validate_decision(
                    proposed_change=change,
                    current_state=current_state,
                    max_threshold_change=self.MAX_DELTA
                )
                validation = self.parse_llm_response(
                    validation_response,
                    required_fields=["validation_result"],
                    fallback={
                        "validation_result": "NEEDS_MODIFICATION",
                        "safety_score": 0.5,
                        "rejection_reasons": ["Validation process failed"]
                    }
                )
                if getattr(validation_response, "content", None) and "raw_response" not in validation:
                    validation["raw_response"] = validation_response.content
                validation = _coerce_validation(change, validation)
                all_validations.append({
                    "change_id": change.get("change_id"),
                    "validation": validation
                })
                validated_changes.append(change)
                result = validation.get("validation_result", "REJECTED")
                if result not in ["APPROVED"]:
                    all_passed = False
            avg_safety_score = sum(
                v["validation"].get("safety_score", 0.5) 
                for v in all_validations
            ) / len(all_validations) if all_validations else 1.0
            state["proposed_changes"] = validated_changes
            state["pending_actions"] = pending_queue
            state["pending_residuals"] = pending_residuals
            state["validation_result"] = {
                "validation_result": "APPROVED" if all_passed else "NEEDS_MODIFICATION",
                "safety_score": avg_safety_score,
                "individual_validations": all_validations,
                "attempt_number": validation_attempts
            }
            state["validation_passed"] = all_passed
            logger.info(f"Validation {'PASSED' if all_passed else 'NEEDS WORK'} (attempt {validation_attempts}/{max_attempts})")
            reasoning_chain = state.get("reasoning_chain", [])
            reasoning_chain.append({
                "node": "validation",
                "timestamp": datetime.now().isoformat(),
                "input": f"Validating {len(validated_changes)} changes",
                "output": f"Safety score: {avg_safety_score:.2f}, Passed: {all_passed}",
                "details": f"Attempt {validation_attempts}/{max_attempts}"
            })
            state["reasoning_chain"] = reasoning_chain
        except Exception as e:
            logger.error(f"Error in validation_node: {e}")
            state["errors"] = state.get("errors", []) + [str(e)]
            state["validation_result"] = {"validation_result": "REJECTED", "error": str(e)}
            state["validation_passed"] = False
        node_timings = state.get("node_timings", {})
        node_timings["validation"] = node_timings.get("validation", 0) + (time.time() - start_time)
        state["node_timings"] = node_timings
        return state
    
    def decision_node(self, state: WorkflowState) -> WorkflowState:
        """
        Node 5: Final decision making.
        
        Makes the final decision on whether to apply changes
        based on all gathered information and validation results.
        """
        import time
        start_time = time.time()
        
        logger.info("=== DECISION NODE ===")
        
        try:
            llm_analysis = state.get("llm_analysis", {})
            historical_comparison = state.get("historical_comparison", {})
            proposed_changes = state.get("proposed_changes", [])
            validation_result = state.get("validation_result", {})
            current_stats = state.get("current_stats", {}) or {}
            dry_run = state.get("dry_run", False)
            validations = validation_result.get("individual_validations", [])
            approved_ids = {
                v.get("change_id")
                for v in validations
                if v.get("validation", {}).get("validation_result") == "APPROVED"
            }
            approved_subset = [c for c in proposed_changes if c.get("change_id") in approved_ids] if approved_ids else []
            rejected_subset = [c for c in proposed_changes if c.get("change_id") not in approved_ids] if approved_subset else proposed_changes
            alerts_per_min = current_stats.get("alerts_per_minute", 0)
            top_ips = current_stats.get("top_source_ips", {}) or {}
            total_alerts = current_stats.get("total_alerts", 0)
            dominant_ip, dominant_count = (None, 0)
            if top_ips:
                dominant_ip, dominant_count = max(top_ips.items(), key=lambda kv: kv[1])
            dominant_ratio = (dominant_count / total_alerts) if total_alerts else 0

            def _ensure_containment_for(ip_addr: Optional[str]):
                """Ensure we propose at least a rate-limit for the dominant attacker IP."""
                if not ip_addr:
                    return
                already_targeted = any(
                    c.get("parameter") == ip_addr and c.get("action_type") in {"block_ip", "rate_limit_ip", "increase_monitoring"}
                    for c in proposed_changes
                )
                if already_targeted:
                    return
                change_id = f"chg_{datetime.now().strftime('%Y%m%d%H%M%S')}_{len(proposed_changes)}"
                proposed_changes.append({
                    "change_id": change_id,
                    "action_type": "rate_limit_ip",
                    "parameter": ip_addr,
                    "reason": "Auto-added containment for dominant source IP",
                    "priority": "high",
                    "confidence": 0.7,
                    "target_scope": "host",
                    "target_size": 1,
                    "source": "auto_guardrail"
                })

            # Guardrail: if a single IP dominates traffic during high alert volume, enforce a containment proposal
            if alerts_per_min >= 500 and dominant_ratio >= 0.9:
                _ensure_containment_for(dominant_ip)

            if "llm_response" in state:
                normalized_response = self.normalize_llm_response(state["llm_response"])
                validation = self.validate_llm_output_format(normalized_response)
                if not validation["valid"]:
                    logger.error(f"LLM output validation failed: {validation['errors']}")
                    return {
                        "decision": "REJECT",
                        "errors": validation["errors"],
                        "proposed_changes": {},
                        "reasoning": f"LLM output format invalid: {'; '.join(validation['errors'])}",
                        "confidence": 0.0
                    }
            analysis_summary = llm_analysis.get("pattern_summary", "No analysis available")
            historical_context = json.dumps(historical_comparison, indent=2, default=str)[:1000]
            decision_response = self.llm.finalize_decision(
                analysis_summary=analysis_summary,
                historical_context=historical_context,
                proposed_actions=proposed_changes,
                validation_results=validation_result,
                cycle_number=state.get("cycle_number", 0)
            )
            final_decision = self.parse_llm_response(
                decision_response,
                required_fields=["final_decision"],
                fallback={}
            )
            threat_level = llm_analysis.get("threat_level", "NORMAL")
            safety_threshold = 0.5 if threat_level in ["HIGH", "CRITICAL"] else 0.7
            if not final_decision.get("final_decision"):
                safety_score = validation_result.get("safety_score", 0.5)
                validation_passed = validation_result.get("validation_result") == "APPROVED"
                has_safe_subset = bool(approved_subset)
                approved_payload = approved_subset if has_safe_subset else (proposed_changes if validation_passed else [])
                rejected_payload = [c for c in proposed_changes if c not in approved_payload]
                final_decision = {
                    "final_decision": "EXECUTE" if (validation_passed or has_safe_subset) and safety_score >= safety_threshold else "DEFER",
                    "decision_rationale": (
                        "Subset execution based on safe validations"
                        if has_safe_subset and not validation_passed
                        else f"Based on safety score {safety_score:.2f}"
                    ),
                    "approved_changes": approved_payload,
                    "rejected_changes": rejected_payload,
                    "confidence_level": safety_score,
                    "human_approval_required": safety_score < safety_threshold
                }
            # Auto-override: single-source surge with acceptable safety should not defer
            safety_score = validation_result.get("safety_score", final_decision.get("confidence_level", 0.5))
            validation_passed = validation_result.get("validation_result") in ["APPROVED", None]
            if alerts_per_min >= 500 and dominant_ratio >= 0.9 and safety_score >= 0.5:
                final_decision["final_decision"] = "EXECUTE"
                final_decision["decision_rationale"] = (
                    f"Auto-execute: single IP ({dominant_ip}) drives {dominant_ratio:.0%} of "
                    f"{alerts_per_min:.0f} alerts/min with safety_score {safety_score:.2f}"
                )
                final_decision["approved_changes"] = proposed_changes
                final_decision["rejected_changes"] = []
                final_decision["confidence_level"] = max(final_decision.get("confidence_level", 0.5), safety_score)

            if dry_run:
                final_decision["final_decision"] = "DEFER"
                final_decision["decision_rationale"] = "Dry run mode - no changes applied"
            confidence = float(final_decision.get("confidence_level", safety_score))
            llm_confidence = llm_analysis.get("confidence_score", 5) / 10.0
            safety_config = self.config.get("safety", {})
            require_validation = safety_config.get("require_validation", True)
            if confidence < 0.4 or llm_confidence < 0.4:
                final_decision["human_approval_required"] = True
                final_decision["human_approval_reason"] = (
                    f"Low confidence: LLM={llm_confidence:.2f}, Decision={confidence:.2f}"
                )
            elif "human_approval_required" not in final_decision:
                final_decision["human_approval_required"] = safety_score < safety_threshold
                if final_decision["human_approval_required"]:
                    final_decision["human_approval_reason"] = (
                        f"Safety {safety_score:.2f} below threshold {safety_threshold:.2f}"
                    )
            decision_approved = final_decision.get("final_decision") == "EXECUTE"
            state["final_decision"] = final_decision
            state["decision_approved"] = decision_approved
            logger.info(f"Final decision: {final_decision.get('final_decision')} (approved: {decision_approved})")
            reasoning_chain = state.get("reasoning_chain", [])
            reasoning_chain.append({
                "node": "decision",
                "timestamp": datetime.now().isoformat(),
                "input": f"Confidence: {confidence:.2f}, Dry run: {dry_run}",
                "output": final_decision.get("final_decision"),
                "details": final_decision.get("decision_rationale", "")
            })
            state["reasoning_chain"] = reasoning_chain
        except Exception as e:
            logger.error(f"Error in decision_node: {e}")
            state["errors"] = state.get("errors", []) + [str(e)]
            state["final_decision"] = {"final_decision": "REJECT", "error": str(e)}
            state["decision_approved"] = False
        node_timings = state.get("node_timings", {})
        node_timings["decision"] = time.time() - start_time
        state["node_timings"] = node_timings
        return state
    
    def execution_node(self, state: WorkflowState) -> WorkflowState:
        """
        Node 6: Execute approved changes and record outcomes.
        
        Applies approved changes to the system configuration
        and stores the outcome in the knowledge base.
        """
        import time
        start_time = time.time()
        
        logger.info("=== EXECUTION NODE ===")
        
        try:
            final_decision = state.get("final_decision", {})
            decision_approved = state.get("decision_approved", False)
            dry_run = state.get("dry_run", False)
            config_manager = getattr(self.context, "config_manager", None)
            pending_actions = state.get("pending_actions", []) or []
            pending_residuals = state.get("pending_residuals", []) or []
            residual_lookup = {
                r.get("pending_id"): r for r in pending_residuals if r.get("pending_id")
            }
            
            approved_changes = final_decision.get("approved_changes", [])
            changes_applied = []
            executed_pending_ids = []
            failed_pending: List[Dict[str, str]] = []
            residuals_to_commit: List[Dict[str, Any]] = []
            
            if decision_approved and approved_changes and not dry_run:
                if not config_manager:
                    logger.warning("Approved changes present but no ConfigManager available; skipping apply")
                for change in approved_changes:
                    try:
                        logger.info(f"Applying change: {change.get('action_type')} - {change.get('parameter')}")
                        apply_params = self._map_change_for_config_manager(change)
                        result = None
                        if config_manager and apply_params is not None:
                            result = config_manager.apply_change(
                                change.get("action_type"),
                                apply_params,
                                reason=change.get("reason", "")
                            )
                        change_record = {
                            **change,
                            "applied_at": datetime.now().isoformat(),
                            "success": bool(result.success if result else True)
                        }
                        if result:
                            change_record["message"] = result.message
                            change_record["previous_value"] = result.previous_value
                            change_record["new_value"] = result.new_value
                        changes_applied.append(change_record)

                        if change_record.get("origin") == "pending_queue" and change_record.get("pending_id"):
                            if change_record.get("success"):
                                executed_pending_ids.append(change_record["pending_id"])
                            else:
                                failed_pending.append({
                                    "pending_id": change_record["pending_id"],
                                    "error": change_record.get("error") or change_record.get("message", "apply failed")
                                })

                        residual_id = change_record.get("residual_pending_id")
                        if change_record.get("success") and residual_id and residual_id in residual_lookup:
                            residual_entry = residual_lookup[residual_id]
                            residual_entry["origin"] = "pending_queue"
                            residual_entry["queued_at"] = datetime.now().isoformat()
                            residual_entry["carryover_from"] = change_record.get("change_id")
                            residuals_to_commit.append(residual_entry)
                        
                        self.kb.add_config_change({
                            "timestamp": datetime.now().isoformat(),
                            "parameter_changed": change.get("parameter", ""),
                            "old_value": change.get("current_value", ""),
                            "new_value": change.get("new_value", ""),
                            "reason": change.get("reason", ""),
                            "impact_observed": "Pending observation",
                            "triggered_by": "control_plane_agent",
                            "success": change_record["success"]
                        })
                        
                    except Exception as change_error:
                        logger.error(f"Failed to apply change {change.get('change_id')}: {change_error}")
                        changes_applied.append({
                            **change,
                            "applied_at": datetime.now().isoformat(),
                            "success": False,
                            "error": str(change_error)
                        })
                
                logger.info(f"Applied {len(changes_applied)} changes")
            else:
                logger.info("No changes applied (not approved or dry run)")
                residuals_to_commit = []

            # Update pending queue persistence (remove executed, add residuals, keep failures)
            remaining_queue = [a for a in pending_actions if a.get("pending_id") not in executed_pending_ids]
            if failed_pending:
                for item in remaining_queue:
                    for failure in failed_pending:
                        if item.get("pending_id") == failure.get("pending_id"):
                            item["last_error"] = failure.get("error", "apply failed")
                            item["last_attempted_at"] = datetime.now().isoformat()
                            break
            if residuals_to_commit:
                remaining_queue.extend(residuals_to_commit)
            if config_manager:
                try:
                    config_manager.replace_pending_actions(remaining_queue)
                except Exception as queue_err:
                    logger.warning(f"Failed to persist pending action queue: {queue_err}")
            state["pending_actions"] = remaining_queue
            state["pending_residuals"] = []
            
            llm_analysis = state.get("llm_analysis", {})
            incident_record = {
                "timestamp": datetime.now().isoformat(),
                "pattern_type": llm_analysis.get("pattern_summary", "analysis_cycle")[:100],
                "source_ip": "aggregate",
                "action_taken": json.dumps([c.get("action_type") for c in changes_applied]),
                "outcome": f"Applied {len(changes_applied)} changes" if changes_applied else "No changes applied",
                "llm_reasoning": json.dumps(llm_analysis.get("detailed_reasoning", {}), default=str)[:1000],
                "severity": {"CRITICAL": 4, "HIGH": 3, "ELEVATED": 2, "NORMAL": 1}.get(
                    llm_analysis.get("threat_level", "NORMAL"), 1
                ),
                "attack_type": "system_analysis",
                "confidence": llm_analysis.get("analysis_confidence", 0.5),
                "affected_flows": state.get("current_stats", {}).get("total_flows", 0)
            }
            
            self.kb.add_incident(incident_record)
            
            state["execution_result"] = {
                "changes_attempted": len(approved_changes),
                "changes_applied": len([c for c in changes_applied if c.get("success")]),
                "changes_failed": len([c for c in changes_applied if not c.get("success")]),
                "dry_run": dry_run
            }
            state["changes_applied"] = changes_applied
            state["workflow_end_time"] = datetime.now().isoformat()
            
            reasoning_chain = state.get("reasoning_chain", [])
            reasoning_chain.append({
                "node": "execution",
                "timestamp": datetime.now().isoformat(),
                "input": f"{len(approved_changes)} approved changes",
                "output": f"Applied {len(changes_applied)} changes",
                "details": "Dry run" if dry_run else "Live execution"
            })
            state["reasoning_chain"] = reasoning_chain
            
        except Exception as e:
            logger.error(f"Error in execution_node: {e}")
            state["errors"] = state.get("errors", []) + [str(e)]
            state["execution_result"] = {"error": str(e)}
            state["changes_applied"] = []
        
        node_timings = state.get("node_timings", {})
        node_timings["execution"] = time.time() - start_time
        state["node_timings"] = node_timings
        
        return state


def should_replan(state: WorkflowState) -> Literal["reasoning", "decision"]:
    """
    Replan when validation fails and retry budget remains.
    """
    validation_passed = state.get("validation_passed", False)
    attempts = state.get("validation_attempts", 0)
    max_attempts = state.get("max_validation_attempts", 3)
    validations = state.get("validation_result", {}).get("individual_validations", [])
    any_approved = any(
        v.get("validation", {}).get("validation_result") == "APPROVED"
        for v in validations
    )

    if validation_passed or any_approved:
        return "decision"
    if attempts < max_attempts:
        logger.info(f"Validation failed (attempt {attempts}/{max_attempts}), replanning...")
        return "reasoning"
    logger.warning(f"Max validation attempts reached ({attempts}/{max_attempts}); proceeding to decision")
    return "decision"


def build_workflow_graph(context: AnalysisContext) -> StateGraph:
    """
    Build the LangGraph workflow for the Control Plane agent.
    
    Workflow:
    START -> analyze -> retrieve_context -> reasoning -> validation -> 
    (conditional: replan to reasoning OR proceed to decision) -> execution -> END
    
    Args:
        context: AnalysisContext with required dependencies
        
    Returns:
        Compiled StateGraph
    """
    nodes = WorkflowNodes(context)
    workflow = StateGraph(WorkflowState)
    workflow.add_node("analyze", nodes.analyze_node)
    workflow.add_node("retrieve_context", nodes.retrieve_context_node)
    workflow.add_node("reasoning", nodes.reasoning_node)
    workflow.add_node("validation", nodes.validation_node)
    workflow.add_node("decision", nodes.decision_node)
    workflow.add_node("execution", nodes.execution_node)
    workflow.add_edge(START, "analyze")
    workflow.add_edge("analyze", "retrieve_context")
    workflow.add_edge("retrieve_context", "reasoning")
    workflow.add_edge("reasoning", "validation")
    workflow.add_conditional_edges(
        "validation",
        should_replan,
        {
            "reasoning": "reasoning",
            "decision": "decision"
        }
    )
    
    workflow.add_edge("decision", "execution")
    workflow.add_edge("execution", END)
    
    return workflow.compile()


def create_initial_state(
    current_stats: Dict[str, Any],
    time_window_seconds: int = 3600,
    cycle_number: int = 0,
    dry_run: bool = False,
    max_validation_attempts: int = 3,
    pending_actions: Optional[List[Dict[str, Any]]] = None
) -> WorkflowState:
    """
    Create the initial state for a workflow run.
    
    Args:
        current_stats: Current traffic statistics
        time_window_seconds: Analysis time window
        cycle_number: Current analysis cycle number
        dry_run: Whether to run in dry-run mode
        max_validation_attempts: Max validation retry attempts
        pending_actions: Residual actions queued from prior cycles
        
    Returns:
        Initial WorkflowState
    """
    return WorkflowState(
        current_stats=current_stats,
        time_window_seconds=time_window_seconds,
        cycle_number=cycle_number,
        dry_run=dry_run,
        similar_incidents=[],
        llm_analysis={},
        historical_comparison={},
        trend_analysis={},
        proposed_changes=[],
        validation_result={},
        validation_passed=False,
        validation_attempts=0,
        max_validation_attempts=max_validation_attempts,
        final_decision={},
        decision_approved=False,
        execution_result={},
        changes_applied=[],
        pending_actions=pending_actions or [],
        pending_residuals=[],
        workflow_start_time=datetime.now().isoformat(),
        workflow_end_time="",
        node_timings={},
        errors=[],
        reasoning_chain=[]
    )
