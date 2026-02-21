"""Ollama LLM integration with LangChain for security analysis."""

import json
import logging
import time
import asyncio
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, field

import httpx
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log
)

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

from .prompts import (
    ANALYSIS_PROMPT,
    HISTORICAL_COMPARISON_PROMPT,
    REASONING_PROMPT,
    VALIDATION_PROMPT,
    DECISION_FINALIZATION_PROMPT,
    IMPACT_PREDICTION_PROMPT,
    ROLLBACK_DECISION_PROMPT,
    TREND_ANALYSIS_PROMPT,
    create_analysis_prompt,
    create_historical_comparison_prompt,
    create_validation_prompt,
    create_reasoning_prompt,
    format_statistics_for_prompt,
    format_incidents_for_prompt
)

logger = logging.getLogger(__name__)

if not logger.hasHandlers():
    logging.basicConfig(level=logging.WARNING)


class RecommendedAction(BaseModel):
    """A recommended action from the LLM analysis."""
    action_type: str = Field(description="Type of action: threshold_change, block_ip, rate_limit_ip, increase_monitoring, no_action")
    parameter: Optional[str] = Field(default=None, description="Parameter to change if applicable")
    current_value: Optional[str] = Field(default=None, description="Current value")
    recommended_value: Optional[str] = Field(default=None, description="Recommended new value")
    reason: str = Field(description="Why this action is recommended")
    priority: str = Field(default="medium", description="Priority: high, medium, low")
    confidence: float = Field(default=0.5, description="Confidence in this recommendation")


class AnalysisResult(BaseModel):
    """Result of traffic analysis."""
    pattern_summary: str = Field(description="Summary of observed patterns")
    anomalies_detected: List[str] = Field(default_factory=list)
    threat_level: str = Field(description="NORMAL, ELEVATED, HIGH, or CRITICAL")
    threat_level_reasoning: str = Field(description="Explanation for threat level")
    recommended_actions: List[RecommendedAction] = Field(default_factory=list)
    analysis_confidence: float = Field(default=0.5)
    key_observations: List[str] = Field(default_factory=list)


class ValidationResult(BaseModel):
    """Result of safety validation."""
    validation_result: str = Field(description="APPROVED, REJECTED, or NEEDS_MODIFICATION")
    safety_score: float = Field(default=0.5)
    impact_assessment: Dict[str, Any] = Field(default_factory=dict)
    risk_analysis: List[Dict[str, Any]] = Field(default_factory=list)
    constraint_violations: List[Dict[str, Any]] = Field(default_factory=list)
    safer_alternative: Dict[str, Any] = Field(default_factory=dict)
    rollback_plan: Dict[str, Any] = Field(default_factory=dict)
    approval_conditions: List[str] = Field(default_factory=list)
    rejection_reasons: List[str] = Field(default_factory=list)


@dataclass
class LLMConfig:
    """Configuration for the LLM engine."""
    model: str = "llama3.2:1b"
    temperature: float = 0.3
    max_tokens: int = 2048
    timeout: int = 60
    base_url: str = "http://localhost:11434"
    retry_attempts: int = 3
    retry_min_wait: int = 1
    retry_max_wait: int = 10
    verbose: bool = False
    system_prompt: str = ""


@dataclass
class LLMResponse:
    """Wrapper for LLM responses."""
    content: str
    parsed: Optional[Dict[str, Any]] = None
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None
    raw_response: Optional[Any] = None


class LLMEngine:
    """
    LLM Engine for the Control Plane agent.
    
    Uses Ollama for local LLM inference with LangChain for orchestration.
    Provides methods for analyzing statistics, comparing with history,
    generating reasoning, and validating decisions.
    """
    
    def __init__(self, config: Optional[LLMConfig] = None):
        """
        Initialize the LLM engine.
        
        Args:
            config: LLM configuration options
        """
        self.config = config or LLMConfig()
        
        self._llm: Optional[ChatOllama] = None
        self._json_parser = JsonOutputParser()
        
        self._conversation_history: List[Dict[str, Any]] = []
        self._max_history = 10
        
        self._total_calls = 0
        self._total_tokens = 0
        self._total_latency = 0.0
        self._errors = 0
        
        logger.info(f"LLM Engine initialized with model: {self.config.model}")
    
    def _get_llm(self) -> ChatOllama:
        """Get or create the Ollama LLM instance."""
        if self._llm is None:
            self._llm = ChatOllama(
                model=self.config.model,
                temperature=self.config.temperature,
                num_predict=self.config.max_tokens,
                base_url=self.config.base_url,
                timeout=self.config.timeout
            )
        return self._llm
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.TimeoutException, ConnectionError)),
        before_sleep=before_sleep_log(logger, logging.WARNING)
    )
    async def _call_llm_async(self, prompt: str) -> LLMResponse:
        """
        Call the LLM asynchronously with retry logic.
        
        Args:
            prompt: The prompt to send to the LLM
            
        Returns:
            LLMResponse with the result
        """
        start_time = time.time()
        
        try:
            llm = self._get_llm()
            
            messages = []
            if self.config.system_prompt:
                messages.append(SystemMessage(content=self.config.system_prompt))
            messages.append(HumanMessage(content=prompt))
            
            if self.config.verbose:
                logger.debug(f"LLM Prompt:\n{prompt[:500]}...")
            
            response = await llm.ainvoke(messages)
            
            latency_ms = (time.time() - start_time) * 1000
            
            content = response.content if hasattr(response, 'content') else str(response)
            
            parsed = None
            try:
                parsed = self._extract_json(content)
            except Exception as parse_error:
                logger.warning(f"Failed to parse LLM response as JSON: {parse_error}")
            
            self._total_calls += 1
            self._total_latency += latency_ms
            
            if self.config.verbose:
                logger.debug(f"LLM Response ({latency_ms:.0f}ms):\n{content[:500]}...")
            
            return LLMResponse(
                content=content,
                parsed=parsed,
                model=self.config.model,
                latency_ms=latency_ms,
                success=True,
                raw_response=response
            )
            
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            self._errors += 1
            logger.error(f"LLM call failed: {e}")
            
            return LLMResponse(
                content="",
                success=False,
                error=str(e),
                latency_ms=latency_ms
            )
    
    def _call_llm_sync(self, prompt: str) -> LLMResponse:
        """
        Call the LLM synchronously with retry logic.
        
        Args:
            prompt: The prompt to send to the LLM
            
        Returns:
            LLMResponse with the result
        """
        start_time = time.time()
        
        try:
            llm = self._get_llm()
            
            messages = []
            if self.config.system_prompt:
                messages.append(SystemMessage(content=self.config.system_prompt))
            messages.append(HumanMessage(content=prompt))
            
            if self.config.verbose:
                logger.debug(f"LLM Prompt:\n{prompt[:500]}...")
            
            response = llm.invoke(messages)
            
            latency_ms = (time.time() - start_time) * 1000
            
            content = response.content if hasattr(response, 'content') else str(response)
            
            parsed = None
            try:
                parsed = self._extract_json(content)
            except Exception as parse_error:
                logger.warning(f"Failed to parse LLM response as JSON: {parse_error}")
            
            self._total_calls += 1
            self._total_latency += latency_ms
            
            if self.config.verbose:
                logger.debug(f"LLM Response ({latency_ms:.0f}ms):\n{content[:500]}...")
            
            return LLMResponse(
                content=content,
                parsed=parsed,
                model=self.config.model,
                latency_ms=latency_ms,
                success=True,
                raw_response=response
            )
            
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            self._errors += 1
            logger.error(f"LLM call failed: {e}")
            
            return LLMResponse(
                content="",
                success=False,
                error=str(e),
                latency_ms=latency_ms
            )
    
    def _extract_json(self, content: str) -> Optional[Dict[str, Any]]:
        """
        Extract JSON from LLM response content.
        
        Handles cases where JSON is wrapped in markdown code blocks.
        """
        import re
        
        json_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', content)
        if json_match:
            json_str = json_match.group(1).strip()
        else:
            json_str = content.strip()
        
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            json_pattern = re.search(r'(\{[\s\S]*\}|\[[\s\S]*\])', json_str)
            if json_pattern:
                try:
                    return json.loads(json_pattern.group(1))
                except json.JSONDecodeError:
                    pass
        
        return None
    
    def analyze_statistics(
        self,
        statistics: Dict[str, Any],
        time_window_seconds: int = 3600
    ) -> LLMResponse:
        """
        Analyze current traffic statistics using LLM.
        
        Args:
            statistics: Current statistics dictionary
            time_window_seconds: Analysis time window
            
        Returns:
            LLMResponse with analysis result
        """
        timestamp = datetime.now().isoformat()
        prompt = create_analysis_prompt(statistics, timestamp, time_window_seconds)
        
        logger.info("Analyzing statistics with LLM...")
        response = self._call_llm_sync(prompt)
        
        self._add_to_history("analysis", statistics, response)
        
        return response
    
    def compare_with_history(
        self,
        current_situation: str,
        similar_incidents: List[Dict[str, Any]]
    ) -> LLMResponse:
        """
        Compare current situation with similar past incidents.
        
        Args:
            current_situation: Description of current situation
            similar_incidents: List of similar past incidents from RAG
            
        Returns:
            LLMResponse with comparison result
        """
        timestamp = datetime.now().isoformat()
        prompt = create_historical_comparison_prompt(
            current_situation, similar_incidents, timestamp
        )
        
        logger.info("Comparing with historical incidents...")
        response = self._call_llm_sync(prompt)
        
        self._add_to_history("comparison", {
            "situation": current_situation,
            "incidents_count": len(similar_incidents)
        }, response)
        
        return response
    
    def generate_reasoning(
        self,
        decision_summary: str,
        analysis_results: Dict[str, Any],
        historical_comparison: Dict[str, Any],
        proposed_changes: List[Dict[str, Any]]
    ) -> LLMResponse:
        """
        Generate human-readable reasoning for a decision.
        
        Args:
            decision_summary: Summary of the decision
            analysis_results: Results from analysis
            historical_comparison: Results from historical comparison
            proposed_changes: List of proposed changes
            
        Returns:
            LLMResponse with reasoning explanation
        """
        timestamp = datetime.now().isoformat()
        prompt = create_reasoning_prompt(
            decision_summary=decision_summary,
            analysis_results=json.dumps(analysis_results, indent=2, default=str),
            historical_comparison=json.dumps(historical_comparison, indent=2, default=str),
            proposed_changes=json.dumps(proposed_changes, indent=2, default=str),
            timestamp=timestamp
        )
        
        logger.info("Generating decision reasoning...")
        response = self._call_llm_sync(prompt)
        
        return response
    
    def validate_decision(
        self,
        proposed_change: Dict[str, Any],
        current_state: Dict[str, Any],
        max_threshold_change: float = 0.5
    ) -> LLMResponse:
        """
        Validate a proposed change for safety.
        
        Args:
            proposed_change: The proposed change to validate
            current_state: Current system state
            max_threshold_change: Maximum allowed threshold change
            
        Returns:
            LLMResponse with validation result
        """
        timestamp = datetime.now().isoformat()
        prompt = create_validation_prompt(
            proposed_change, current_state, timestamp, max_threshold_change
        )
        
        logger.info("Validating proposed change...")
        response = self._call_llm_sync(prompt)
        
        return response
    
    def predict_impact(
        self,
        proposed_change: Dict[str, Any],
        current_metrics: Dict[str, Any],
        historical_similar_changes: List[Dict[str, Any]]
    ) -> LLMResponse:
        """
        Predict the impact of a proposed change.
        
        Args:
            proposed_change: The proposed change
            current_metrics: Current system metrics
            historical_similar_changes: Similar past changes
            
        Returns:
            LLMResponse with impact prediction
        """
        timestamp = datetime.now().isoformat()
        prompt = IMPACT_PREDICTION_PROMPT.format(
            timestamp=timestamp,
            proposed_change=json.dumps(proposed_change, indent=2, default=str),
            current_metrics_json=json.dumps(current_metrics, indent=2, default=str),
            historical_similar_changes=format_incidents_for_prompt(historical_similar_changes)
        )
        
        logger.info("Predicting change impact...")
        response = self._call_llm_sync(prompt)
        
        return response
    
    def decide_rollback(
        self,
        change_description: Dict[str, Any],
        change_timestamp: str,
        metrics_before: Dict[str, Any],
        metrics_after: Dict[str, Any],
        observed_issues: List[str]
    ) -> LLMResponse:
        """
        Decide whether to rollback a recent change.
        
        Args:
            change_description: Description of the change made
            change_timestamp: When the change was applied
            metrics_before: Metrics before the change
            metrics_after: Metrics after the change
            observed_issues: List of observed issues
            
        Returns:
            LLMResponse with rollback decision
        """
        timestamp = datetime.now().isoformat()
        
        try:
            change_dt = datetime.fromisoformat(change_timestamp)
            now_dt = datetime.now()
            time_since = (now_dt - change_dt).total_seconds()
        except:
            time_since = 0
        
        prompt = ROLLBACK_DECISION_PROMPT.format(
            timestamp=timestamp,
            change_timestamp=change_timestamp,
            time_since_change_seconds=int(time_since),
            change_description=json.dumps(change_description, indent=2, default=str),
            metrics_before_json=json.dumps(metrics_before, indent=2, default=str),
            metrics_after_json=json.dumps(metrics_after, indent=2, default=str),
            observed_issues="\n".join(f"- {issue}" for issue in observed_issues) if observed_issues else "None reported"
        )
        
        logger.info("Evaluating rollback decision...")
        response = self._call_llm_sync(prompt)
        
        return response
    
    def analyze_trends(
        self,
        historical_data: Dict[str, Any],
        recent_incidents: List[Dict[str, Any]],
        analysis_period: str = "24 hours"
    ) -> LLMResponse:
        """
        Analyze trends in attack patterns over time.
        
        Args:
            historical_data: Historical statistics data
            recent_incidents: Recent incident records
            analysis_period: Period being analyzed
            
        Returns:
            LLMResponse with trend analysis
        """
        timestamp = datetime.now().isoformat()
        prompt = TREND_ANALYSIS_PROMPT.format(
            timestamp=timestamp,
            analysis_period=analysis_period,
            historical_data_json=json.dumps(historical_data, indent=2, default=str),
            recent_incidents_json=json.dumps(recent_incidents, indent=2, default=str)
        )
        
        logger.info("Analyzing attack trends...")
        response = self._call_llm_sync(prompt)
        
        return response
    
    def finalize_decision(
        self,
        analysis_summary: str,
        historical_context: str,
        proposed_actions: List[Dict[str, Any]],
        validation_results: Dict[str, Any],
        cycle_number: int = 0
    ) -> LLMResponse:
        """
        Make final decision on proposed changes.
        
        Args:
            analysis_summary: Summary of analysis
            historical_context: Historical context
            proposed_actions: List of proposed actions
            validation_results: Results from validation
            cycle_number: Current analysis cycle number
            
        Returns:
            LLMResponse with final decision
        """
        timestamp = datetime.now().isoformat()
        prompt = DECISION_FINALIZATION_PROMPT.format(
            timestamp=timestamp,
            cycle_number=cycle_number,
            analysis_summary=analysis_summary,
            historical_context=historical_context,
            proposed_actions=json.dumps(proposed_actions, indent=2, default=str),
            validation_results=json.dumps(validation_results, indent=2, default=str)
        )
        
        logger.info("Finalizing decision...")
        response = self._call_llm_sync(prompt)
        
        return response
    
    def _add_to_history(
        self,
        action_type: str,
        input_data: Dict[str, Any],
        response: LLMResponse
    ) -> None:
        """Add interaction to conversation history."""
        self._conversation_history.append({
            "timestamp": datetime.now().isoformat(),
            "action_type": action_type,
            "input_summary": str(input_data)[:200],
            "response_summary": response.content[:200] if response.content else "",
            "success": response.success
        })
        
        if len(self._conversation_history) > self._max_history:
            self._conversation_history = self._conversation_history[-self._max_history:]
    
    def get_conversation_context(self) -> str:
        """
        Get summary of recent conversation for context.
        
        Returns:
            String summary of recent interactions
        """
        if not self._conversation_history:
            return "No previous analysis in this session."
        
        summary_parts = ["Recent analysis history:"]
        for entry in self._conversation_history[-5:]:
            summary_parts.append(
                f"- {entry['timestamp']}: {entry['action_type']} - "
                f"{entry['response_summary'][:100]}..."
            )
        
        return "\n".join(summary_parts)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get LLM engine statistics."""
        avg_latency = self._total_latency / self._total_calls if self._total_calls > 0 else 0
        
        return {
            "model": self.config.model,
            "total_calls": self._total_calls,
            "total_errors": self._errors,
            "error_rate": self._errors / self._total_calls if self._total_calls > 0 else 0,
            "avg_latency_ms": avg_latency,
            "total_latency_ms": self._total_latency,
            "conversation_history_size": len(self._conversation_history)
        }
    
    @staticmethod
    def check_ollama_available(base_url: str = "http://localhost:11434") -> Tuple[bool, str]:
        """
        Check if Ollama is available and running.
        
        Returns:
            Tuple of (available, message)
        """
        try:
            import requests
            response = requests.get(f"{base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                return True, "Ollama is running"
            else:
                return False, f"Ollama returned status {response.status_code}"
        except requests.exceptions.ConnectionError:
            return False, "Cannot connect to Ollama. Is it running?"
        except Exception as e:
            return False, f"Error checking Ollama: {e}"
    
    @staticmethod
    def list_available_models(base_url: str = "http://localhost:11434") -> List[Dict[str, Any]]:
        """
        List available models from Ollama.
        
        Returns:
            List of model dictionaries with keys like 'name', 'size', 'modified_at'.
        """
        try:
            import requests
            response = requests.get(f"{base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                data = response.json()
                return data.get("models", [])
            else:
                return []
        except Exception:
            return []
    
    @staticmethod
    def check_model_available(
        model: str,
        base_url: str = "http://localhost:11434"
    ) -> Tuple[bool, str]:
        """
        Check if a specific model is available in Ollama.
        
        Returns:
            Tuple of (available, message)
        """
        try:
            import requests
            response = requests.get(f"{base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                data = response.json()
                models = [m.get("name", "").split(":")[0] for m in data.get("models", [])]
                if model in models or any(model in m for m in models):
                    return True, f"Model {model} is available"
                else:
                    available = ", ".join(models) if models else "none"
                    return False, f"Model {model} not found. Available: {available}"
            else:
                return False, f"Failed to list models: {response.status_code}"
        except Exception as e:
            return False, f"Error checking model: {e}"
