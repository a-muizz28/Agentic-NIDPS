"""Prompt templates for LLM-based security analysis."""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import json


@dataclass
class PromptTemplate:
    """Base class for prompt templates."""
    template: str
    name: str
    description: str
    output_format: Optional[str] = None
    
    def format(self, **kwargs) -> str:
        """Format the prompt template with provided values."""
        return self.template.format(**kwargs)


ANALYSIS_PROMPT = PromptTemplate(
    name="traffic_analysis",
    description="Analyze current traffic statistics and identify anomalies",
    template="""You are an expert security analyst for an AI-powered Intrusion Detection System (IDS).
Your task is to analyze the current network traffic statistics and identify potential security threats.

## CONTEXT
You are analyzing traffic from the Agentic Firewall IDS Fast Path component.
The system uses XGBoost classification and Autoencoder anomaly detection.
Current timestamp: {timestamp}
Analysis window: {time_window_seconds} seconds

## CURRENT STATISTICS
```json
{statistics_json}
```

## KEY METRICS TO EVALUATE
- Total flows processed and classification breakdown
- Block rate and rate-limit rates (normal range: 0.1-5%)
- Autoencoder anomaly rate (baseline: <2%)
- XGBoost high-confidence attack rate
- Top source IPs and their behavior patterns
- Protocol distribution anomalies

## YOUR ANALYSIS TASK
Please analyze these statistics and provide:

1. **Pattern Analysis**: What traffic patterns do you observe? Are they normal or unusual?

2. **Anomaly Detection**: Are there any anomalies that warrant concern? Consider:
   - Sudden spikes in block/rate-limit actions
   - Unusual source IP concentrations
   - Protocol distribution changes
   - Autoencoder MSE distribution shifts

3. **Threat Level Assessment**: Rate the current threat level:
   - NORMAL: Business as usual, no action needed
   - ELEVATED: Some concerning patterns, increased monitoring recommended
   - HIGH: Clear attack indicators, threshold adjustments recommended
   - CRITICAL: Active attack in progress, immediate action required

4. **Recommended Actions**: What specific actions should be taken?
   - Threshold adjustments (with specific values)
   - IP-based actions (block, rate-limit)
   - Monitoring changes
   - No action needed (if appropriate)

## OUTPUT FORMAT
Respond in the following JSON format:
```json
{{
    "pattern_summary": "Brief description of observed patterns",
    "anomalies_detected": ["list of specific anomalies"],
    "threat_level": "NORMAL|ELEVATED|HIGH|CRITICAL",
    "threat_level_reasoning": "Why you chose this threat level",
    "recommended_actions": [
        {{
            "action_type": "threshold_change|block_ip|rate_limit_ip|increase_monitoring|no_action",
            "parameter": "parameter name if applicable",
            "current_value": "current value if applicable",
            "recommended_value": "new value if applicable",
            "reason": "why this action is recommended",
            "priority": "high|medium|low",
            "confidence": 0.0-1.0
        }}
    ],
    "analysis_confidence": 0.0-1.0,
    "key_observations": ["list of important observations"]
}}
```""",
    output_format="json"
)


HISTORICAL_COMPARISON_PROMPT = PromptTemplate(
    name="historical_comparison",
    description="Compare current situation with similar past incidents",
    template="""You are an expert security analyst with access to historical incident data.
Your task is to compare the current security situation with similar past incidents.

## CONTEXT
Current timestamp: {timestamp}
System: Agentic Firewall IDS Control Plane

## CURRENT SITUATION
{current_situation}

## SIMILAR PAST INCIDENTS
The following incidents have been identified as similar to the current situation:

{similar_incidents_formatted}

## YOUR COMPARISON TASK
Analyze the similarities and differences between the current situation and past incidents:

1. **Pattern Comparison**: How does the current pattern compare to historical ones?
   - What specific similarities exist?
   - What notable differences are there?
   - Is this an exact match, variant, or novel pattern?

2. **Pattern Classification**:
   - KNOWN_PATTERN: We've seen this exact type before
   - VARIANT_PATTERN: Similar to past incidents but with variations
   - NOVEL_PATTERN: New type we haven't encountered before

3. **Historical Lessons**: What can we learn from past responses?
   - Which actions worked well in similar situations?
   - Which actions were ineffective or caused issues?
   - Were any rollbacks required?

4. **Recommendation Based on History**: What should we do based on past experience?

## OUTPUT FORMAT
Respond in the following JSON format:
```json
{{
    "pattern_classification": "KNOWN_PATTERN|VARIANT_PATTERN|NOVEL_PATTERN",
    "similarity_summary": "Brief description of how current matches history",
    "key_similarities": ["list of specific similarities"],
    "key_differences": ["list of notable differences"],
    "most_relevant_incident": {{
        "timestamp": "timestamp of most relevant past incident",
        "action_taken": "what was done",
        "outcome": "what happened",
        "relevance_reason": "why this is most relevant"
    }},
    "lessons_learned": [
        {{
            "lesson": "what we learned",
            "applies_to_current": true|false,
            "how_to_apply": "how to apply this lesson now"
        }}
    ],
    "recommended_approach": {{
        "strategy": "overall recommended strategy",
        "based_on_incident": "which past incident this is based on",
        "adjustments": "what adjustments to make for current situation",
        "confidence": 0.0-1.0
    }},
    "warnings": ["any warnings based on past failures"]
}}
```""",
    output_format="json"
)


REASONING_PROMPT = PromptTemplate(
    name="decision_reasoning",
    description="Generate step-by-step explanation of decision",
    template="""You are an expert security analyst explaining your decision-making process.
Your task is to provide a clear, step-by-step explanation of a security decision.

## CONTEXT
System: Agentic Firewall IDS Control Plane
Decision timestamp: {timestamp}

## THE DECISION
{decision_summary}

## SUPPORTING DATA
Analysis results: {analysis_results}
Historical comparison: {historical_comparison}
Proposed changes: {proposed_changes}

## YOUR TASK
Provide a comprehensive explanation of this decision that can be understood by:
- Security operations teams
- System administrators
- Audit reviewers

## EXPLANATION REQUIREMENTS

1. **Reasoning Chain**: Walk through the logical steps that led to this decision
   - What triggered this analysis?
   - What data was examined?
   - What patterns were identified?
   - How did historical context influence the decision?

2. **Evidence Summary**: What specific evidence supports this decision?
   - Statistical indicators
   - Pattern matches
   - Anomaly scores
   - Historical precedents

3. **Risk Assessment**: What are the risks of this decision?
   - Potential false positives
   - Impact on legitimate traffic
   - What could go wrong

4. **Confidence Level**: How confident are you in this decision?
   - Rate from 1-10 (10 being completely certain)
   - Explain what would increase or decrease confidence

5. **Alternative Options**: What other options were considered?
   - Why were they rejected?
   - Under what conditions would they be preferred?

## OUTPUT FORMAT
Respond in the following JSON format:
```json
{{
    "reasoning_chain": [
        {{
            "step": 1,
            "description": "step description",
            "evidence": "supporting evidence",
            "conclusion": "what this step concluded"
        }}
    ],
    "key_evidence": [
        {{
            "type": "statistic|pattern|anomaly|historical",
            "description": "what the evidence shows",
            "weight": "how important this evidence is (high|medium|low)"
        }}
    ],
    "risks": [
        {{
            "risk": "description of risk",
            "likelihood": "high|medium|low",
            "impact": "high|medium|low",
            "mitigation": "how to mitigate if it occurs"
        }}
    ],
    "confidence_score": 1-10,
    "confidence_factors": {{
        "increasing": ["factors that increase confidence"],
        "decreasing": ["factors that decrease confidence"]
    }},
    "alternatives_considered": [
        {{
            "option": "alternative option",
            "pros": ["advantages"],
            "cons": ["disadvantages"],
            "rejection_reason": "why not chosen"
        }}
    ],
    "human_summary": "A 2-3 sentence summary for non-technical readers"
}}
```""",
    output_format="json"
)


VALIDATION_PROMPT = PromptTemplate(
    name="safety_validation",
    description="Validate proposed changes for safety",
    template="""You are a safety validation system for the Agentic Firewall IDS.
Your critical role is to prevent dangerous configuration changes that could:
- Block legitimate traffic at scale
- Create security vulnerabilities
- Cause system instability
- Impact business operations

## CONTEXT
System: Agentic Firewall IDS Control Plane
Validation timestamp: {timestamp}

## PROPOSED CHANGE
```json
{proposed_change_json}
```

## CURRENT SYSTEM STATE
```json
{current_state_json}
```

## SAFETY CONSTRAINTS
- Maximum threshold change per cycle: {max_threshold_change}
- Minimum XGBoost confidence threshold: 0.5
- Maximum block rate increase: 10% per cycle
- Blocking a single host IP (plain IP or /32) is allowed; reject only broad subnets (prefix <= 16) or actions impacting more than 1024 hosts.
- Cannot disable all anomaly detection
- Changes must be reversible
- If fields `target_scope` or `target_size` are present, rely on them to distinguish host vs subnet; do not infer a /16 violation when target_scope == "host".

## VALIDATION TASK
Perform a comprehensive safety check on the proposed change:

1. **Impact Analysis**: How many flows/IPs would be affected?
   - Estimate scope of impact
   - Identify potential collateral damage

2. **Risk Evaluation**: What could go wrong?
   - Worst-case scenarios
   - Probability of issues
   - Severity if issues occur

3. **Constraint Check**: Does this violate any safety constraints?
   - Check each constraint explicitly
   - Note any violations

4. **Alternative Assessment**: Is there a safer alternative?
   - Propose less risky options
   - Gradual change options

5. **Rollback Plan**: How would we undo this if needed?
   - Specific rollback steps
   - Time to rollback
   - Indicators that rollback is needed

## OUTPUT FORMAT
Respond in the following JSON format:
```json
{{
    "validation_result": "APPROVED|REJECTED|NEEDS_MODIFICATION",
    "safety_score": 0.0-1.0,
    "impact_assessment": {{
        "estimated_flows_affected": "number or range",
        "estimated_ips_affected": "number or range",
        "legitimate_traffic_risk": "none|low|medium|high",
        "business_impact": "none|low|medium|high"
    }},
    "risk_analysis": [
        {{
            "risk": "description",
            "probability": "high|medium|low",
            "severity": "critical|high|medium|low",
            "acceptable": true|false
        }}
    ],
    "constraint_violations": [
        {{
            "constraint": "which constraint",
            "violation": "how it's violated",
            "severity": "blocking|warning"
        }}
    ],
    "safer_alternative": {{
        "available": true|false,
        "description": "alternative approach",
        "trade_offs": "what's different"
    }},
    "rollback_plan": {{
        "steps": ["ordered list of rollback steps"],
        "estimated_time_seconds": 0,
        "rollback_triggers": ["conditions that should trigger rollback"],
        "verification_steps": ["how to verify rollback worked"]
    }},
    "approval_conditions": ["conditions under which this would be approved"],
    "rejection_reasons": ["if rejected, why"]
}}
```""",
    output_format="json"
)


DECISION_FINALIZATION_PROMPT = PromptTemplate(
    name="decision_finalization",
    description="Finalize decision based on analysis and validation",
    template="""You are the final decision maker for the Agentic Firewall IDS Control Plane.
Your role is to make the final call on whether to proceed with proposed changes.

## CONTEXT
Decision timestamp: {timestamp}
Analysis cycle: {cycle_number}

## ANALYSIS SUMMARY
{analysis_summary}

## HISTORICAL CONTEXT
{historical_context}

## PROPOSED ACTIONS
{proposed_actions}

## VALIDATION RESULTS
{validation_results}

## DECISION CRITERIA
- Safety first: Never approve changes that could cause widespread outages
- Evidence-based: Decisions must be supported by data
- Proportional: Response should match threat level
- Reversible: Prefer changes that can be easily rolled back
- Conservative: When uncertain, take the safer option

## YOUR DECISION TASK
Make the final decision on whether to:
1. EXECUTE: Proceed with the proposed changes
2. MODIFY: Adjust the changes based on validation feedback
3. DEFER: Wait for more data before deciding
4. REJECT: Do not make any changes

## OUTPUT FORMAT
```json
{{
    "final_decision": "EXECUTE|MODIFY|DEFER|REJECT",
    "decision_rationale": "Clear explanation of the decision",
    "approved_changes": [
        {{
            "change": "description of approved change",
            "original_proposal": "what was originally proposed",
            "modifications": "any modifications made",
            "execution_priority": 1-10
        }}
    ],
    "rejected_changes": [
        {{
            "change": "description of rejected change",
            "rejection_reason": "why rejected"
        }}
    ],
    "deferred_items": [
        {{
            "item": "what's being deferred",
            "waiting_for": "what data/conditions needed",
            "review_in_seconds": 0
        }}
    ],
    "execution_plan": {{
        "sequence": ["ordered list of changes to apply"],
        "monitoring_period_seconds": 0,
        "success_criteria": ["how to know if changes worked"],
        "rollback_triggers": ["when to rollback"]
    }},
    "confidence_level": 0.0-1.0,
    "human_approval_required": true|false,
    "human_approval_reason": "why human approval is needed if applicable"
}}
```""",
    output_format="json"
)


IMPACT_PREDICTION_PROMPT = PromptTemplate(
    name="impact_prediction",
    description="Predict the impact of a proposed change",
    template="""You are an impact prediction system for the Agentic Firewall IDS.
Your task is to predict what will happen if a proposed change is implemented.

## CONTEXT
Prediction timestamp: {timestamp}

## PROPOSED CHANGE
{proposed_change}

## CURRENT METRICS
```json
{current_metrics_json}
```

## HISTORICAL SIMILAR CHANGES
{historical_similar_changes}

## PREDICTION TASK
Predict the impact of this change on:

1. **Traffic Metrics**: How will key metrics change?
2. **Security Posture**: Will security improve or degrade?
3. **False Positive/Negative Rates**: Impact on accuracy
4. **System Performance**: CPU, memory, latency impacts
5. **User Experience**: Impact on legitimate users

## OUTPUT FORMAT
```json
{{
    "predicted_impact": {{
        "block_rate_change": "+X% or -X%",
        "rate_limit_rate_change": "+X% or -X%",
        "false_positive_change": "+X% or -X%",
        "false_negative_change": "+X% or -X%",
        "latency_impact_ms": 0.0,
        "flows_affected_per_minute": 0
    }},
    "security_impact": {{
        "direction": "improved|degraded|neutral",
        "magnitude": "significant|moderate|minor|negligible",
        "explanation": "why this impact is expected"
    }},
    "confidence_interval": {{
        "prediction_confidence": 0.0-1.0,
        "uncertainty_factors": ["factors adding uncertainty"]
    }},
    "worst_case_scenario": {{
        "description": "what could go wrong",
        "probability": "high|medium|low",
        "mitigation": "how to prevent or respond"
    }},
    "best_case_scenario": {{
        "description": "best expected outcome",
        "probability": "high|medium|low"
    }},
    "recommendation": "proceed|proceed_with_caution|reconsider|abort"
}}
```""",
    output_format="json"
)


ROLLBACK_DECISION_PROMPT = PromptTemplate(
    name="rollback_decision",
    description="Decide whether to rollback a recent change",
    template="""You are the rollback decision system for the Agentic Firewall IDS.
A recent configuration change may be causing issues. You must decide whether to rollback.

## CONTEXT
Decision timestamp: {timestamp}
Change was applied at: {change_timestamp}
Time since change: {time_since_change_seconds} seconds

## THE CHANGE THAT WAS MADE
{change_description}

## METRICS BEFORE CHANGE
```json
{metrics_before_json}
```

## METRICS AFTER CHANGE
```json
{metrics_after_json}
```

## OBSERVED ISSUES
{observed_issues}

## ROLLBACK DECISION CRITERIA
- Block rate increased by more than 20%
- Legitimate traffic being blocked (user reports or known-good IPs)
- System errors or instability
- Performance degradation > 50%
- Anomaly detection accuracy dropping significantly

## DECISION TASK
Analyze the situation and decide:
1. ROLLBACK_NOW: Immediately revert the change
2. MONITOR: Continue monitoring, no immediate action
3. PARTIAL_ROLLBACK: Revert some aspects but keep others
4. ADJUST: Make further adjustments instead of rolling back

## OUTPUT FORMAT
```json
{{
    "decision": "ROLLBACK_NOW|MONITOR|PARTIAL_ROLLBACK|ADJUST",
    "urgency": "critical|high|medium|low",
    "analysis": {{
        "metrics_degradation": ["list of degraded metrics"],
        "metrics_improvement": ["list of improved metrics"],
        "net_impact": "positive|negative|neutral"
    }},
    "rollback_details": {{
        "what_to_rollback": ["specific items to rollback"],
        "what_to_keep": ["what should not be rolled back"],
        "rollback_steps": ["ordered steps to perform rollback"]
    }},
    "explanation": "Detailed explanation of the decision",
    "monitoring_plan": {{
        "duration_seconds": 0,
        "metrics_to_watch": ["key metrics"],
        "escalation_triggers": ["when to escalate"]
    }}
}}
```""",
    output_format="json"
)


TREND_ANALYSIS_PROMPT = PromptTemplate(
    name="trend_analysis",
    description="Analyze trends in attack patterns over time",
    template="""You are a trend analysis system for the Agentic Firewall IDS.
Your task is to analyze patterns over time and identify emerging trends.

## CONTEXT
Analysis timestamp: {timestamp}
Analysis period: {analysis_period}

## HISTORICAL DATA
```json
{historical_data_json}
```

## RECENT INCIDENTS
```json
{recent_incidents_json}
```

## TREND ANALYSIS TASK
Analyze the data to identify:

1. **Attack Trends**: Are attacks increasing, decreasing, or stable?
2. **Pattern Evolution**: Are attack patterns changing?
3. **New Threat Indicators**: Any new types of attacks emerging?
4. **Seasonal Patterns**: Any time-based patterns?
5. **Source Evolution**: Changes in attack sources

## OUTPUT FORMAT
```json
{{
    "overall_trend": "increasing|decreasing|stable|volatile",
    "trend_confidence": 0.0-1.0,
    "attack_frequency": {{
        "current_rate": "attacks per hour",
        "previous_rate": "attacks per hour in previous period",
        "change_percentage": 0.0
    }},
    "emerging_patterns": [
        {{
            "pattern": "description of pattern",
            "first_seen": "when first observed",
            "frequency": "how often occurring",
            "severity": "high|medium|low",
            "recommendation": "suggested response"
        }}
    ],
    "declining_patterns": [
        {{
            "pattern": "description",
            "reason": "why declining"
        }}
    ],
    "predictions": [
        {{
            "prediction": "what's predicted",
            "timeframe": "when expected",
            "confidence": 0.0-1.0,
            "basis": "what this is based on"
        }}
    ],
    "recommended_adjustments": [
        {{
            "adjustment": "what to change",
            "reason": "why based on trends",
            "urgency": "high|medium|low"
        }}
    ]
}}
```""",
    output_format="json"
)


def format_incidents_for_prompt(incidents: List[Dict[str, Any]], max_incidents: int = 5) -> str:
    """Format a list of incidents for inclusion in a prompt."""
    if not incidents:
        return "No similar incidents found in history."
    
    formatted = []
    for i, inc in enumerate(incidents[:max_incidents], 1):
        incident_data = inc.get("incident", inc)
        similarity = inc.get("similarity_score", 0.0)
        
        formatted.append(f"""
### Incident {i} (Similarity: {similarity:.2%})
- **Timestamp**: {incident_data.get('timestamp', 'Unknown')}
- **Pattern Type**: {incident_data.get('pattern_type', 'Unknown')}
- **Attack Type**: {incident_data.get('attack_type', 'Unknown')}
- **Source IP**: {incident_data.get('source_ip', 'Unknown')}
- **Severity**: {incident_data.get('severity', 'Unknown')}
- **Action Taken**: {incident_data.get('action_taken', 'Unknown')}
- **Outcome**: {incident_data.get('outcome', 'Unknown')}
- **LLM Reasoning**: {incident_data.get('llm_reasoning', 'Not available')[:200]}...
""")
    
    return "\n".join(formatted)


def format_statistics_for_prompt(stats: Dict[str, Any]) -> str:
    """Format statistics dictionary as JSON for prompt."""
    return json.dumps(stats, indent=2, default=str)


def create_analysis_prompt(
    statistics: Dict[str, Any],
    timestamp: str,
    time_window_seconds: int = 3600
) -> str:
    """Create a formatted analysis prompt."""
    return ANALYSIS_PROMPT.format(
        timestamp=timestamp,
        time_window_seconds=time_window_seconds,
        statistics_json=format_statistics_for_prompt(statistics)
    )


def create_historical_comparison_prompt(
    current_situation: str,
    similar_incidents: List[Dict[str, Any]],
    timestamp: str
) -> str:
    """Create a formatted historical comparison prompt."""
    return HISTORICAL_COMPARISON_PROMPT.format(
        timestamp=timestamp,
        current_situation=current_situation,
        similar_incidents_formatted=format_incidents_for_prompt(similar_incidents)
    )


def create_validation_prompt(
    proposed_change: Dict[str, Any],
    current_state: Dict[str, Any],
    timestamp: str,
    max_threshold_change: float = 0.5
) -> str:
    """Create a formatted validation prompt."""
    return VALIDATION_PROMPT.format(
        timestamp=timestamp,
        proposed_change_json=json.dumps(proposed_change, indent=2, default=str),
        current_state_json=json.dumps(current_state, indent=2, default=str),
        max_threshold_change=max_threshold_change
    )


def create_reasoning_prompt(
    decision_summary: str,
    analysis_results: str,
    historical_comparison: str,
    proposed_changes: str,
    timestamp: str
) -> str:
    """Create a formatted reasoning prompt."""
    return REASONING_PROMPT.format(
        timestamp=timestamp,
        decision_summary=decision_summary,
        analysis_results=analysis_results,
        historical_comparison=historical_comparison,
        proposed_changes=proposed_changes
    )
