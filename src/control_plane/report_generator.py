"""Report generator for analysis results in HTML, Markdown, and JSON formats."""

import os
import json
import html
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class ReportConfig:
    """Configuration for report generation."""
    output_dir: str = "logs/control_plane/reports"
    include_llm_reasoning: bool = True
    include_visualizations: bool = True
    include_raw_data: bool = False
    formats: List[str] = None  # ["json", "markdown", "html"]
    max_history_cycles: int = 10
    
    def __post_init__(self):
        if self.formats is None:
            self.formats = ["json", "markdown", "html"]


class ReportGenerator:
    """
    Generates comprehensive reports from analysis results.
    
    Supports multiple output formats with LLM reasoning explanations.
    """
    
    def __init__(self, config: Optional[ReportConfig] = None):
        """Initialize the report generator."""
        self.config = config or ReportConfig()
        
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)
    
    def generate_report(
        self,
        result,  # AnalysisResult
        history: List = None,
        llm_engine = None
    ) -> Dict[str, str]:
        """
        Generate reports in configured formats.
        
        Args:
            result: AnalysisResult from analysis cycle
            history: List of previous AnalysisResults
            llm_engine: Optional LLMEngine for generating summaries
            
        Returns:
            Dictionary mapping format to file path
        """
        history = history or []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"report_{timestamp}"
        
        output_paths = {}
        
        if "json" in self.config.formats:
            path = self._generate_json_report(result, history, base_name)
            output_paths["json"] = path
        
        if "markdown" in self.config.formats:
            path = self._generate_markdown_report(result, history, base_name, llm_engine)
            output_paths["markdown"] = path
        
        if "html" in self.config.formats:
            path = self._generate_html_report(result, history, base_name, llm_engine)
            output_paths["html"] = path
        
        logger.info(f"Generated reports: {list(output_paths.keys())}")
        return output_paths
    
    def _generate_json_report(
        self,
        result,
        history: List,
        base_name: str
    ) -> str:
        """Generate JSON report."""
        report_data = {
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "report_type": "analysis_report",
                "cycle_number": result.cycle_number
            },
            "current_analysis": result.to_dict() if hasattr(result, 'to_dict') else asdict(result),
            "history_summary": {
                "cycles_included": len(history[-self.config.max_history_cycles:]),
                "threat_levels": [h.threat_level for h in history[-self.config.max_history_cycles:]],
                "total_changes_applied": sum(
                    len(h.applied_changes) for h in history[-self.config.max_history_cycles:]
                )
            }
        }
        
        if self.config.include_raw_data:
            report_data["history"] = [
                h.to_dict() if hasattr(h, 'to_dict') else asdict(h)
                for h in history[-self.config.max_history_cycles:]
            ]
        
        path = Path(self.config.output_dir) / f"{base_name}.json"
        with open(path, 'w') as f:
            json.dump(report_data, f, indent=2, default=str)
        
        return str(path)
    
    def _generate_markdown_report(
        self,
        result,
        history: List,
        base_name: str,
        llm_engine = None
    ) -> str:
        """Generate Markdown report."""
        lines = []
        
        lines.extend([
            "# Security Analysis Report",
            "",
            f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"**Cycle:** {result.cycle_number}",
            f"**Mode:** {'Dry Run' if result.dry_run else 'Live'}",
            "",
        ])
        
        lines.extend([
            "## Executive Summary",
            ""
        ])
        
        if llm_engine and self.config.include_llm_reasoning:
            summary = self._generate_executive_summary(result, llm_engine)
            lines.append(summary)
        else:
            lines.append(self._generate_basic_summary(result))
        
        lines.append("")
        
        threat_emoji = {
            "NORMAL": "🟢",
            "LOW": "🔵",
            "MEDIUM": "🟡",
            "HIGH": "🟠",
            "CRITICAL": "🔴",
            "ERROR": "⚫"
        }
        
        lines.extend([
            "## Threat Assessment",
            "",
            f"**Threat Level:** {threat_emoji.get(result.threat_level, '⚪')} {result.threat_level}",
            "",
            f"**Decision:** {result.decision}",
            "",
        ])
        
        stats = result.statistics
        lines.extend([
            "## Statistics Summary",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Total Alerts | {stats.get('total_alerts', 0)} |",
            f"| Block Rate | {stats.get('block_rate', 0):.2%} |",
            f"| Rate Limit Rate | {stats.get('rate_limit_rate', 0):.2%} |",
            f"| High Severity | {stats.get('high_severity_count', 0)} |",
            f"| Unique Source IPs | {stats.get('unique_source_ips', 0)} |",
            ""
        ])
        
        attack_types = stats.get("attack_type_distribution", {})
        if attack_types:
            lines.extend([
                "### Attack Types",
                "",
                "| Type | Count |",
                "|------|-------|"
            ])
            for attack_type, count in sorted(attack_types.items(), key=lambda x: -x[1])[:10]:
                lines.append(f"| {attack_type} | {count} |")
            lines.append("")
        
        if self.config.include_llm_reasoning:
            lines.extend([
                "## LLM Analysis",
                ""
            ])
            
            analysis = result.llm_reasoning.get("analysis", {})
            
            observations = analysis.get("key_observations", [])
            if observations:
                lines.extend([
                    "### Key Observations",
                    ""
                ])
                for obs in observations:
                    lines.append(f"- {obs}")
                lines.append("")
            
            reasoning_chain = result.llm_reasoning.get("reasoning_chain", [])
            if reasoning_chain:
                lines.extend([
                    "### Reasoning Chain",
                    ""
                ])
                for i, step in enumerate(reasoning_chain, 1):
                    lines.append(f"{i}. **{step.get('node', 'Step')}**: {step.get('summary', '')}")
                lines.append("")
        
        if result.applied_changes:
            lines.extend([
                "## Changes Applied",
                "",
                "| Action | Parameter | Old Value | New Value |",
                "|--------|-----------|-----------|-----------|"
            ])
            for change in result.applied_changes:
                lines.append(
                    f"| {change.get('action_type', '')} | "
                    f"{change.get('parameter', '')} | "
                    f"{change.get('old_value', '-')} | "
                    f"{change.get('new_value', '-')} |"
                )
            lines.append("")
        
        if result.similar_incidents_count > 0:
            lines.extend([
                "## Historical Context",
                "",
                f"Found **{result.similar_incidents_count}** similar historical incidents.",
                ""
            ])
            
            comparison = result.llm_reasoning.get("historical_comparison", {})
            if comparison:
                lines.extend([
                    "### Comparison with Past Incidents",
                    "",
                    comparison.get("summary", ""),
                    ""
                ])
        
        lines.extend([
            "## Performance",
            "",
            f"- **Total Duration:** {result.workflow_duration_ms:.0f}ms",
            ""
        ])
        
        if result.node_timings:
            lines.extend([
                "### Node Timings",
                "",
                "| Node | Duration (ms) |",
                "|------|---------------|"
            ])
            for node, timing in result.node_timings.items():
                lines.append(f"| {node} | {timing:.0f} |")
            lines.append("")
        
        if result.errors:
            lines.extend([
                "## Errors",
                ""
            ])
            for error in result.errors:
                lines.append(f"- ⚠️ {error}")
            lines.append("")
        
        lines.extend([
            "---",
            "",
            "*Report generated by Control Plane Agent*"
        ])
        
        path = Path(self.config.output_dir) / f"{base_name}.md"
        with open(path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))
        
        return str(path)
    
    def _generate_html_report(
        self,
        result,
        history: List,
        base_name: str,
        llm_engine = None
    ) -> str:
        """Generate HTML report with styling and visualizations."""
        
        threat_colors = {
            "NORMAL": "#28a745",
            "LOW": "#17a2b8",
            "MEDIUM": "#ffc107",
            "HIGH": "#fd7e14",
            "CRITICAL": "#dc3545",
            "ERROR": "#6c757d"
        }
        threat_color = threat_colors.get(result.threat_level, "#6c757d")
        
        if llm_engine and self.config.include_llm_reasoning:
            exec_summary = self._generate_executive_summary(result, llm_engine)
        else:
            exec_summary = self._generate_basic_summary(result)
        
        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Security Analysis Report - Cycle {result.cycle_number}</title>
    <style>
        :root {{
            --primary-color: #0d6efd;
            --success-color: #28a745;
            --warning-color: #ffc107;
            --danger-color: #dc3545;
            --dark-color: #343a40;
            --light-color: #f8f9fa;
            --threat-color: {threat_color};
        }}
        
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}
        
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            line-height: 1.6;
            color: #333;
            background-color: #f5f5f5;
        }}
        
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }}
        
        header {{
            background: linear-gradient(135deg, var(--dark-color), #495057);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 20px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        
        header h1 {{
            font-size: 2rem;
            margin-bottom: 10px;
        }}
        
        header .meta {{
            font-size: 0.9rem;
            opacity: 0.8;
        }}
        
        .threat-badge {{
            display: inline-block;
            background-color: var(--threat-color);
            color: white;
            padding: 8px 16px;
            border-radius: 20px;
            font-weight: bold;
            margin-top: 15px;
        }}
        
        .card {{
            background: white;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            margin-bottom: 20px;
            overflow: hidden;
        }}
        
        .card-header {{
            background: var(--light-color);
            padding: 15px 20px;
            border-bottom: 1px solid #e9ecef;
            font-weight: 600;
            font-size: 1.1rem;
        }}
        
        .card-body {{
            padding: 20px;
        }}
        
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
        }}
        
        .stat-item {{
            background: var(--light-color);
            padding: 15px;
            border-radius: 8px;
            text-align: center;
        }}
        
        .stat-value {{
            font-size: 2rem;
            font-weight: bold;
            color: var(--primary-color);
        }}
        
        .stat-label {{
            font-size: 0.9rem;
            color: #666;
        }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
        }}
        
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #e9ecef;
        }}
        
        th {{
            background: var(--light-color);
            font-weight: 600;
        }}
        
        tr:hover {{
            background-color: #f8f9fa;
        }}
        
        .observation-list {{
            list-style: none;
        }}
        
        .observation-list li {{
            padding: 10px 15px;
            border-left: 3px solid var(--primary-color);
            margin-bottom: 10px;
            background: var(--light-color);
            border-radius: 0 5px 5px 0;
        }}
        
        .reasoning-chain {{
            position: relative;
            padding-left: 30px;
        }}
        
        .reasoning-step {{
            position: relative;
            padding: 15px;
            background: var(--light-color);
            border-radius: 8px;
            margin-bottom: 15px;
        }}
        
        .reasoning-step::before {{
            content: attr(data-step);
            position: absolute;
            left: -30px;
            top: 15px;
            width: 25px;
            height: 25px;
            background: var(--primary-color);
            color: white;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.8rem;
            font-weight: bold;
        }}
        
        .reasoning-step .node-name {{
            font-weight: 600;
            color: var(--dark-color);
        }}
        
        .change-badge {{
            display: inline-block;
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 0.85rem;
            background: #e3f2fd;
            color: #1565c0;
        }}
        
        .performance-bar {{
            height: 20px;
            background: #e9ecef;
            border-radius: 10px;
            overflow: hidden;
            margin-top: 5px;
        }}
        
        .performance-fill {{
            height: 100%;
            background: var(--primary-color);
            border-radius: 10px;
            transition: width 0.3s;
        }}
        
        .summary-box {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
        }}
        
        .summary-box h3 {{
            margin-bottom: 15px;
        }}
        
        footer {{
            text-align: center;
            padding: 20px;
            color: #666;
            font-size: 0.9rem;
        }}
        
        @media (max-width: 768px) {{
            .stats-grid {{
                grid-template-columns: repeat(2, 1fr);
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🛡️ Security Analysis Report</h1>
            <div class="meta">
                <span>Cycle {result.cycle_number}</span> |
                <span>{result.timestamp}</span> |
                <span>{'Dry Run' if result.dry_run else 'Live Mode'}</span>
            </div>
            <div class="threat-badge">
                Threat Level: {result.threat_level}
            </div>
        </header>
        
        <div class="summary-box">
            <h3>📋 Executive Summary</h3>
            <p>{html.escape(exec_summary)}</p>
        </div>
        
        <!-- Statistics -->
        <div class="card">
            <div class="card-header">📊 Statistics Overview</div>
            <div class="card-body">
                <div class="stats-grid">
                    <div class="stat-item">
                        <div class="stat-value">{result.statistics.get('total_alerts', 0)}</div>
                        <div class="stat-label">Total Alerts</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">{result.statistics.get('block_rate', 0):.1%}</div>
                        <div class="stat-label">Block Rate</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">{result.statistics.get('high_severity_count', 0)}</div>
                        <div class="stat-label">High Severity</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">{result.statistics.get('unique_source_ips', 0)}</div>
                        <div class="stat-label">Unique Sources</div>
                    </div>
                </div>
            </div>
        </div>
        
        <!-- LLM Analysis -->
        {self._generate_llm_analysis_html(result)}
        
        <!-- Changes Applied -->
        {self._generate_changes_html(result)}
        
        <!-- Performance -->
        <div class="card">
            <div class="card-header">⚡ Performance Metrics</div>
            <div class="card-body">
                <p><strong>Total Duration:</strong> {result.workflow_duration_ms:.0f}ms</p>
                {self._generate_timing_bars_html(result)}
            </div>
        </div>
        
        <footer>
            <p>Generated by Control Plane Agent | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </footer>
    </div>
</body>
</html>"""
        
        path = Path(self.config.output_dir) / f"{base_name}.html"
        with open(path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        return str(path)
    
    def _generate_executive_summary(self, result, llm_engine) -> str:
        """Generate an executive summary using the LLM."""
        try:
            prompt = f"""Write a brief (2-3 sentences) executive summary for this security analysis:

Threat Level: {result.threat_level}
Total Alerts: {result.statistics.get('total_alerts', 0)}
Block Rate: {result.statistics.get('block_rate', 0):.1%}
Decision: {result.decision}
Changes Applied: {len(result.applied_changes)}

Key observations: {result.llm_reasoning.get('analysis', {}).get('key_observations', [])}

Write a clear, professional summary for security leadership."""
            
            response = llm_engine._call_llm_sync(prompt)
            
            if response.success:
                return response.content.strip()
        except Exception as e:
            logger.warning(f"Failed to generate LLM summary: {e}")
        
        return self._generate_basic_summary(result)
    
    def _generate_basic_summary(self, result) -> str:
        """Generate a basic summary without LLM."""
        total_alerts = result.statistics.get('total_alerts', 0)
        block_rate = result.statistics.get('block_rate', 0)
        
        if result.threat_level in ["CRITICAL", "HIGH"]:
            urgency = "requires immediate attention"
        elif result.threat_level == "MEDIUM":
            urgency = "warrants monitoring"
        else:
            urgency = "is within normal parameters"
        
        summary = (
            f"Analysis cycle {result.cycle_number} processed {total_alerts} alerts "
            f"with a {block_rate:.1%} block rate. "
            f"Threat level assessed as {result.threat_level}, which {urgency}. "
            f"Decision: {result.decision}. "
            f"{len(result.applied_changes)} configuration changes were applied."
        )
        
        return summary
    
    def _generate_llm_analysis_html(self, result) -> str:
        """Generate HTML for LLM analysis section."""
        if not self.config.include_llm_reasoning:
            return ""
        
        analysis = result.llm_reasoning.get("analysis", {})
        observations = analysis.get("key_observations", [])
        reasoning_chain = result.llm_reasoning.get("reasoning_chain", [])
        
        html_parts = ['<div class="card">']
        html_parts.append('<div class="card-header">🤖 LLM Analysis</div>')
        html_parts.append('<div class="card-body">')
        
        if observations:
            html_parts.append("<h4>Key Observations</h4>")
            html_parts.append('<ul class="observation-list">')
            for obs in observations:
                html_parts.append(f"<li>{html.escape(str(obs))}</li>")
            html_parts.append("</ul>")
        
        if reasoning_chain:
            html_parts.append("<h4>Reasoning Chain</h4>")
            html_parts.append('<div class="reasoning-chain">')
            for i, step in enumerate(reasoning_chain, 1):
                html_parts.append(f'''
                    <div class="reasoning-step" data-step="{i}">
                        <span class="node-name">{html.escape(str(step.get('node', 'Step')))}</span>:
                        {html.escape(str(step.get('summary', '')))}
                    </div>
                ''')
            html_parts.append("</div>")
        
        html_parts.append("</div></div>")
        return "\n".join(html_parts)
    
    def _generate_changes_html(self, result) -> str:
        """Generate HTML for changes section."""
        if not result.applied_changes:
            return """
            <div class="card">
                <div class="card-header">🔧 Configuration Changes</div>
                <div class="card-body">
                    <p>No changes applied in this cycle.</p>
                </div>
            </div>
            """
        
        rows = []
        for change in result.applied_changes:
            rows.append(f"""
                <tr>
                    <td><span class="change-badge">{html.escape(str(change.get('action_type', '')))}</span></td>
                    <td>{html.escape(str(change.get('parameter', '')))}</td>
                    <td>{html.escape(str(change.get('old_value', '-')))}</td>
                    <td>{html.escape(str(change.get('new_value', '-')))}</td>
                </tr>
            """)
        
        return f"""
        <div class="card">
            <div class="card-header">🔧 Configuration Changes ({len(result.applied_changes)} applied)</div>
            <div class="card-body">
                <table>
                    <thead>
                        <tr>
                            <th>Action</th>
                            <th>Parameter</th>
                            <th>Old Value</th>
                            <th>New Value</th>
                        </tr>
                    </thead>
                    <tbody>
                        {''.join(rows)}
                    </tbody>
                </table>
            </div>
        </div>
        """
    
    def _generate_timing_bars_html(self, result) -> str:
        """Generate HTML for timing bars visualization."""
        if not result.node_timings:
            return ""
        
        max_time = max(result.node_timings.values()) if result.node_timings else 1
        
        bars = []
        for node, timing in result.node_timings.items():
            pct = (timing / max_time) * 100 if max_time > 0 else 0
            bars.append(f"""
                <div style="margin-bottom: 10px;">
                    <span>{html.escape(node)}: {timing:.0f}ms</span>
                    <div class="performance-bar">
                        <div class="performance-fill" style="width: {pct}%"></div>
                    </div>
                </div>
            """)
        
        return "\n".join(bars)
    
    def generate_trend_report(
        self,
        history: List,
        llm_engine = None,
        period_hours: int = 24
    ) -> Dict[str, str]:
        """
        Generate a trend analysis report.
        
        Args:
            history: List of AnalysisResults
            llm_engine: Optional LLMEngine for analysis
            period_hours: Analysis period
            
        Returns:
            Dictionary mapping format to file path
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"trend_report_{timestamp}"
        
        threat_levels = [h.threat_level for h in history]
        total_alerts = sum(h.statistics.get('total_alerts', 0) for h in history)
        avg_block_rate = sum(h.statistics.get('block_rate', 0) for h in history) / max(len(history), 1)
        total_changes = sum(len(h.applied_changes) for h in history)
        
        if llm_engine:
            trend_summary = self._generate_trend_summary_llm(history, llm_engine, period_hours)
        else:
            trend_summary = self._generate_trend_summary_basic(history, period_hours)
        
        lines = [
            "# Trend Analysis Report",
            "",
            f"**Period:** Last {period_hours} hours",
            f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"**Cycles Analyzed:** {len(history)}",
            "",
            "## Summary",
            "",
            trend_summary,
            "",
            "## Key Metrics",
            "",
            f"- **Total Alerts Processed:** {total_alerts}",
            f"- **Average Block Rate:** {avg_block_rate:.2%}",
            f"- **Configuration Changes:** {total_changes}",
            "",
            "## Threat Level Distribution",
            "",
            "| Level | Count |",
            "|-------|-------|"
        ]
        
        from collections import Counter
        level_counts = Counter(threat_levels)
        for level, count in level_counts.most_common():
            lines.append(f"| {level} | {count} |")
        
        lines.extend([
            "",
            "---",
            "*Generated by Control Plane Agent*"
        ])
        
        path = Path(self.config.output_dir) / f"{base_name}.md"
        with open(path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))
        
        return {"markdown": str(path)}
    
    def _generate_trend_summary_llm(self, history: List, llm_engine, period_hours: int) -> str:
        """Generate trend summary using LLM."""
        try:
            data = {
                "cycles": len(history),
                "period_hours": period_hours,
                "threat_levels": [h.threat_level for h in history],
                "block_rates": [h.statistics.get('block_rate', 0) for h in history],
                "total_alerts": [h.statistics.get('total_alerts', 0) for h in history],
                "changes_applied": [len(h.applied_changes) for h in history]
            }
            
            prompt = f"""Analyze these security trends and provide a 3-4 sentence summary:

Data: {json.dumps(data)}

Consider:
- Overall trend direction (improving/degrading/stable)
- Notable patterns
- Recommendations for next steps"""
            
            response = llm_engine._call_llm_sync(prompt)
            
            if response.success:
                return response.content.strip()
        except Exception as e:
            logger.warning(f"Failed to generate LLM trend summary: {e}")
        
        return self._generate_trend_summary_basic(history, period_hours)
    
    def _generate_trend_summary_basic(self, history: List, period_hours: int) -> str:
        """Generate basic trend summary."""
        if not history:
            return f"No data available for the past {period_hours} hours."
        
        threat_levels = [h.threat_level for h in history]
        high_threat_count = sum(1 for t in threat_levels if t in ["HIGH", "CRITICAL"])
        
        if high_threat_count > len(history) * 0.5:
            trend = "elevated threat activity"
        elif high_threat_count > 0:
            trend = "occasional elevated threats"
        else:
            trend = "normal threat levels"
        
        return (
            f"Over the past {period_hours} hours, {len(history)} analysis cycles were completed. "
            f"The system observed {trend}. "
            f"Average block rate was {sum(h.statistics.get('block_rate', 0) for h in history) / len(history):.1%}."
        )
