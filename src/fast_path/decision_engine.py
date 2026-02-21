"""
Deterministic Decision Engine for the fast-path firewall.

Key features:
- Strict rule hierarchy (BLOCK > RATE_LIMIT > ALERT > ALLOW)
- Policy modes with validated thresholds
- Ensemble-aware boosts when both models agree
- Protocol whitelist for bypassing ML on trusted traffic
- Port-specific thresholds for fine-grained control
- Progressive action enforcement with violation tracking
- Compatibility helpers for legacy EnsemblePrediction inputs
"""
import time
from typing import Dict, Optional, Any, List, TYPE_CHECKING
from dataclasses import dataclass
from enum import Enum, auto
from collections import defaultdict

import numpy as np
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

if TYPE_CHECKING:
    from .ml_engine import EnsemblePrediction


class Action(Enum):
    """Firewall actions, ordered by severity."""
    ALLOW = auto()
    ALERT = auto()
    RATE_LIMIT = auto()
    BLOCK = auto()

    def __lt__(self, other: "Action") -> bool:
        return self.value < other.value

    def __le__(self, other: "Action") -> bool:
        return self.value <= other.value


@dataclass
class DecisionMetrics:
    """Metrics used in decision making."""
    xgb_confidence: float
    xgb_prediction: int
    ae_mse: float
    ae_threshold: float
    ae_mse_ratio: float  # mse / threshold

    def __str__(self) -> str:
        return (
            f"XGB(pred={self.xgb_prediction}, conf={self.xgb_confidence:.3f}), "
            f"AE(mse={self.ae_mse:.6f}, ratio={self.ae_mse_ratio:.2f}x)"
        )


@dataclass
class Decision:
    """
    Decision result with full context.

    The metrics field is optional to preserve backward compatibility with
    earlier callers that constructed Decision objects manually.
    """
    action: Action
    reason: str
    rule_triggered: str = "UNSPECIFIED"
    confidence: float = 0.0
    metrics: Optional[DecisionMetrics] = None
    secondary_action: Optional[Action] = None
    attack_type: str = "unknown"
    severity: int = 1
    decision_time_us: float = 0.0

    def __post_init__(self) -> None:
        if self.metrics is None:
            self.metrics = DecisionMetrics(
                xgb_confidence=0.0,
                xgb_prediction=0,
                ae_mse=0.0,
                ae_threshold=0.0,
                ae_mse_ratio=0.0,
            )

    @property
    def xgboost_prediction(self) -> int:
        return self.metrics.xgb_prediction

    @property
    def xgboost_confidence(self) -> float:
        return self.metrics.xgb_confidence

    @property
    def autoencoder_mse(self) -> float:
        return self.metrics.ae_mse

    @property
    def autoencoder_is_anomaly(self) -> bool:
        return self.metrics.ae_mse_ratio >= 1.0 if self.metrics else False

    def to_dict(self) -> Dict[str, Any]:
        metrics = self.metrics or DecisionMetrics(0.0, 0, 0.0, 0.0, 0.0)
        return {
            "action": self.action.name,
            "secondary_action": self.secondary_action.name if self.secondary_action else None,
            "reason": self.reason,
            "rule_triggered": self.rule_triggered,
            "confidence": self.confidence,
            "xgboost_prediction": metrics.xgb_prediction,
            "xgboost_confidence": metrics.xgb_confidence,
            "autoencoder_mse": metrics.ae_mse,
            "autoencoder_mse_ratio": metrics.ae_mse_ratio,
            "attack_type": self.attack_type,
            "severity": self.severity,
            "decision_time_us": self.decision_time_us,
        }


class PolicyMode(Enum):
    """Operating modes with different sensitivity levels."""
    PERMISSIVE = "permissive"
    BALANCED = "balanced"
    STRICT = "strict"
    MONITOR_ONLY = "monitor_only"


@dataclass
class ThresholdConfig:
    """
    Validated threshold configuration.

    Hierarchy (least -> most severe):
      XGB alert < XGB rate_limit < XGB block
      AE alert < AE rate_limit < AE block
    """
    xgb_alert_min: float = 0.30
    xgb_rate_limit_min: float = 0.60
    xgb_block_min: float = 0.85

    ae_alert_min: float = 1.2
    ae_rate_limit_min: float = 2.0
    ae_block_min: float = 4.0

    ae_base_threshold: float = 0.005591
    ensemble_boost: float = 0.15

    def __post_init__(self) -> None:
        assert 0 <= self.xgb_alert_min < self.xgb_rate_limit_min < self.xgb_block_min <= 1.0, (
            "XGBoost thresholds must satisfy 0 <= alert < rate_limit < block <= 1"
        )
        assert 1.0 <= self.ae_alert_min < self.ae_rate_limit_min < self.ae_block_min, (
            "Autoencoder thresholds must satisfy 1 <= alert < rate_limit < block"
        )
        assert 0 <= self.ensemble_boost < 0.5, "Ensemble boost must be in [0, 0.5)"

    @classmethod
    def from_mode(cls, mode: PolicyMode) -> "ThresholdConfig":
        if mode == PolicyMode.PERMISSIVE:
            return cls(
                xgb_alert_min=0.40,
                xgb_rate_limit_min=0.70,
                xgb_block_min=0.90,
                ae_alert_min=1.5,
                ae_rate_limit_min=3.0,
                ae_block_min=5.0,
                ensemble_boost=0.10,
            )
        if mode == PolicyMode.STRICT:
            return cls(
                xgb_alert_min=0.20,
                xgb_rate_limit_min=0.50,
                xgb_block_min=0.75,
                ae_alert_min=1.1,
                ae_rate_limit_min=1.5,
                ae_block_min=2.5,
                ensemble_boost=0.20,
            )
        if mode == PolicyMode.MONITOR_ONLY:
            return cls(
                xgb_alert_min=0.30,
                xgb_rate_limit_min=0.60,
                xgb_block_min=0.85,
                ae_alert_min=1.2,
                ae_rate_limit_min=2.0,
                ae_block_min=4.0,
                ensemble_boost=0.0,
            )
        return cls()  # BALANCED default


class DecisionEngine:
    """
    Deterministic decision engine with clear, testable rules.

    Steps:
      1. Check protocol whitelist (bypass ML entirely).
      2. Compute metrics from model outputs.
      3. Detect ensemble agreement.
      4. Apply port-specific thresholds if available.
      5. Apply rules in order: BLOCK -> RATE_LIMIT -> ALERT -> ALLOW.
      6. Apply progressive action enforcement based on violation history.
      7. Enforce capability limits and monitor-only adjustments.
    """

    def __init__(
        self,
        policy_mode: PolicyMode = PolicyMode.BALANCED,
        thresholds: Optional[ThresholdConfig] = None,
        enable_ensemble_boost: bool = True,
        enable_blocking: bool = True,
        enable_rate_limiting: bool = True,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.policy_mode = policy_mode
        self.thresholds = thresholds or ThresholdConfig.from_mode(policy_mode)
        self.enable_ensemble_boost = enable_ensemble_boost
        self.enable_blocking = enable_blocking
        self.enable_rate_limiting = enable_rate_limiting

        config = config or {}
        self.protocol_whitelist = self._load_protocol_whitelist(config)
        self.port_thresholds = self._load_port_thresholds(config)
        self.progressive_action = self._load_progressive_config(config)

        self._ip_violations: Dict[str, List[float]] = defaultdict(list)
        self._ip_block_count: Dict[str, int] = defaultdict(int)

        self._decision_counts: Dict[Action, int] = {a: 0 for a in Action}
        self._rule_counts: Dict[str, int] = {}
        self._decision_times: List[float] = []
        self._max_times = 1000
        
        self.console = Console()
        self.enable_rich_logging = config.get('logging', {}).get('enable_rich_display', False)

    def decide(
        self,
        xgb_prediction: int,
        xgb_confidence: float,
        ae_mse: float,
        ae_threshold: Optional[float] = None,
        src_ip: Optional[str] = None,
        dst_port: Optional[int] = None,
        protocol: Optional[str] = None,
        is_established: bool = False,
    ) -> Decision:
        """
        Make a decision given individual model outputs and flow context.
        
        Args:
            ae_threshold: Optional MSE threshold. If None, uses self.thresholds.ae_base_threshold
                         from config. This allows the config to override model-trained thresholds.
        """
        start_time = time.perf_counter()
        
        if self._is_whitelisted(dst_port, protocol, is_established):
            decision = Decision(
                action=Action.ALLOW,
                reason=f"Whitelisted protocol (port={dst_port}, proto={protocol})",
                rule_triggered="WHITELIST_PROTOCOL",
                confidence=1.0,
                severity=1,
            )
            decision.decision_time_us = (time.perf_counter() - start_time) * 1_000_000
            self._decision_counts[decision.action] += 1
            self._rule_counts[decision.rule_triggered] = self._rule_counts.get(decision.rule_triggered, 0) + 1
            return decision
        
        ae_threshold = ae_threshold or self.thresholds.ae_base_threshold
        ae_mse_ratio = ae_mse / ae_threshold if ae_threshold > 0 else 0.0
        metrics = DecisionMetrics(
            xgb_confidence=xgb_confidence,
            xgb_prediction=xgb_prediction,
            ae_mse=ae_mse,
            ae_threshold=ae_threshold,
            ae_mse_ratio=ae_mse_ratio,
        )

        xgb_threat = xgb_prediction == 1 and xgb_confidence >= self.thresholds.xgb_alert_min
        ae_threat = ae_mse_ratio >= self.thresholds.ae_alert_min
        ensemble_agreement = xgb_threat and ae_threat

        active_thresholds = self._get_port_specific_thresholds(dst_port, ensemble_agreement)
        
        decision = self._apply_rules(metrics, active_thresholds, ensemble_agreement)
        
        if src_ip and self.progressive_action['enabled']:
            decision = self._apply_progressive_action(src_ip, decision)
        
        decision = self._apply_capability_limits(decision)

        if self.policy_mode == PolicyMode.MONITOR_ONLY and decision.action in {Action.BLOCK, Action.RATE_LIMIT}:
            decision.secondary_action = decision.action
            decision.action = Action.ALERT
            decision.reason = f"[MONITOR MODE] Would have: {decision.secondary_action.name}. {decision.reason}"

        decision.decision_time_us = (time.perf_counter() - start_time) * 1_000_000
        self._decision_counts[decision.action] += 1
        self._rule_counts[decision.rule_triggered] = self._rule_counts.get(decision.rule_triggered, 0) + 1
        if len(self._decision_times) < self._max_times:
            self._decision_times.append(decision.decision_time_us)
            self._decision_counter = getattr(self, '_decision_counter', 0) + 1
        else:
            if not hasattr(self, '_decision_counter'):
                self._decision_counter = self._max_times
            idx = self._decision_counter % self._max_times
            self._decision_times[idx] = decision.decision_time_us
            self._decision_counter += 1
        
        if self.enable_rich_logging:
            if decision.action == Action.ALLOW:
                if not hasattr(self, '_allow_display_counter'):
                    self._allow_display_counter = 0
                self._allow_display_counter += 1
                if self._allow_display_counter % 10 == 1:  # Show 1st, 11th, 21st, etc.
                    self._display_decision_rich(
                        decision, metrics, active_thresholds, 
                        src_ip, dst_port, protocol, ensemble_agreement
                    )
            else:
                self._display_decision_rich(
                    decision, metrics, active_thresholds, 
                    src_ip, dst_port, protocol, ensemble_agreement
                )
        
        return decision

    def decide_from_ensemble(self, prediction: "EnsemblePrediction") -> Decision:
        """
        Compatibility wrapper for legacy EnsemblePrediction objects.
        
        NOTE: We DO NOT pass prediction.autoencoder.threshold to decide() because
        that value comes from the trained model (0.005591). Instead, we let decide()
        use self.thresholds.ae_base_threshold from the config (0.08).
        This allows runtime threshold tuning without retraining.
        """
        return self.decide(
            xgb_prediction=prediction.xgboost.prediction,
            xgb_confidence=prediction.xgboost.confidence,
            ae_mse=prediction.autoencoder.mse,
        )

    def _display_decision_rich(
        self,
        decision: Decision,
        metrics: DecisionMetrics,
        thresholds: ThresholdConfig,
        src_ip: Optional[str],
        dst_port: Optional[int],
        protocol: Optional[str],
        ensemble_agreement: bool,
    ) -> None:
        """Display decision details using rich formatting."""
        action_colors = {
            Action.ALLOW: "green",
            Action.ALERT: "yellow",
            Action.RATE_LIMIT: "orange1",
            Action.BLOCK: "red",
        }
        color = action_colors.get(decision.action, "white")
        
        table = Table(title=f"[bold {color}]Decision: {decision.action.name}[/bold {color}]", 
                     show_header=True, header_style="bold cyan")
        table.add_column("Metric", style="cyan", width=25)
        table.add_column("Value", style="white", width=20)
        table.add_column("Threshold", style="yellow", width=20)
        table.add_column("Status", justify="center", width=15)
        
        if src_ip or dst_port or protocol:
            table.add_row(
                "[bold]Flow Context[/bold]",
                f"IP: {src_ip or 'N/A'}\nPort: {dst_port or 'N/A'}\nProto: {protocol or 'N/A'}",
                "",
                ""
            )
            table.add_section()
        
        xgb_pred_text = "ATTACK" if metrics.xgb_prediction == 1 else "BENIGN"
        xgb_pred_color = "red" if metrics.xgb_prediction == 1 else "green"
        table.add_row(
            "XGBoost Prediction",
            f"[{xgb_pred_color}]{xgb_pred_text}[/{xgb_pred_color}]",
            "-",
            ""
        )
        
        conf_status = ""
        if metrics.xgb_prediction == 1:
            if metrics.xgb_confidence >= thresholds.xgb_block_min:
                conf_status = "[red]⚠ BLOCK[/red]"
            elif metrics.xgb_confidence >= thresholds.xgb_rate_limit_min:
                conf_status = "[orange1]⚡ RATE_LIMIT[/orange1]"
            elif metrics.xgb_confidence >= thresholds.xgb_alert_min:
                conf_status = "[yellow]ℹ ALERT[/yellow]"
            else:
                conf_status = "[green]✓ Below[/green]"
        else:
            conf_status = "[cyan]→ Benign (XGB not detecting threat)[/cyan]"
        
        table.add_row(
            "XGBoost Confidence",
            f"{metrics.xgb_confidence:.4f}",
            f"Alert: {thresholds.xgb_alert_min:.2f}\nRate: {thresholds.xgb_rate_limit_min:.2f}\nBlock: {thresholds.xgb_block_min:.2f}",
            conf_status
        )
        
        table.add_section()
        
        table.add_row(
            "Autoencoder MSE",
            f"{metrics.ae_mse:.6f}",
            f"Base: {metrics.ae_threshold:.6f}",
            ""
        )
        
        ae_status = ""
        if metrics.ae_mse_ratio >= thresholds.ae_block_min:
            ae_status = "[red]⚠ BLOCK[/red]"
        elif metrics.ae_mse_ratio >= thresholds.ae_rate_limit_min:
            ae_status = "[orange1]⚡ RATE_LIMIT[/orange1]"
        elif metrics.ae_mse_ratio >= thresholds.ae_alert_min:
            ae_status = "[yellow]ℹ ALERT[/yellow]"
        else:
            ae_status = "[green]✓ Normal[/green]"
        
        table.add_row(
            "Autoencoder MSE Ratio",
            f"{metrics.ae_mse_ratio:.2f}x",
            f"Alert: {thresholds.ae_alert_min:.1f}x\nRate: {thresholds.ae_rate_limit_min:.1f}x\nBlock: {thresholds.ae_block_min:.1f}x",
            ae_status
        )
        
        table.add_section()
        
        ensemble_text = "[green]✓ YES[/green]" if ensemble_agreement else "[dim]✗ No[/dim]"
        boost_text = f"(boost: -{thresholds.ensemble_boost:.2f})" if ensemble_agreement and self.enable_ensemble_boost else ""
        table.add_row(
            "Ensemble Agreement",
            f"{ensemble_text} {boost_text}",
            "",
            ""
        )
        
        table.add_section()
        
        table.add_row(
            "[bold]Rule Triggered[/bold]",
            f"[bold {color}]{decision.rule_triggered}[/bold {color}]",
            "",
            ""
        )
        table.add_row(
            "Confidence",
            f"{decision.confidence:.4f}",
            "",
            ""
        )
        table.add_row(
            "Severity",
            f"{decision.severity}/5",
            "",
            ""
        )
        table.add_row(
            "Decision Time",
            f"{decision.decision_time_us:.2f} µs",
            "",
            ""
        )
        
        reason_panel = Panel(
            decision.reason,
            title="[bold]Reason[/bold]",
            border_style=color,
            expand=False
        )
        
        self.console.print("\n")
        self.console.print(table)
        self.console.print(reason_panel)
        
        if metrics.xgb_prediction == 0 and decision.action in {Action.BLOCK, Action.RATE_LIMIT}:
            warning_text = Text()
            warning_text.append("⚠️  WARNING: ", style="bold yellow")
            warning_text.append("XGBoost says BENIGN but Autoencoder detects anomaly.\n\n", style="yellow")
            warning_text.append("This means:\n", style="yellow")
            warning_text.append("  • XGBoost: Traffic doesn't match known attack patterns (pred=0, conf=", style="dim yellow")
            warning_text.append(f"{metrics.xgb_confidence:.4f}", style="cyan")
            warning_text.append(")\n", style="dim yellow")
            warning_text.append("  • Autoencoder: Traffic differs from normal baseline (MSE=", style="dim yellow")
            warning_text.append(f"{metrics.ae_mse:.6f}", style="cyan")
            warning_text.append(", ratio=", style="dim yellow")
            warning_text.append(f"{metrics.ae_mse_ratio:.2f}x", style="cyan")
            warning_text.append(")\n\n", style="dim yellow")
            warning_text.append("Recommended actions:\n", style="yellow")
            warning_text.append(f"  1. If seeing many false positives: Raise ae_rate_limit_min to 7.0 and ae_block_min to 10.0\n", style="dim yellow")
            warning_text.append(f"  2. Monitor for 24h to see if this is normal traffic pattern variance\n", style="dim yellow")
            warning_text.append(f"  3. If XGBoost never detects attacks: Retrain on current traffic + attack samples\n", style="dim yellow")
            warning_panel = Panel(warning_text, border_style="yellow", title="[yellow]XGBoost Not Participating[/yellow]", expand=False)
            self.console.print(warning_panel)
        
        self.console.print("[dim]" + "─" * 80 + "[/dim]\n")
    def display_stats_rich(self) -> None:
        """Display statistics summary using rich formatting."""
        stats = self.get_stats()
        
        table = Table(title="[bold cyan]Decision Engine Statistics[/bold cyan]", 
                     show_header=True, header_style="bold magenta")
        table.add_column("Metric", style="cyan", width=30)
        table.add_column("Value", style="white", width=40)
        
        table.add_row("Policy Mode", f"[bold]{stats['policy_mode'].upper()}[/bold]")
        table.add_row("Total Decisions", f"{stats['total_decisions']:,}")
        table.add_row("Avg Decision Time", f"{stats['avg_decision_time_us']:.2f} µs")
        table.add_row("Max Decision Time", f"{stats['max_decision_time_us']:.2f} µs")
        
        table.add_section()
        
        action_counts = stats['action_counts']
        action_pcts = stats['action_percentages']
        for action in ['BLOCK', 'RATE_LIMIT', 'ALERT', 'ALLOW']:
            count = action_counts.get(action, 0)
            pct = action_pcts.get(action, 0)
            color = {"BLOCK": "red", "RATE_LIMIT": "orange1", "ALERT": "yellow", "ALLOW": "green"}[action]
            table.add_row(
                f"{action}",
                f"[{color}]{count:,} ({pct:.1f}%)[/{color}]"
            )
        
        table.add_section()
        
        rule_counts = stats['rule_counts']
        if rule_counts:
            sorted_rules = sorted(rule_counts.items(), key=lambda x: x[1], reverse=True)[:5]
            table.add_row("[bold]Top 5 Rules[/bold]", "")
            for rule, count in sorted_rules:
                table.add_row(f"  {rule}", f"{count:,}")
        
        table.add_section()
        
        caps = stats['capabilities']
        table.add_row("Blocking Enabled", "✓ Yes" if caps['blocking_enabled'] else "✗ No")
        table.add_row("Rate Limiting Enabled", "✓ Yes" if caps['rate_limiting_enabled'] else "✗ No")
        table.add_row("Ensemble Boost Enabled", "✓ Yes" if caps['ensemble_boost_enabled'] else "✗ No")
        
        self.console.print("\n")
        self.console.print(table)
        self.console.print("\n")
    def reset_stats(self) -> None:
        self._decision_counts = {a: 0 for a in Action}
        self._rule_counts.clear()
        self._decision_times.clear()

    def get_stats(self) -> Dict[str, Any]:
        total = sum(self._decision_counts.values())
        return {
            "policy_mode": self.policy_mode.value,
            "total_decisions": total,
            "action_counts": {a.name: c for a, c in self._decision_counts.items()},
            "action_percentages": {a.name: (c / total * 100) if total else 0 for a, c in self._decision_counts.items()},
            "rule_counts": dict(self._rule_counts),
            "avg_decision_time_us": np.mean(self._decision_times) if self._decision_times else 0.0,
            "max_decision_time_us": np.max(self._decision_times) if self._decision_times else 0.0,
            "capabilities": {
                "blocking_enabled": self.enable_blocking,
                "rate_limiting_enabled": self.enable_rate_limiting,
                "ensemble_boost_enabled": self.enable_ensemble_boost,
            },
            "thresholds": {
                "xgb": {
                    "alert": self.thresholds.xgb_alert_min,
                    "rate_limit": self.thresholds.xgb_rate_limit_min,
                    "block": self.thresholds.xgb_block_min,
                },
                "ae": {
                    "alert": self.thresholds.ae_alert_min,
                    "rate_limit": self.thresholds.ae_rate_limit_min,
                    "block": self.thresholds.ae_block_min,
                    "base_threshold": self.thresholds.ae_base_threshold,
                },
                "ensemble_boost": self.thresholds.ensemble_boost,
            },
        }

    def _load_protocol_whitelist(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Load protocol whitelist configuration."""
        policy_cfg = config.get("policy", {})
        return policy_cfg.get("protocol_whitelist", {"enabled": False, "rules": []})

    def _load_port_thresholds(self, config: Dict[str, Any]) -> Dict[int, Dict[str, float]]:
        """Load port-specific threshold overrides."""
        policy_cfg = config.get("policy", {})
        port_thresholds = policy_cfg.get("port_specific_thresholds", {})
        return {int(k): v for k, v in port_thresholds.items()}

    def _load_progressive_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Load progressive action configuration."""
        policy_cfg = config.get("policy", {})
        return policy_cfg.get("progressive_action", {
            "enabled": False,
            "violation_thresholds": {
                "alert_to_rate_limit": 10,
                "rate_limit_to_block": 5,
            },
            "time_windows": {
                "alert_window": 300,
                "rate_limit_window": 60,
            },
            "violation_decay": {
                "enabled": False,
                "half_life": 600,
            },
        })

    def _is_whitelisted(
        self,
        dst_port: Optional[int],
        protocol: Optional[str],
        is_established: bool,
    ) -> bool:
        """Check if traffic matches whitelist rules (bypass ML)."""
        if not self.protocol_whitelist.get('enabled'):
            return False
        
        if is_established:
            for rule in self.protocol_whitelist.get('rules', []):
                if rule.get('state') == 'established':
                    return True
        
        if dst_port is not None:
            for rule in self.protocol_whitelist.get('rules', []):
                if 'ports' in rule and dst_port in rule['ports']:
                    if 'protocol' in rule:
                        if protocol and protocol.lower() == rule['protocol'].lower():
                            return True
                    else:
                        return True
        
        return False

    def _get_port_specific_thresholds(
        self,
        dst_port: Optional[int],
        ensemble_agreement: bool,
    ) -> ThresholdConfig:
        """Get thresholds adjusted for specific port, with ensemble boost if applicable."""
        base_thresholds = self._get_active_thresholds(ensemble_agreement)
        
        if dst_port and dst_port in self.port_thresholds:
            custom = self.port_thresholds[dst_port]
            return ThresholdConfig(
                xgb_alert_min=custom.get('xgb_alert_min', base_thresholds.xgb_alert_min),
                xgb_rate_limit_min=custom.get('xgb_rate_limit_min', base_thresholds.xgb_rate_limit_min),
                xgb_block_min=custom.get('xgb_block_min', base_thresholds.xgb_block_min),
                ae_alert_min=custom.get('ae_alert_min', base_thresholds.ae_alert_min),
                ae_rate_limit_min=custom.get('ae_rate_limit_min', base_thresholds.ae_rate_limit_min),
                ae_block_min=custom.get('ae_block_min', base_thresholds.ae_block_min),
                ae_base_threshold=base_thresholds.ae_base_threshold,
                ensemble_boost=base_thresholds.ensemble_boost,
            )
        
        return base_thresholds

    def _apply_progressive_action(self, src_ip: str, decision: Decision) -> Decision:
        """Apply progressive response based on violation history."""
        now = time.time()
        
        window = self.progressive_action.get('time_windows', {}).get('alert_window', 300)
        self._ip_violations[src_ip] = [
            t for t in self._ip_violations[src_ip] 
            if now - t < window
        ]
        
        violation_count = len(self._ip_violations[src_ip])
        
        violation_thresholds = self.progressive_action.get('violation_thresholds', {})
        alert_to_rate_limit = violation_thresholds.get('alert_to_rate_limit', 10)
        rate_limit_to_block = violation_thresholds.get('rate_limit_to_block', 5)
        
        if decision.action == Action.ALERT:
            self._ip_violations[src_ip].append(now)
            
            if violation_count >= alert_to_rate_limit:
                decision.action = Action.RATE_LIMIT
                decision.reason = f"Escalated: {violation_count} alerts in {window}s. {decision.reason}"
                decision.rule_triggered = f"PROGRESSIVE_{decision.rule_triggered}"
        
        elif decision.action == Action.RATE_LIMIT:
            self._ip_violations[src_ip].append(now)
            
            if violation_count >= rate_limit_to_block:
                decision.action = Action.BLOCK
                decision.reason = f"Escalated: Persistent violations ({violation_count}). {decision.reason}"
                decision.rule_triggered = f"PROGRESSIVE_{decision.rule_triggered}"
        
        elif decision.action == Action.BLOCK:
            self._ip_block_count[src_ip] += 1
        
        return decision

    def _get_active_thresholds(self, ensemble_agreement: bool) -> ThresholdConfig:
        if not (ensemble_agreement and self.enable_ensemble_boost):
            return self.thresholds
        boost = self.thresholds.ensemble_boost
        return ThresholdConfig(
            xgb_alert_min=max(0.0, self.thresholds.xgb_alert_min - boost),
            xgb_rate_limit_min=max(0.0, self.thresholds.xgb_rate_limit_min - boost),
            xgb_block_min=max(0.0, self.thresholds.xgb_block_min - boost),
            ae_alert_min=max(1.0, self.thresholds.ae_alert_min - boost),
            ae_rate_limit_min=max(1.0, self.thresholds.ae_rate_limit_min - boost),
            ae_block_min=max(1.0, self.thresholds.ae_block_min - boost),
            ae_base_threshold=self.thresholds.ae_base_threshold,
            ensemble_boost=self.thresholds.ensemble_boost,
        )

    def _apply_rules(
        self,
        metrics: DecisionMetrics,
        thresholds: ThresholdConfig,
        ensemble: bool,
    ) -> Decision:
        if metrics.xgb_prediction == 1 and metrics.xgb_confidence >= thresholds.xgb_block_min:
            return Decision(
                action=Action.BLOCK,
                reason="XGBoost high-confidence attack detected",
                rule_triggered="B1_XGB_HIGH_CONF",
                confidence=metrics.xgb_confidence,
                metrics=metrics,
                attack_type="ml_classified_attack",
                severity=5,
            )

        if metrics.ae_mse_ratio >= thresholds.ae_block_min:
            return Decision(
                action=Action.BLOCK,
                reason=f"Severe anomaly detected ({metrics.ae_mse_ratio:.1f}x threshold)",
                rule_triggered="B2_AE_SEVERE",
                confidence=min(1.0, metrics.ae_mse_ratio / 10.0),
                metrics=metrics,
                attack_type="severe_anomaly",
                severity=5,
            )

        if (
            ensemble
            and metrics.xgb_prediction == 1
            and metrics.xgb_confidence >= thresholds.xgb_rate_limit_min
            and metrics.ae_mse_ratio >= thresholds.ae_rate_limit_min
        ):
            return Decision(
                action=Action.BLOCK,
                reason="Both models agree on significant threat",
                rule_triggered="B3_ENSEMBLE_STRONG",
                confidence=min(metrics.xgb_confidence, metrics.ae_mse_ratio / 5.0),
                metrics=metrics,
                attack_type="ensemble_detected_attack",
                severity=5,
            )

        if metrics.xgb_prediction == 1 and metrics.xgb_confidence >= thresholds.xgb_rate_limit_min:
            secondary = Action.ALERT if metrics.ae_mse_ratio >= thresholds.ae_alert_min else None
            return Decision(
                action=Action.RATE_LIMIT,
                reason="XGBoost medium-confidence attack detected",
                rule_triggered="R1_XGB_MEDIUM_CONF",
                confidence=metrics.xgb_confidence,
                metrics=metrics,
                secondary_action=secondary,
                attack_type="ml_classified_suspicious",
                severity=4 if secondary else 3,
            )

        if metrics.ae_mse_ratio >= thresholds.ae_rate_limit_min:
            secondary = Action.ALERT if metrics.xgb_prediction == 1 else None
            return Decision(
                action=Action.RATE_LIMIT,
                reason=f"Moderate anomaly detected ({metrics.ae_mse_ratio:.1f}x threshold)",
                rule_triggered="R2_AE_MODERATE",
                confidence=min(1.0, metrics.ae_mse_ratio / 5.0),
                metrics=metrics,
                secondary_action=secondary,
                attack_type="moderate_anomaly",
                severity=4 if secondary else 3,
            )

        if ensemble and metrics.xgb_prediction == 1 and metrics.xgb_confidence >= thresholds.xgb_alert_min:
            return Decision(
                action=Action.RATE_LIMIT,
                reason="Both models indicate potential threat",
                rule_triggered="R3_ENSEMBLE_WEAK",
                confidence=metrics.xgb_confidence * 0.8,
                metrics=metrics,
                secondary_action=Action.ALERT,
                attack_type="ensemble_suspicious",
                severity=3,
            )

        if metrics.xgb_prediction == 1 and metrics.xgb_confidence >= thresholds.xgb_alert_min:
            return Decision(
                action=Action.ALERT,
                reason="XGBoost low-confidence detection",
                rule_triggered="A1_XGB_LOW_CONF",
                confidence=metrics.xgb_confidence,
                metrics=metrics,
                attack_type="ml_classified_low_conf",
                severity=2,
            )

        if metrics.ae_mse_ratio >= thresholds.ae_alert_min:
            return Decision(
                action=Action.ALERT,
                reason=f"Mild anomaly detected ({metrics.ae_mse_ratio:.1f}x threshold)",
                rule_triggered="A2_AE_MILD",
                confidence=min(1.0, metrics.ae_mse_ratio / 3.0),
                metrics=metrics,
                attack_type="mild_anomaly",
                severity=2,
            )

        return Decision(
            action=Action.ALLOW,
            reason="No threat indicators detected",
            rule_triggered="DEFAULT_ALLOW",
            confidence=1.0
            - max(metrics.xgb_confidence if metrics.xgb_prediction == 1 else 0, metrics.ae_mse_ratio / 10.0),
            metrics=metrics,
            attack_type="none",
            severity=1,
        )

    def _apply_capability_limits(self, decision: Decision) -> Decision:
        if not self.enable_blocking and decision.action == Action.BLOCK:
            decision.secondary_action = Action.BLOCK
            decision.action = Action.RATE_LIMIT if self.enable_rate_limiting else Action.ALERT
            decision.reason = f"[BLOCKING DISABLED] {decision.reason}"

        if not self.enable_rate_limiting and decision.action == Action.RATE_LIMIT:
            decision.secondary_action = Action.RATE_LIMIT
            decision.action = Action.ALERT
            decision.reason = f"[RATE LIMITING DISABLED] {decision.reason}"

        return decision


def _coerce_policy_mode(mode_str: str) -> PolicyMode:
    try:
        return PolicyMode(mode_str.lower())
    except Exception:
        return PolicyMode.BALANCED


def _build_thresholds(policy_cfg: Dict[str, Any], decision_cfg: Dict[str, Any]) -> ThresholdConfig:
    thresh_cfg = policy_cfg.get("thresholds") or decision_cfg.get("thresholds")
    if thresh_cfg:
        return ThresholdConfig(
            xgb_alert_min=thresh_cfg.get("xgb_alert_min", 0.30),
            xgb_rate_limit_min=thresh_cfg.get("xgb_rate_limit_min", 0.60),
            xgb_block_min=thresh_cfg.get("xgb_block_min", 0.85),
            ae_alert_min=thresh_cfg.get("ae_alert_min", 1.2),
            ae_rate_limit_min=thresh_cfg.get("ae_rate_limit_min", 2.0),
            ae_block_min=thresh_cfg.get("ae_block_min", 4.0),
            ae_base_threshold=thresh_cfg.get("ae_base_threshold", 0.005591),
            ensemble_boost=thresh_cfg.get("ensemble_boost", 0.15),
        )

    legacy_base = decision_cfg.get("ae_anomaly_threshold", 0.005591)
    legacy_block_mult = decision_cfg.get("ae_block_multiplier", 4.0)
    return ThresholdConfig(
        xgb_alert_min=decision_cfg.get("xgb_alert_min", 0.30),
        xgb_rate_limit_min=decision_cfg.get("xgboost_rate_limit_threshold", 0.60),
        xgb_block_min=decision_cfg.get("xgboost_block_threshold", 0.85),
        ae_alert_min=decision_cfg.get("ae_alert_min", 1.2),
        ae_rate_limit_min=decision_cfg.get("ae_rate_limit_min", 2.0),
        ae_block_min=decision_cfg.get("ae_block_min", legacy_block_mult if legacy_block_mult >= 1 else 4.0),
        ae_base_threshold=legacy_base,
        ensemble_boost=decision_cfg.get("ensemble_boost", 0.15),
    )


def create_decision_engine_from_config(config: Dict[str, Any]) -> DecisionEngine:
    """
    Create a DecisionEngine from configuration.

    Supports the new policy.* structure while remaining tolerant of legacy
    decision.* keys for backward compatibility.
    """
    policy_cfg = config.get("policy", {})
    decision_cfg = config.get("decision", {})  # legacy
    actions_cfg = config.get("actions", {})

    mode_str = policy_cfg.get("mode") or decision_cfg.get("policy_mode", "balanced")
    policy_mode = _coerce_policy_mode(mode_str)
    thresholds = _build_thresholds(policy_cfg, decision_cfg)

    return DecisionEngine(
        policy_mode=policy_mode,
        thresholds=thresholds,
        enable_ensemble_boost=policy_cfg.get("enable_ensemble_boost", decision_cfg.get("enable_ensemble_boost", True)),
        enable_blocking=actions_cfg.get("blocking_enabled", True),
        enable_rate_limiting=actions_cfg.get("rate_limit", {}).get("enabled", True),
        config=config,  # Pass full config for protocol whitelist, port thresholds, etc.
    )


def create_decision_engine(config: Dict[str, Any]) -> DecisionEngine:
    """Alias for legacy callers."""
    return create_decision_engine_from_config(config)


if __name__ == "__main__":
    print("=" * 80)
    print("Testing DecisionEngine with Production Features")
    print("=" * 80)
    
    print("\n--- Test 1: Protocol Whitelist ---")
    test_config = {
        "policy": {
            "mode": "balanced",
            "enable_ensemble_boost": True,
            "protocol_whitelist": {
                "enabled": True,
                "rules": [
                    {"protocol": "tcp", "ports": [22], "action": "allow", "reason": "SSH"},
                    {"protocol": "udp", "ports": [53], "action": "allow", "reason": "DNS"},
                ]
            }
        },
        "actions": {
            "blocking_enabled": True,
            "rate_limit": {"enabled": True}
        }
    }
    
    engine = create_decision_engine_from_config(test_config)
    
    decision = engine.decide(
        xgb_prediction=1, xgb_confidence=0.99, ae_mse=0.05,
        ae_threshold=0.005591, dst_port=22, protocol="tcp"
    )
    print(f"SSH (port 22, high threat): {decision.action.name} - {decision.reason}")
    
    decision = engine.decide(
        xgb_prediction=1, xgb_confidence=0.99, ae_mse=0.05,
        ae_threshold=0.005591, dst_port=53, protocol="udp"
    )
    print(f"DNS (port 53, high threat): {decision.action.name} - {decision.reason}")
    
    decision = engine.decide(
        xgb_prediction=1, xgb_confidence=0.99, ae_mse=0.05,
        ae_threshold=0.005591, dst_port=8080, protocol="tcp"
    )
    print(f"HTTP Alt (port 8080, high threat): {decision.action.name} - {decision.reason}")
    
    print("\n--- Test 2: Port-Specific Thresholds ---")
    test_config['policy']['port_specific_thresholds'] = {
        80: {"xgb_block_min": 0.94, "ae_block_min": 10.0},
        23: {"xgb_block_min": 0.75, "ae_block_min": 3.0}
    }
    engine = create_decision_engine_from_config(test_config)
    
    decision = engine.decide(
        xgb_prediction=1, xgb_confidence=0.92, ae_mse=0.025,
        ae_threshold=0.005591, dst_port=80, protocol="tcp"
    )
    print(f"HTTP (port 80, conf=0.92): {decision.action.name} - {decision.reason}")
    
    decision = engine.decide(
        xgb_prediction=1, xgb_confidence=0.76, ae_mse=0.015,
        ae_threshold=0.005591, dst_port=23, protocol="tcp"
    )
    print(f"Telnet (port 23, conf=0.76): {decision.action.name} - {decision.reason}")
    
    print("\n--- Test 3: Progressive Action Escalation ---")
    test_config['policy']['progressive_action'] = {
        "enabled": True,
        "violation_thresholds": {
            "alert_to_rate_limit": 3,
            "rate_limit_to_block": 2
        },
        "time_windows": {
            "alert_window": 300,
            "rate_limit_window": 60
        }
    }
    engine = create_decision_engine_from_config(test_config)
    
    for i in range(5):
        decision = engine.decide(
            xgb_prediction=1, xgb_confidence=0.45, ae_mse=0.008,
            ae_threshold=0.005591, src_ip="192.168.1.100", dst_port=8080
        )
        print(f"  Attempt {i+1}: {decision.action.name} - {decision.rule_triggered}")
    
    print("\n--- Test 4: Policy Mode Comparison ---")
    for mode in PolicyMode:
        print(f"\n{mode.value.upper()}:")
        engine = DecisionEngine(policy_mode=mode)
        test_cases = [
            (1, 0.95, 0.025, "High conf attack + severe anomaly"),
            (1, 0.70, 0.012, "Medium conf attack + moderate anomaly"),
            (1, 0.40, 0.007, "Low conf attack + mild anomaly"),
        ]
        for xgb_pred, xgb_conf, ae_mse, desc in test_cases:
            decision = engine.decide(xgb_pred, xgb_conf, ae_mse, engine.thresholds.ae_base_threshold)
            print(f"  {desc:45s} -> {decision.action.name}")
    
    print("\n" + "=" * 80)
    stats = engine.get_stats()
    print(f"Total decisions: {stats['total_decisions']}")
    print(f"Action distribution: {stats['action_counts']}")
    print(f"Avg decision time: {stats['avg_decision_time_us']:.2f} µs")
