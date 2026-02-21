import json
import yaml
import shutil
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Any, Optional
from filelock import FileLock

@dataclass
class ChangeResult:
    success: bool
    message: str
    backup_path: Optional[str] = None
    previous_value: Any = None
    new_value: Any = None

@dataclass
class PolicyState:
    blocked_ips: dict = field(default_factory=dict)
    rate_limited_ips: dict = field(default_factory=dict)
    monitoring_levels: dict = field(default_factory=dict)
    threshold_history: list = field(default_factory=list)
    pending_actions: list = field(default_factory=list)
    last_updated: str = ""

class ConfigManager:
    def __init__(self, config_dir: str = "configs", data_dir: str = "data/policies"):
        self.config_dir = Path(config_dir)
        self.data_dir = Path(data_dir)
        self.backup_dir = self.config_dir / "backups"
        
        self.fast_path_config = self.config_dir / "fast_path_config.yaml"
        self.policy_state_file = self.data_dir / "policy_state.json"
        self.blocklist_file = self.data_dir / "blocklist.json"
        self.rate_limits_file = self.data_dir / "rate_limits.json"
        
        self._ensure_directories()
        self._load_policy_state()
        
    def _ensure_directories(self):
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def _load_policy_state(self):
        if self.policy_state_file.exists():
            with open(self.policy_state_file, 'r') as f:
                data = json.load(f)
                self.policy_state = PolicyState(**data)
        else:
            self.policy_state = PolicyState()
            self._save_policy_state()
            
    def _save_policy_state(self):
        self.policy_state.last_updated = datetime.now().isoformat()
        with open(self.policy_state_file, 'w') as f:
            json.dump(asdict(self.policy_state), f, indent=2)

    # Pending action queue helpers -------------------------------------

    def get_pending_actions(self) -> list:
        """Return a shallow copy of queued pending actions."""
        return list(self.policy_state.pending_actions)

    def add_pending_actions(self, actions: list) -> None:
        """Append one or more pending actions and persist state."""
        if not actions:
            return
        self.policy_state.pending_actions.extend(actions)
        self._save_policy_state()

    def replace_pending_actions(self, actions: list) -> None:
        """Replace the pending action queue and persist state."""
        self.policy_state.pending_actions = list(actions) if actions else []
        self._save_policy_state()
            
    def _create_backup(self, file_path: Path) -> str:
        if not file_path.exists():
            return ""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = f"{file_path.stem}_{timestamp}{file_path.suffix}"
        backup_path = self.backup_dir / backup_name
        shutil.copy2(file_path, backup_path)
        self._cleanup_old_backups(file_path.stem)
        return str(backup_path)
        
    def _cleanup_old_backups(self, prefix: str, keep: int = 10):
        backups = sorted(
            [f for f in self.backup_dir.glob(f"{prefix}_*")],
            key=lambda x: x.stat().st_mtime,
            reverse=True
        )
        for old_backup in backups[keep:]:
            old_backup.unlink()
            
    def _load_yaml_config(self, file_path: Path) -> dict:
        lock_path = file_path.with_suffix('.lock')
        with FileLock(str(lock_path)):
            with open(file_path, 'r') as f:
                return yaml.safe_load(f) or {}
                
    def _save_yaml_config(self, file_path: Path, config: dict):
        lock_path = file_path.with_suffix('.lock')
        with FileLock(str(lock_path)):
            with open(file_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False, sort_keys=False)
                
    def apply_change(self, action_type: str, parameters: dict, reason: str = "") -> ChangeResult:
        handlers = {
            "threshold_change": self._apply_threshold_change,
            "block_ip": self._apply_block_ip,
            "unblock_ip": self._apply_unblock_ip,
            "rate_limit_ip": self._apply_rate_limit,
            "remove_rate_limit": self._apply_remove_rate_limit,
            "increase_monitoring": self._apply_monitoring_change,
            "decrease_monitoring": self._apply_monitoring_change,
        }
        
        handler = handlers.get(action_type)
        if not handler:
            return ChangeResult(
                success=False,
                message=f"Unknown action type: {action_type}"
            )
            
        try:
            result = handler(parameters, reason)
            if result.success:
                self._save_policy_state()
            return result
        except Exception as e:
            return ChangeResult(
                success=False,
                message=f"Error applying {action_type}: {str(e)}"
            )
            
    def _apply_threshold_change(self, parameters: dict, reason: str) -> ChangeResult:
        threshold_name = parameters.get("threshold_name")
        new_value = parameters.get("new_value")
        
        if threshold_name is None or new_value is None:
            return ChangeResult(
                success=False,
                message="Missing threshold_name or new_value"
            )
            
        threshold_mapping = {
            "policy_mode": ["policy", "mode"],
            "enable_ensemble_boost": ["policy", "enable_ensemble_boost"],
            "xgb_alert_min": ["policy", "thresholds", "xgb_alert_min"],
            "xgb_rate_limit_min": ["policy", "thresholds", "xgb_rate_limit_min"],
            "xgb_block_min": ["policy", "thresholds", "xgb_block_min"],
            "ae_alert_min": ["policy", "thresholds", "ae_alert_min"],
            "ae_rate_limit_min": ["policy", "thresholds", "ae_rate_limit_min"],
            "ae_block_min": ["policy", "thresholds", "ae_block_min"],
            "ae_base_threshold": ["policy", "thresholds", "ae_base_threshold"],
            "ensemble_boost": ["policy", "thresholds", "ensemble_boost"],
            "xgboost_block_threshold": ["policy", "thresholds", "xgb_block_min"],
            "xgboost_rate_limit_threshold": ["policy", "thresholds", "xgb_rate_limit_min"],
            "ae_anomaly_threshold": ["policy", "thresholds", "ae_base_threshold"],
            "ae_block_multiplier": ["policy", "thresholds", "ae_block_min"],
        }
        
        config_path = threshold_mapping.get(threshold_name)
        if not config_path:
            return ChangeResult(
                success=False,
                message=f"Unknown threshold: {threshold_name}"
            )
            
        if not self._validate_threshold(threshold_name, new_value):
            return ChangeResult(
                success=False,
                message=f"Invalid value {new_value} for {threshold_name}"
            )
            
        backup_path = self._create_backup(self.fast_path_config)
        config = self._load_yaml_config(self.fast_path_config)
        
        current = config
        for key in config_path[:-1]:
            current = current.setdefault(key, {})
        
        previous_value = current.get(config_path[-1])
        current[config_path[-1]] = new_value
        
        self._save_yaml_config(self.fast_path_config, config)
        
        self.policy_state.threshold_history.append({
            "threshold": threshold_name,
            "previous": previous_value,
            "new": new_value,
            "reason": reason,
            "timestamp": datetime.now().isoformat()
        })
        
        return ChangeResult(
            success=True,
            message=f"Updated {threshold_name}: {previous_value} -> {new_value}",
            backup_path=backup_path,
            previous_value=previous_value,
            new_value=new_value
        )
        
    def _validate_threshold(self, name: str, value: Any) -> bool:
        if name == "policy_mode":
            return isinstance(value, str) and value in {"permissive", "balanced", "strict", "monitor_only"}
        if name == "enable_ensemble_boost":
            return isinstance(value, bool)
        if name in {"xgb_alert_min", "xgb_rate_limit_min", "xgb_block_min"}:
            return isinstance(value, (int, float)) and 0.0 <= value <= 1.0
        if name in {"ae_alert_min", "ae_rate_limit_min", "ae_block_min"}:
            return isinstance(value, (int, float)) and value >= 1.0
        if name == "ae_base_threshold":
            return isinstance(value, (int, float)) and value > 0
        if name == "ensemble_boost":
            return isinstance(value, (int, float)) and 0.0 <= value < 0.5
        if isinstance(value, (int, float)):
            return True
        return False
        
    def _apply_block_ip(self, parameters: dict, reason: str) -> ChangeResult:
        ip = parameters.get("ip")
        duration = parameters.get("duration", "permanent")
        
        if not ip:
            return ChangeResult(success=False, message="Missing IP address")
            
        self.policy_state.blocked_ips[ip] = {
            "blocked_at": datetime.now().isoformat(),
            "duration": duration,
            "reason": reason
        }
        
        self._update_blocklist_file()
        
        return ChangeResult(
            success=True,
            message=f"Blocked IP {ip} ({duration})",
            new_value={"ip": ip, "duration": duration}
        )
        
    def _apply_unblock_ip(self, parameters: dict, reason: str) -> ChangeResult:
        ip = parameters.get("ip")
        
        if not ip:
            return ChangeResult(success=False, message="Missing IP address")
            
        if ip not in self.policy_state.blocked_ips:
            return ChangeResult(
                success=False,
                message=f"IP {ip} is not in blocklist"
            )
            
        previous = self.policy_state.blocked_ips.pop(ip)
        self._update_blocklist_file()
        
        return ChangeResult(
            success=True,
            message=f"Unblocked IP {ip}",
            previous_value=previous
        )
        
    def _apply_rate_limit(self, parameters: dict, reason: str) -> ChangeResult:
        ip = parameters.get("ip")
        limit = parameters.get("limit", 100)
        window = parameters.get("window", 60)
        
        if not ip:
            return ChangeResult(success=False, message="Missing IP address")
            
        self.policy_state.rate_limited_ips[ip] = {
            "limit": limit,
            "window": window,
            "applied_at": datetime.now().isoformat(),
            "reason": reason
        }
        
        self._update_rate_limits_file()
        
        return ChangeResult(
            success=True,
            message=f"Rate limited IP {ip}: {limit} requests per {window}s",
            new_value={"ip": ip, "limit": limit, "window": window}
        )
        
    def _apply_remove_rate_limit(self, parameters: dict, reason: str) -> ChangeResult:
        ip = parameters.get("ip")
        
        if not ip:
            return ChangeResult(success=False, message="Missing IP address")
            
        if ip not in self.policy_state.rate_limited_ips:
            return ChangeResult(
                success=False,
                message=f"IP {ip} has no rate limit"
            )
            
        previous = self.policy_state.rate_limited_ips.pop(ip)
        self._update_rate_limits_file()
        
        return ChangeResult(
            success=True,
            message=f"Removed rate limit for IP {ip}",
            previous_value=previous
        )
        
    def _apply_monitoring_change(self, parameters: dict, reason: str) -> ChangeResult:
        target = parameters.get("target", "global")
        level = parameters.get("level", "medium")
        
        valid_levels = ["low", "medium", "high", "critical"]
        if level not in valid_levels:
            return ChangeResult(
                success=False,
                message=f"Invalid monitoring level: {level}"
            )
            
        previous = self.policy_state.monitoring_levels.get(target)
        self.policy_state.monitoring_levels[target] = {
            "level": level,
            "updated_at": datetime.now().isoformat(),
            "reason": reason
        }
        
        return ChangeResult(
            success=True,
            message=f"Set monitoring for {target} to {level}",
            previous_value=previous,
            new_value={"target": target, "level": level}
        )
        
    def _update_blocklist_file(self):
        blocklist = {
            "blocked_ips": list(self.policy_state.blocked_ips.keys()),
            "details": self.policy_state.blocked_ips,
            "updated_at": datetime.now().isoformat()
        }
        with open(self.blocklist_file, 'w') as f:
            json.dump(blocklist, f, indent=2)
            
    def _update_rate_limits_file(self):
        rate_limits = {
            "rate_limited_ips": self.policy_state.rate_limited_ips,
            "updated_at": datetime.now().isoformat()
        }
        with open(self.rate_limits_file, 'w') as f:
            json.dump(rate_limits, f, indent=2)
            
    def get_current_thresholds(self) -> dict:
        config = self._load_yaml_config(self.fast_path_config)
        policy = config.get("policy", {})
        thresholds = policy.get("thresholds", {})
        return {
            "policy_mode": policy.get("mode"),
            "enable_ensemble_boost": policy.get("enable_ensemble_boost"),
            "xgb_alert_min": thresholds.get("xgb_alert_min"),
            "xgb_rate_limit_min": thresholds.get("xgb_rate_limit_min"),
            "xgb_block_min": thresholds.get("xgb_block_min"),
            "ae_alert_min": thresholds.get("ae_alert_min"),
            "ae_rate_limit_min": thresholds.get("ae_rate_limit_min"),
            "ae_block_min": thresholds.get("ae_block_min"),
            "ae_base_threshold": thresholds.get("ae_base_threshold"),
            "ensemble_boost": thresholds.get("ensemble_boost"),
        }
        
    def get_blocked_ips(self) -> list:
        return list(self.policy_state.blocked_ips.keys())
        
    def get_rate_limited_ips(self) -> dict:
        return self.policy_state.rate_limited_ips.copy()
        
    def rollback_last_threshold_change(self) -> ChangeResult:
        if not self.policy_state.threshold_history:
            return ChangeResult(
                success=False,
                message="No threshold changes to rollback"
            )
            
        last_change = self.policy_state.threshold_history[-1]
        
        result = self._apply_threshold_change(
            {
                "threshold_name": last_change["threshold"],
                "new_value": last_change["previous"]
            },
            reason=f"Rollback of change from {last_change['timestamp']}"
        )
        
        if result.success:
            self.policy_state.threshold_history.pop()
            self.policy_state.threshold_history.pop()
            self._save_policy_state()
            
        return result
