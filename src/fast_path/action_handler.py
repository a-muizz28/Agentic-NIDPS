"""
Firewall action execution - blocking, rate limiting, etc.
"""

import json
import time
import threading
import subprocess
import platform
from pathlib import Path
from typing import Dict, Optional, Any, List, Tuple, Set
from dataclasses import dataclass, field
from collections import defaultdict
from enum import Enum
import logging

from .decision_engine import Action, Decision


@dataclass
class TokenBucket:
    """Token bucket rate limiter."""
    tokens: float
    last_update: float
    rate: float = 100.0  # pps
    burst: float = 200.0
    
    def consume(self, count: int = 1) -> bool:
        """Try to consume tokens. Returns True if allowed."""
        now = time.time()
        elapsed = now - self.last_update
        self.tokens = min(self.burst, self.tokens + elapsed * self.rate)
        self.last_update = now
        if self.tokens >= count:
            self.tokens -= count
            return True
        return False


@dataclass
class ActionResult:
    """Result of action execution."""
    success: bool
    action: Action
    message: str = ""
    execution_time_us: float = 0.0
    blocked_ip: Optional[str] = None
    rate_limited: bool = False
    packets_queued: int = 0


class ActionHandler:
    """Executes firewall actions: ALLOW, BLOCK, RATE_LIMIT."""
    
    IPTABLES_CHAIN = "AGENTIC_IDS"
    
    def __init__(
        self,
        blocking_enabled: bool = False,
        use_iptables: bool = True,
        use_nftables: bool = False,
        use_raw_table: bool = True,
        use_tc: bool = False,
        interface: Optional[str] = None,
        block_duration: int = 3600,
        max_blocked_ips: int = 10000,
        rate_limit_enabled: bool = True,
        packets_per_second: float = 100.0,
        burst_size: float = 200.0,
        rate_limit_duration: int = 300,
        max_rate_limited_ips: int = 50000,
        policy_dir: str = "data/policies"
    ):
        self.blocking_enabled = blocking_enabled
        self.use_iptables = use_iptables
        self.use_nftables = use_nftables
        self.use_raw_table = use_raw_table
        self.use_tc = use_tc
        self.interface = interface
        self.block_duration = block_duration
        self.max_blocked_ips = max_blocked_ips
        self.rate_limit_enabled = rate_limit_enabled
        self.packets_per_second = packets_per_second
        self.burst_size = burst_size
        self.rate_limit_duration = rate_limit_duration
        self.max_rate_limited_ips = max_rate_limited_ips
        self.policy_dir = Path(policy_dir)
        
        self.is_linux = platform.system() == "Linux"
        self.is_windows = platform.system() == "Windows"
        
        self._blocklist_file = self.policy_dir / "blocklist.json"
        self._rate_limits_file = self.policy_dir / "rate_limits.json"
        self._policy_mtime: Dict[str, float] = {}
        
        self._blocked_ips: Dict[str, Tuple[float, float]] = {}
        self._blocked_ips_lock = threading.Lock()
        
        self._control_plane_blocked: Set[str] = set()
        self._control_plane_rate_limited: Dict[str, dict] = {}
        
        self._rate_limit_buckets: Dict[str, TokenBucket] = {}
        self._rate_limit_lock = threading.Lock()
        self._tc_filters: Dict[str, int] = {}
        self._tc_pref_counter = 100
        
        self._action_counts: Dict[Action, int] = defaultdict(int)
        self._action_times: Dict[Action, List[float]] = defaultdict(list)
        self._max_times = 1000
        
        self._packet_queues: Dict[str, List[Any]] = defaultdict(list)
        self._max_queue_size = 100
        
        self._logger = logging.getLogger("fast_path.action_handler")
        
        if self.is_linux and self.use_iptables and self.blocking_enabled:
            self._ensure_iptables_chain()
            if self.use_raw_table:
                self._ensure_iptables_raw_chain()
        if self.is_linux and self.use_nftables and self.blocking_enabled:
            self._ensure_nftables_chain()
        if self.is_linux and self.use_tc and self.rate_limit_enabled and self.interface:
            self._ensure_tc_ingress()
        
        self._sync_policies_from_files()
        
        self._running = True
        self._cleanup_thread = threading.Thread(
            target=self._cleanup_loop,
            daemon=True,
            name="ActionHandler-Cleanup"
        )
        self._cleanup_thread.start()
    
    def execute(
        self,
        decision: Decision,
        src_ip: str,
        dst_ip: str,
        packet: Optional[Any] = None
    ) -> ActionResult:
        """Execute the decided action (block, rate-limit, allow)."""
        start_time = time.perf_counter()
        
        action = decision.action
        
        if src_ip in ["127.0.0.1", "::1"]:
            action = Action.ALLOW

        if action == Action.ALLOW:
            result = self._handle_allow(src_ip)
        elif action == Action.BLOCK:
            result = self._handle_block(src_ip, decision.reason)
        elif action == Action.RATE_LIMIT:
            result = self._handle_rate_limit(src_ip, packet)
        elif action == Action.ALERT:
            result = ActionResult(success=True, action=action, message=f"Alert: {decision.reason}")
        else:
            result = ActionResult(success=False, action=action, message=f"Unknown action: {action}")
        
        result.execution_time_us = (time.perf_counter() - start_time) * 1_000_000
        self._action_counts[action] += 1
        if len(self._action_times[action]) >= self._max_times:
            self._action_times[action].pop(0)
        self._action_times[action].append(result.execution_time_us)
        
        return result
    
    def _handle_allow(self, src_ip: str) -> ActionResult:
        return ActionResult(success=True, action=Action.ALLOW, message="Allowed")
    
    def _handle_block(self, src_ip: str, reason: str) -> ActionResult:
        if src_ip in self._control_plane_blocked:
            return ActionResult(success=True, action=Action.BLOCK, message=f"Blocked by CP", blocked_ip=src_ip)
        
        now = time.time()
        expiry = now + self.block_duration if self.block_duration > 0 else float('inf')
        
        with self._blocked_ips_lock:
            if src_ip in self._blocked_ips:
                return ActionResult(success=True, action=Action.BLOCK, message="Already blocked", blocked_ip=src_ip)
            
            if len(self._blocked_ips) >= self.max_blocked_ips:
                oldest_ip = min(self._blocked_ips.keys(), key=lambda ip: self._blocked_ips[ip][0])
                del self._blocked_ips[oldest_ip]
            
            self._blocked_ips[src_ip] = (now, expiry)
        
        if self.blocking_enabled:
            self._apply_system_block(src_ip)
        
        return ActionResult(success=True, action=Action.BLOCK, message=f"Blocked: {reason}", blocked_ip=src_ip)
    
    def _handle_rate_limit(self, src_ip: str, packet: Optional[Any] = None) -> ActionResult:
        if not self.rate_limit_enabled:
            return ActionResult(success=True, action=Action.RATE_LIMIT, message="RL Disabled")
        
        with self._rate_limit_lock:
            if src_ip not in self._rate_limit_buckets:
                if len(self._rate_limit_buckets) >= self.max_rate_limited_ips:
                    oldest = min(self._rate_limit_buckets.keys(), key=lambda ip: self._rate_limit_buckets[ip].last_update)
                    del self._rate_limit_buckets[oldest]
                    if self.use_tc: self._remove_tc_rate_limit(oldest)
                
                self._rate_limit_buckets[src_ip] = TokenBucket(
                    tokens=self.burst_size, last_update=time.time(),
                    rate=self.packets_per_second, burst=self.burst_size
                )
                if self.use_tc: self._apply_tc_rate_limit(src_ip)
            
            bucket = self._rate_limit_buckets[src_ip]
            if bucket.consume(1):
                return ActionResult(success=True, action=Action.RATE_LIMIT, message="Allowed (RL)", rate_limited=False)
            else:
                return ActionResult(success=True, action=Action.RATE_LIMIT, message="Dropped (RL)", rate_limited=True)

    def _apply_system_block(self, ip: str) -> bool:
        try:
            if self.is_linux and self.use_iptables:
                if self.use_raw_table:
                    return self._apply_iptables_raw_block(ip)
                check = subprocess.run(["sudo", "iptables", "-C", self.IPTABLES_CHAIN, "-s", ip, "-j", "DROP"], capture_output=True)
                if check.returncode == 0: return True
                subprocess.run(["sudo", "iptables", "-A", self.IPTABLES_CHAIN, "-s", ip, "-j", "DROP"], timeout=5)
                return True
            return False
        except Exception:
            return False

    def _remove_system_block(self, ip: str) -> bool:
        try:
            if self.is_linux and self.use_iptables:
                if self.use_raw_table:
                    subprocess.run(["sudo", "iptables", "-t", "raw", "-D", f"{self.IPTABLES_CHAIN}_RAW", "-s", ip, "-j", "DROP"], capture_output=True)
                subprocess.run(["sudo", "iptables", "-D", self.IPTABLES_CHAIN, "-s", ip, "-j", "DROP"], capture_output=True)
                return True
            return False
        except Exception:
            return False

    def _ensure_iptables_chain(self) -> None:
        """Create chain and insert SAFETY WHITELIST rules."""
        try:
            subprocess.run(["sudo", "iptables", "-N", self.IPTABLES_CHAIN], capture_output=True)
            
            subprocess.run(["sudo", "iptables", "-F", self.IPTABLES_CHAIN], capture_output=True)

            subprocess.run(["sudo", "iptables", "-A", self.IPTABLES_CHAIN, "-p", "tcp", "--dport", "22", "-j", "RETURN"], check=True)
            subprocess.run(["sudo", "iptables", "-A", self.IPTABLES_CHAIN, "-p", "tcp", "--sport", "22", "-j", "RETURN"], check=True)
            
            subprocess.run(["sudo", "iptables", "-A", self.IPTABLES_CHAIN, "-m", "conntrack", "--ctstate", "ESTABLISHED,RELATED", "-j", "RETURN"], check=True)
            
            subprocess.run(["sudo", "iptables", "-C", "INPUT", "-j", self.IPTABLES_CHAIN], capture_output=True)
            if subprocess.run(["sudo", "iptables", "-C", "INPUT", "-j", self.IPTABLES_CHAIN], capture_output=True).returncode != 0:
                 subprocess.run(["sudo", "iptables", "-I", "INPUT", "-j", self.IPTABLES_CHAIN])
            
            if subprocess.run(["sudo", "iptables", "-C", "FORWARD", "-j", self.IPTABLES_CHAIN], capture_output=True).returncode != 0:
                 subprocess.run(["sudo", "iptables", "-I", "FORWARD", "-j", self.IPTABLES_CHAIN])
                 
            self._logger.info("Initialized IPTables with SSH Whitelist protection.")
            
        except Exception as e:
            self._logger.error(f"IPTables Init Error: {e}")

    def _ensure_iptables_raw_chain(self) -> None:
        """Create RAW chain with SAFETY WHITELIST."""
        chain = f"{self.IPTABLES_CHAIN}_RAW"
        try:
            subprocess.run(["sudo", "iptables", "-t", "raw", "-N", chain], capture_output=True)
            subprocess.run(["sudo", "iptables", "-t", "raw", "-F", chain], capture_output=True)
            
            subprocess.run(["sudo", "iptables", "-t", "raw", "-A", chain, "-p", "tcp", "--dport", "22", "-j", "RETURN"], check=True)
            subprocess.run(["sudo", "iptables", "-t", "raw", "-A", chain, "-p", "tcp", "--sport", "22", "-j", "RETURN"], check=True)
            
            if subprocess.run(["sudo", "iptables", "-t", "raw", "-C", "PREROUTING", "-j", chain], capture_output=True).returncode != 0:
                subprocess.run(["sudo", "iptables", "-t", "raw", "-I", "PREROUTING", "-j", chain])
                
        except Exception as e:
            self._logger.error(f"IPTables RAW Init Error: {e}")

    def _ensure_nftables_chain(self): pass
    def _apply_nftables_block(self, ip): return False
    def _remove_nftables_block(self, ip): return False
    
    def _apply_iptables_raw_block(self, ip: str) -> bool:
        chain = f"{self.IPTABLES_CHAIN}_RAW"
        try:
            check = subprocess.run(["sudo", "iptables", "-t", "raw", "-C", chain, "-s", ip, "-j", "DROP"], capture_output=True)
            if check.returncode == 0: return True
            subprocess.run(["sudo", "iptables", "-t", "raw", "-A", chain, "-s", ip, "-j", "DROP"], timeout=5)
            return True
        except Exception:
            return False
            return False
            
    def _remove_iptables_raw_block(self, ip: str) -> bool:
        chain = f"{self.IPTABLES_CHAIN}_RAW"
        try:
            subprocess.run(["sudo", "iptables", "-t", "raw", "-D", chain, "-s", ip, "-j", "DROP"], capture_output=True)
            return True
        except Exception:
            return False

    def _ensure_tc_ingress(self) -> None:
        """Create ingress qdisc on interface for TC rate limiting."""
        if not self.interface:
            return
        try:
            show = subprocess.run(
                ["sudo", "tc", "qdisc", "show", "dev", self.interface],
                capture_output=True,
                timeout=5
            )
            if b"ingress" not in show.stdout:
                subprocess.run(
                    ["sudo", "tc", "qdisc", "add", "dev", self.interface, "ingress"],
                    timeout=5,
                    capture_output=True
                )
                self._logger.info(f"Created TC ingress qdisc on {self.interface}")
        except Exception as e:
            self._logger.error(f"Failed to ensure tc ingress qdisc: {e}")

    def _apply_tc_rate_limit(self, ip: str, rate: Optional[float] = None, burst: Optional[float] = None) -> None:
        """Apply kernel-level rate limit using TC (Traffic Control)."""
        if not self.interface:
            return
        try:
            pref = self._tc_pref_counter
            self._tc_pref_counter += 1
            r = int(rate if rate is not None else self.packets_per_second)
            b = int(burst if burst is not None else self.burst_size)
            
            cmd = [
                "sudo", "tc", "filter", "add", "dev", self.interface, "ingress",
                "protocol", "ip", "pref", str(pref),
                "u32", "match", "ip", "src", ip,
                "police", "rate", f"{r}pps",
                "burst", str(b), "drop", "flowid", ":1"
            ]
            result = subprocess.run(cmd, capture_output=True, timeout=5)
            if result.returncode == 0:
                self._tc_filters[ip] = pref
                self._logger.debug(f"Applied TC rate limit: {ip} -> {r}pps (burst {b})")
        except Exception as e:
            self._logger.error(f"Failed to apply tc rate limit for {ip}: {e}")

    def _remove_tc_rate_limit(self, ip: str) -> None:
        """Remove kernel-level rate limit."""
        if not self.interface:
            return
        pref = self._tc_filters.get(ip)
        if pref is None:
            return
        try:
            subprocess.run(
                ["sudo", "tc", "filter", "del", "dev", self.interface, "ingress", "pref", str(pref)],
                timeout=5,
                capture_output=True
            )
            self._logger.debug(f"Removed TC rate limit for {ip}")
        except Exception:
            pass
        finally:
            self._tc_filters.pop(ip, None)

    def _sync_policies_from_files(self) -> None:
        try:
            if self._blocklist_file.exists():
                with open(self._blocklist_file) as f:
                    data = json.load(f)
                self._control_plane_blocked = set(data.get("blocked_ips", []))
        except Exception:
            pass

    def _cleanup_loop(self) -> None:
        while self._running:
            time.sleep(10)
            self._cleanup_expired()

    def _cleanup_expired(self) -> None:
        now = time.time()
        with self._blocked_ips_lock:
            expired = [ip for ip, (_, expiry) in self._blocked_ips.items() if expiry < now]
            for ip in expired:
                del self._blocked_ips[ip]
                if self.blocking_enabled: self._remove_system_block(ip)
        
        with self._rate_limit_lock:
            stale = [
                ip for ip, bucket in self._rate_limit_buckets.items()
                if now - bucket.last_update > self.rate_limit_duration
            ]
            for ip in stale:
                del self._rate_limit_buckets[ip]
                if ip in self._packet_queues:
                    del self._packet_queues[ip]
                if self.use_tc:
                    self._remove_tc_rate_limit(ip)
    
    def is_blocked(self, ip: str) -> bool:
        return ip in self._control_plane_blocked or ip in self._blocked_ips

    def is_rate_limited(self, ip: str) -> bool:
        return ip in self._control_plane_rate_limited
    
    def unblock(self, ip: str) -> bool:
        """
        Manually unblock an IP.
            True if IP was blocked and is now unblocked
        """
        with self._blocked_ips_lock:
            if ip in self._blocked_ips:
                del self._blocked_ips[ip]
                if self.blocking_enabled:
                    self._remove_system_block(ip)
                return True
            return False
    
    def get_blocked_ips(self) -> List[Dict[str, Any]]:
        """
        Get list of currently blocked IPs (fast path + control plane).
        """
        result = []
        for ip in self._control_plane_blocked:
            result.append({
                'ip': ip,
                'source': 'control_plane',
                'blocked_at': None,
                'expires_at': None
            })
        with self._blocked_ips_lock:
            for ip, (block_time, expiry) in self._blocked_ips.items():
                result.append({
                    'ip': ip,
                    'source': 'fast_path',
                    'blocked_at': block_time,
                    'expires_at': expiry if expiry != float('inf') else None
                })
        return result
    
    def get_rate_limited_ips(self) -> List[Dict[str, Any]]:
        """
        Get list of rate-limited IPs with bucket status.
        """
        with self._rate_limit_lock:
            return [
                {
                    'ip': ip,
                    'source': 'control_plane' if ip in self._control_plane_rate_limited else 'fast_path',
                    'tokens': bucket.tokens,
                    'last_update': bucket.last_update,
                    'queued_packets': len(self._packet_queues.get(ip, []))
                }
                for ip, bucket in self._rate_limit_buckets.items()
            ]
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get action handler statistics.
        """
        total_actions = sum(self._action_counts.values())
        
        return {
            'total_actions': total_actions,
            'action_counts': dict(self._action_counts),
            'blocked_ips_count': len(self._blocked_ips) + len(self._control_plane_blocked),
            'control_plane_blocked': len(self._control_plane_blocked),
            'control_plane_rate_limited': len(self._control_plane_rate_limited),
            'rate_limited_ips_count': len(self._rate_limit_buckets),
            'blocking_enabled': self.blocking_enabled,
            'rate_limiting_enabled': self.rate_limit_enabled,
            'avg_execution_times': {
                action.name: np.mean(times) if times else 0
                for action, times in self._action_times.items()
            },
            'platform': platform.system(),
            'iptables_chain': self.IPTABLES_CHAIN if self.is_linux else None
        }
    
    def stop(self) -> None:
        """Stop the action handler and cleanup thread."""
        self._running = False


def create_action_handler(config: Dict[str, Any]) -> ActionHandler:
    """
    Factory function to create ActionHandler from configuration.
        Configured ActionHandler instance
    """
    actions_config = config.get('actions', {})
    rate_limit_config = actions_config.get('rate_limit', {})
    paths_config = config.get('paths', {})
    network_config = config.get('network', {})
    
    return ActionHandler(
        blocking_enabled=actions_config.get('blocking_enabled', False),
        use_iptables=actions_config.get('use_iptables', True),
        use_nftables=actions_config.get('use_nftables', False),
        use_raw_table=actions_config.get('use_raw_table', True),
        use_tc=rate_limit_config.get('use_tc', False),
        interface=network_config.get('interface'),
        block_duration=actions_config.get('block_duration', 3600),
        max_blocked_ips=actions_config.get('max_blocked_ips', 10000),
        rate_limit_enabled=rate_limit_config.get('enabled', True),
        packets_per_second=rate_limit_config.get('packets_per_second', 100),
        burst_size=rate_limit_config.get('burst_size', 200),
        rate_limit_duration=rate_limit_config.get('duration', 300),
        max_rate_limited_ips=rate_limit_config.get('max_rate_limited_ips', 50000),
        policy_dir=paths_config.get('policy_dir', 'data/policies')
    )


try:
    import numpy as np
except ImportError:
    class np:
        @staticmethod
        def mean(x):
            return sum(x) / len(x) if x else 0


if __name__ == "__main__":
    from .decision_engine import Decision, Action
    
    handler = ActionHandler(
        blocking_enabled=False,  # Don't actually block in test
        rate_limit_enabled=True,
        packets_per_second=10,
        burst_size=20
    )
    
    print("Action Handler Test")
    print("=" * 50)
    
    decision = Decision(
        action=Action.ALLOW,
        reason="Benign traffic"
    )
    result = handler.execute(decision, "192.168.1.1", "10.0.0.1")
    print(f"\nALLOW: {result.message} ({result.execution_time_us:.2f} µs)")
    
    decision = Decision(
        action=Action.BLOCK,
        reason="Attack detected"
    )
    result = handler.execute(decision, "10.0.0.100", "10.0.0.1")
    print(f"BLOCK: {result.message} ({result.execution_time_us:.2f} µs)")
    print(f"  Is 10.0.0.100 blocked? {handler.is_blocked('10.0.0.100')}")
    
    test_ip = "192.168.1.50"
    print(f"\nRate limit test for {test_ip}:")
    for i in range(25):
        decision = Decision(
            action=Action.RATE_LIMIT,
            reason="Suspicious traffic"
        )
        result = handler.execute(decision, test_ip, "10.0.0.1")
        status = "allowed" if not result.rate_limited else "limited"
        print(f"  Packet {i+1}: {status}")
    
    stats = handler.get_stats()
    print(f"\nAction Handler Stats:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    handler.stop()
