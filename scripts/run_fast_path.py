#!/usr/bin/env python3
"""
Main entry point for the fast-path IDS/IPS.

Usage:
    python run_fast_path.py --interface eth0 --mode live
    python run_fast_path.py --mode replay --pcap-file traffic.pcap
"""

import os
import sys
import time
import signal
import argparse
import threading
import traceback
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

import yaml
import numpy as np
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.live import Live
from rich.layout import Layout
from rich.text import Text
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich import box

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Initialize Rich console
console = Console()

from src.fast_path import (
    PacketCapture, PacketInfo, CaptureMode,
    FlowManager, FlowStatistics,
    FeatureExtractor, AnomalyFeatureExtractor,
    MLEngine,
    Decision, Action, create_decision_engine_from_config,
    ActionHandler,
    AlertGenerator,
    FastPathLogger
)


class PerformanceMonitor:
    """Tracks PPS, latency, and action distributions."""
    
    def __init__(self, history_size: int = 1000):
        self._history_size = history_size
        
        # Counters
        self._packets_processed = 0
        self._flows_classified = 0
        self._start_time = time.time()
        self._last_report_time = time.time()
        self._last_packets = 0
        self._last_flows = 0
        
        # Latency tracking
        self._latencies: list = []
        self._inference_times: list = []
        self._decision_times: list = []
        
        # Action distribution
        self._action_counts: Dict[str, int] = {
            'ALLOW': 0, 'BLOCK': 0, 'RATE_LIMIT': 0, 'ALERT': 0
        }
        
        # Memory tracking
        self._memory_samples: list = []
    
    def record_packet(self) -> None:
        """Record a processed packet."""
        self._packets_processed += 1
    
    def record_classification(
        self,
        latency_us: float,
        inference_time_us: float,
        decision_time_us: float,
        action: str
    ) -> None:
        """Record a flow classification."""
        self._flows_classified += 1
        
        # Use bounded rolling window to prevent unbounded growth
        if len(self._latencies) < self._history_size:
            self._latencies.append(latency_us)
            self._inference_times.append(inference_time_us)
            self._decision_times.append(decision_time_us)
        else:
            # Rolling window - overwrite oldest value
            idx = self._flows_classified % self._history_size
            self._latencies[idx] = latency_us
            self._inference_times[idx] = inference_time_us
            self._decision_times[idx] = decision_time_us
        
        if action in self._action_counts:
            self._action_counts[action] += 1
    
    def get_current_pps(self) -> float:
        """Get current packets per second."""
        now = time.time()
        elapsed = now - self._last_report_time
        if elapsed > 0:
            pps = (self._packets_processed - self._last_packets) / elapsed
            return pps
        return 0.0
    
    def get_current_fps(self) -> float:
        """Get current flows per second."""
        now = time.time()
        elapsed = now - self._last_report_time
        if elapsed > 0:
            fps = (self._flows_classified - self._last_flows) / elapsed
            return fps
        return 0.0
    
    def get_memory_usage_mb(self) -> float:
        """Get current memory usage in MB."""
        try:
            import psutil
            process = psutil.Process(os.getpid())
            return process.memory_info().rss / (1024 * 1024)
        except ImportError:
            return 0.0
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current performance statistics."""
        now = time.time()
        total_elapsed = now - self._start_time
        
        return {
            'packets_processed': self._packets_processed,
            'flows_classified': self._flows_classified,
            'uptime_seconds': total_elapsed,
            'current_pps': self.get_current_pps(),
            'current_fps': self.get_current_fps(),
            'avg_latency_us': np.mean(self._latencies) if self._latencies else 0,
            'max_latency_us': np.max(self._latencies) if self._latencies else 0,
            'min_latency_us': np.min(self._latencies) if self._latencies else 0,
            'p99_latency_us': np.percentile(self._latencies, 99) if len(self._latencies) > 10 else 0,
            'avg_inference_time_us': np.mean(self._inference_times) if self._inference_times else 0,
            'avg_decision_time_us': np.mean(self._decision_times) if self._decision_times else 0,
            'action_distribution': self._action_counts.copy(),
            'memory_usage_mb': self.get_memory_usage_mb()
        }
    
    def reset_interval(self) -> None:
        """Reset interval counters for rate calculations."""
        self._last_report_time = time.time()
        self._last_packets = self._packets_processed
        self._last_flows = self._flows_classified


class FastPathEngine:
    """Main fast-path engine orchestrating packet capture, ML inference, and actions."""
    
    def __init__(self, config: Dict[str, Any], base_path: str = "."):
        self.config = config
        self.base_path = base_path
        self._running = False
        
        # Cache of last decisive actions per source IP to enforce on every packet
        # value: (Action, timestamp)
        self._cached_actions: Dict[str, Any] = {}
        
        # Initialize components
        self._init_components()
        self._warn_unused_config()
        
        # Performance monitor
        self.performance = PerformanceMonitor(
            history_size=config.get('monitoring', {}).get('history_size', 1000)
        )
        
        # Monitoring settings
        self.print_interval = config.get('monitoring', {}).get('print_interval', 10)
        
        # Signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _warn_unused_config(self) -> None:
        """
        Emit warnings for config sections that are currently ignored so operators know
        their settings are not being enforced.
        """
        unused = []
        actions_cfg = self.config.get('actions', {})
        if actions_cfg.get('progressive_blocking'):
            unused.append("actions.progressive_blocking")
        alerts_cfg = self.config.get('alerts', {})
        if alerts_cfg.get('aggregation'):
            unused.append("alerts.aggregation")
        system_cfg = self.config.get('system', {})
        if system_cfg:
            unused.append("system.*")

        if unused:
            self.logger.warning(
                "The following config sections are present but not enforced in fast-path runtime: "
                + ", ".join(unused)
            )
    
    def _init_components(self) -> None:
        """Initialize all fast-path components."""
        # Logger (first, for logging initialization)
        logging_config = self.config.get('logging', {})
        self.logger = FastPathLogger(
            log_level=logging_config.get('level', 'INFO'),
            console_enabled=logging_config.get('console_enabled', True),
            file_enabled=logging_config.get('file_enabled', True),
            decisions_path=logging_config.get('decisions', {}).get('path', 'logs/fast_path/decisions.log'),
            performance_path=logging_config.get('performance', {}).get('path', 'logs/fast_path/performance.log'),
            errors_path=logging_config.get('errors', {}).get('path', 'logs/fast_path/errors.log'),
            log_format=logging_config.get('decisions', {}).get('format', 'json')
        )
        self.logger.start()
        
        self.logger.info("Initializing Fast-Path Data Plane...")
        
        # Network configuration
        network_config = self.config.get('network', {})
        mode = CaptureMode.REPLAY if network_config.get('mode') == 'replay' else CaptureMode.LIVE
        
        # Packet capture
        console.print(f"[cyan]>[/cyan] Initializing packet capture (mode={network_config.get('mode', 'live')})...")
        self.packet_capture = PacketCapture(
            interface=network_config.get('interface', 'eth0'),
            mode=mode,
            pcap_file=network_config.get('pcap_file'),
            bpf_filter=network_config.get('bpf_filter', 'ip'),
            promiscuous=network_config.get('promiscuous', True)
        )
        
        # Flow manager
        flow_config = self.config.get('flow', {})
        console.print("[cyan]>[/cyan] Initializing flow manager...")
        self.flow_manager = FlowManager(
            flow_timeout=flow_config.get('timeout', 120),
            min_packets_for_classification=flow_config.get('min_packets_for_classification', 10),
            max_flows=flow_config.get('max_flows', 1000000),
            cleanup_interval=flow_config.get('cleanup_interval', 30)
        )
        self.flow_manager.start()
        
        # Feature extractor
        console.print("[cyan]>[/cyan] Initializing feature extractor...")
        self.feature_extractor = FeatureExtractor(cache_enabled=True)
        self.anomaly_feature_extractor = AnomalyFeatureExtractor(self.feature_extractor)
        
        # ML Engine
        models_config = self.config.get('models', {})
        xgb_config = models_config.get('xgboost', {})
        ae_config = models_config.get('autoencoder', {})
        
        console.print("[cyan]>[/cyan] Loading ML models...")
        try:
            self.ml_engine = MLEngine(
                xgboost_model_path=os.path.join(
                    self.base_path,
                    xgb_config.get('model_path', 'models/xgboost/xgboost_classifier.pkl')
                ),
                autoencoder_model_path=os.path.join(
                    self.base_path,
                    ae_config.get('model_path', 'models/anomaly/autoencoder_detector.pth')
                ),
                autoencoder_scaler_path=os.path.join(
                    self.base_path,
                    ae_config.get('scaler_path', 'models/anomaly/minmax_scaler.pkl')
                ),
                xgboost_feature_names_path=os.path.join(
                    self.base_path,
                    xgb_config.get('feature_names_path', 'models/xgboost/feature_names.json')
                ),
                autoencoder_feature_names_path=os.path.join(
                    self.base_path,
                    ae_config.get('feature_names_path', 'models/anomaly/anomaly_feature_names.json')
                ),
                autoencoder_threshold=ae_config.get('threshold', 0.005591),
                device=ae_config.get('device', 'cpu')
            )
            status_xgb = "[green]✓[/green]" if self.ml_engine.xgboost_available else "[red]✗[/red]"
            status_ae = "[green]✓[/green]" if self.ml_engine.autoencoder_available else "[red]✗[/red]"
            console.print(f"  {status_xgb} XGBoost classifier")
            console.print(f"  {status_ae} Autoencoder detector")
        except Exception as e:
            self.logger.error(f"Failed to load ML models: {e}")
            raise
        
        # Decision engine
        console.print("[cyan]>[/cyan] Initializing decision engine...")
        # Use factory to support new policy.* config while remaining compatible with legacy keys.
        self.decision_engine = create_decision_engine_from_config(self.config)
        
        # Action handler
        actions_config = self.config.get('actions', {})
        rate_limit_config = actions_config.get('rate_limit', {})
        console.print("[cyan]>[/cyan] Initializing action handler...")
        self.action_handler = ActionHandler(
            blocking_enabled=actions_config.get('blocking_enabled', False),
            use_iptables=actions_config.get('use_iptables', True),
            use_nftables=actions_config.get('use_nftables', False),
            use_raw_table=actions_config.get('use_raw_table', True),
            use_tc=rate_limit_config.get('use_tc', False),
            interface=network_config.get('interface'),
            block_duration=actions_config.get('block_duration', 3600),
            rate_limit_enabled=rate_limit_config.get('enabled', True),
            packets_per_second=rate_limit_config.get('packets_per_second', 100),
            burst_size=rate_limit_config.get('burst_size', 200)
        )
        
        # Alert generator
        alerts_config = self.config.get('alerts', {})
        console.print("[cyan]>[/cyan] Initializing alert generator...")
        self.alert_generator = AlertGenerator(
            enabled=alerts_config.get('enabled', True),
            backend=alerts_config.get('backend', 'file'),
            file_directory=alerts_config.get('file_directory', 'data/alerts')
        )
        self.alert_generator.start()
        
        console.print("[green]✓[/green] Fast-Path initialization complete!\n")
    
    def _signal_handler(self, signum, frame) -> None:
        """Handle shutdown signals."""
        self.logger.info(f"Received signal {signum}, initiating graceful shutdown...")
        self._running = False
    
    def run(self) -> None:
        """
        Run the main processing loop.
        
        This is the core loop that:
        1. Captures packets
        2. Updates flow statistics
        3. Extracts features when ready
        4. Runs ML inference
        5. Makes decisions
        6. Executes actions
        7. Generates alerts
        8. Logs decisions
        """
        self._running = True
        console.print("[cyan]>[/cyan] Starting packet capture...")
        self.packet_capture.start_capture()
        
        # Monitoring thread
        monitor_thread = threading.Thread(
            target=self._monitoring_loop,
            daemon=True,
            name="PerformanceMonitor"
        )
        monitor_thread.start()
        
        try:
            while self._running:
                # Get next packet
                packet = self.packet_capture.get_packet(block=True, timeout=0.1)
                
                if packet is None:
                    # Check if capture is still running
                    if not self.packet_capture.is_running:
                        self.logger.info("Packet capture ended")
                        break
                    continue
                
                # Process packet
                self._process_packet(packet)
        
        except Exception as e:
            self.logger.error(f"Error in main loop: {e}", exc_info=True)
        
        finally:
            self._shutdown()
    
    def _process_packet(self, packet: PacketInfo) -> None:
        """Process a single packet through the pipeline."""
        start_time = time.perf_counter()
        
        try:
            # Record packet
            self.performance.record_packet()
            
            # Update flow
            flow = self.flow_manager.update_flow(packet)

            # Apply cached / policy enforcement before any heavy work
            if self._apply_cached_enforcement(packet):
                return
            
            # Check if ready for classification
            if not flow.classification_ready:
                return
            
            # Only classify once per threshold crossing
            # (avoid re-classifying every packet after threshold)
            total_packets = flow.total_fwd_packets + flow.total_bwd_packets
            min_packets = self.config.get('flow', {}).get('min_packets_for_classification', 10)
            
            # Classify on threshold and then periodically
            should_classify = (
                total_packets == min_packets or
                (total_packets > min_packets and total_packets % 50 == 0)
            )
            
            if not should_classify:
                return
            
            # Extract features
            features = self.feature_extractor.extract_features(flow)
            
            # Get anomaly features from full features
            anomaly_features = self.anomaly_feature_extractor.extract_from_full_features(features)
            
            # Run ML inference
            prediction = self.ml_engine.predict(features, anomaly_features)
            
            # Make decision
            decision = self.decision_engine.decide_from_ensemble(prediction)
            
            # Calculate total latency
            total_latency = (time.perf_counter() - start_time) * 1_000_000
            
            # Execute action
            result = self.action_handler.execute(
                decision, 
                packet.src_ip, 
                packet.dst_ip,
                packet
            )
            
            # Update flow's last action
            flow.last_action = decision.action.name
            
            # Generate alert if needed
            if decision.action != Action.ALLOW:
                self.alert_generator.generate_alert(
                    decision,
                    flow,
                    features.flatten().tolist()
                )
            
            # Log decision
            flow_id = f"{flow.src_ip}-{flow.dst_ip}-{flow.src_port}-{flow.dst_port}-{flow.protocol}"
            self.logger.log_decision(
                flow_id=flow_id,
                src_ip=flow.src_ip,
                dst_ip=flow.dst_ip,
                src_port=flow.src_port,
                dst_port=flow.dst_port,
                protocol=flow.protocol,
                action=decision.action.name,
                xgboost_prediction=decision.xgboost_prediction,
                xgboost_confidence=decision.xgboost_confidence,
                autoencoder_mse=decision.autoencoder_mse,
                autoencoder_is_anomaly=decision.autoencoder_is_anomaly,
                inference_time_us=prediction.total_inference_time_us,
                decision_time_us=decision.decision_time_us,
                total_latency_us=total_latency
            )
            
            # Record performance
            self.performance.record_classification(
                latency_us=total_latency,
                inference_time_us=prediction.total_inference_time_us,
                decision_time_us=decision.decision_time_us,
                action=decision.action.name
            )

            # Cache decisive actions for per-packet enforcement
            if decision.action in (Action.BLOCK, Action.RATE_LIMIT):
                self._cached_actions[packet.src_ip] = (decision.action, time.time())
            elif packet.src_ip in self._cached_actions:
                # Clear stale cache when traffic is deemed safe again
                del self._cached_actions[packet.src_ip]
        
        except Exception as e:
            self.logger.error(f"Error processing packet: {e}", exc_info=True)

    def _apply_cached_enforcement(self, packet: PacketInfo) -> bool:
        """
        Enforce previously decided or policy-based actions on every packet.
        Returns True if the packet was fully handled (e.g., blocked/dropped).
        """
        now = time.time()
        # Cleanup expired cache entries
        self._cleanup_cached_actions(now)

        cached = self._cached_actions.get(packet.src_ip)
        action_from_cache = cached[0] if cached else None

        # Control-plane or fast-path block list takes precedence
        if self.action_handler.is_blocked(packet.src_ip) or action_from_cache == Action.BLOCK:
            decision = Decision(
                action=Action.BLOCK,
                reason="Cached/policy block enforcement"
            )
            result = self.action_handler.execute(decision, packet.src_ip, packet.dst_ip, packet)
            self._log_enforcement(packet, decision, result, now)
            self.performance.record_classification(
                latency_us=(time.time() - now) * 1_000_000,
                inference_time_us=0.0,
                decision_time_us=decision.decision_time_us,
                action=decision.action.name
            )
            return True  # drop packet

        # Rate limiting (control-plane or cached fast-path) – consume tokens every packet
        if (
            (action_from_cache == Action.RATE_LIMIT) or
            self.action_handler.is_rate_limited(packet.src_ip)
        ):
            decision = Decision(
                action=Action.RATE_LIMIT,
                reason="Cached/policy rate limit enforcement"
            )
            result = self.action_handler.execute(decision, packet.src_ip, packet.dst_ip, packet)
            self._log_enforcement(packet, decision, result, now)
            self.performance.record_classification(
                latency_us=(time.time() - now) * 1_000_000,
                inference_time_us=0.0,
                decision_time_us=decision.decision_time_us,
                action=decision.action.name
            )
            # If bucket empty we either queued/dropped; no need for further processing
            return result.rate_limited

        return False

    def _cleanup_cached_actions(self, now: float) -> None:
        """Expire cached actions based on configured durations."""
        actions_cfg = self.config.get('actions', {})
        block_ttl = actions_cfg.get('block_duration', 3600)
        rl_ttl = actions_cfg.get('rate_limit', {}).get('duration', 300)

        to_delete = []
        for ip, (action, ts) in self._cached_actions.items():
            ttl = block_ttl if action == Action.BLOCK else rl_ttl
            if ttl > 0 and (now - ts) > ttl:
                to_delete.append(ip)
        for ip in to_delete:
            del self._cached_actions[ip]

    def _log_enforcement(self, packet: PacketInfo, decision: Decision, result: Any, start_ts: float) -> None:
        """
        Log enforcement actions taken without a fresh ML inference so logs stay in sync with state.
        """
        flow_id = f"{packet.src_ip}-{packet.dst_ip}-{packet.src_port}-{packet.dst_port}-{packet.protocol}"
        total_latency_us = (time.time() - start_ts) * 1_000_000
        self.logger.log_decision(
            flow_id=flow_id,
            src_ip=packet.src_ip,
            dst_ip=packet.dst_ip,
            src_port=packet.src_port,
            dst_port=packet.dst_port,
            protocol=packet.protocol,
            action=decision.action.name,
            xgboost_prediction=decision.xgboost_prediction,
            xgboost_confidence=decision.xgboost_confidence,
            autoencoder_mse=decision.autoencoder_mse,
            autoencoder_is_anomaly=decision.autoencoder_is_anomaly,
            inference_time_us=0.0,
            decision_time_us=decision.decision_time_us,
            total_latency_us=total_latency_us
        )
    
    def _monitoring_loop(self) -> None:
        """Periodic monitoring and stats printing."""
        while self._running:
            time.sleep(self.print_interval)
            
            if not self._running:
                break
            
            # Get stats
            stats = self.performance.get_stats()
            flow_stats = self.flow_manager.get_stats()
            
            # Create performance table
            table = Table(
                title=f"Fast-Path Performance Report - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                box=box.ROUNDED,
                border_style="cyan"
            )
            table.add_column("Metric", style="cyan", no_wrap=True)
            table.add_column("Value", style="green", justify="right")
            
            # Add rows
            table.add_row("Packets/sec", f"{stats['current_pps']:,.1f}")
            table.add_row("Flows/sec", f"{stats['current_fps']:,.1f}")
            table.add_row("Active flows", f"{flow_stats['active_flows']:,}")
            table.add_row("Avg latency", f"{stats['avg_latency_us']:.1f} µs")
            table.add_row("Max latency", f"{stats['max_latency_us']:.1f} µs")
            table.add_row("P99 latency", f"{stats['p99_latency_us']:.1f} µs")
            table.add_row("Inference time", f"{stats['avg_inference_time_us']:.1f} µs")
            table.add_row("Decision time", f"{stats['avg_decision_time_us']:.1f} µs")
            table.add_row("Memory usage", f"{stats['memory_usage_mb']:.1f} MB")
            
            # Action distribution
            actions_text = f"ALLOW: [green]{stats['action_distribution']['ALLOW']:,}[/green] | "
            actions_text += f"BLOCK: [red]{stats['action_distribution']['BLOCK']:,}[/red] | "
            actions_text += f"RATE_LIMIT: [yellow]{stats['action_distribution']['RATE_LIMIT']:,}[/yellow]"
            table.add_row("Actions", Text.from_markup(actions_text))
            
            console.print("\n")
            console.print(table)
            
            # Log performance
            self.logger.log_performance(
                packets_per_second=stats['current_pps'],
                flows_per_second=stats['current_fps'],
                avg_latency_us=stats['avg_latency_us'],
                max_latency_us=stats['max_latency_us'],
                min_latency_us=stats['min_latency_us'],
                xgboost_inference_us=stats['avg_inference_time_us'],
                autoencoder_inference_us=0,  # Included in total
                action_distribution=stats['action_distribution'],
                active_flows=flow_stats['active_flows'],
                memory_usage_mb=stats['memory_usage_mb']
            )
            
            # Reset interval counters
            self.performance.reset_interval()
    
    def _shutdown(self) -> None:
        """Graceful shutdown of all components."""
        console.print("\n[cyan]Shutting down Fast-Path...[/cyan]")
        
        # Stop packet capture
        console.print("[cyan]>[/cyan] Stopping packet capture...")
        self.packet_capture.stop_capture()
        
        # Save flow statistics if configured
        if self.config.get('system', {}).get('save_flows_on_exit', True):
            console.print("[cyan]>[/cyan] Saving flow statistics...")
            try:
                import json
                flow_stats_path = self.config.get('system', {}).get(
                    'flow_stats_path', 'data/processed/flow_stats.json'
                )
                Path(flow_stats_path).parent.mkdir(parents=True, exist_ok=True)
                
                flows_data = self.flow_manager.export_flows()
                with open(flow_stats_path, 'w') as f:
                    json.dump(flows_data, f, indent=2, default=str)
                console.print(f"  [green]✓[/green] Saved {len(flows_data)} flows to {flow_stats_path}")
            except Exception as e:
                console.print(f"  [red]✗[/red] Failed to save flow stats: {e}")
        
        # Stop components
        console.print("[cyan]>[/cyan] Stopping flow manager...")
        self.flow_manager.stop()
        
        console.print("[cyan]>[/cyan] Stopping action handler...")
        self.action_handler.stop()
        
        console.print("[cyan]>[/cyan] Stopping alert generator...")
        self.alert_generator.stop()
        
        # Final stats
        stats = self.performance.get_stats()
        
        # Display final statistics table
        final_table = Table(
            title="Final Statistics",
            box=box.ROUNDED,
            border_style="green"
        )
        final_table.add_column("Metric", style="cyan")
        final_table.add_column("Value", style="green", justify="right")
        
        final_table.add_row("Total packets processed", f"{stats['packets_processed']:,}")
        final_table.add_row("Total flows classified", f"{stats['flows_classified']:,}")
        final_table.add_row("Uptime", f"{stats['uptime_seconds']:.1f} seconds")
        final_table.add_row("ALLOW actions", f"{stats['action_distribution']['ALLOW']:,}")
        final_table.add_row("BLOCK actions", f"{stats['action_distribution']['BLOCK']:,}")
        final_table.add_row("RATE_LIMIT actions", f"{stats['action_distribution']['RATE_LIMIT']:,}")
        
        console.print("\n")
        console.print(final_table)
        
        console.print("\n[cyan]>[/cyan] Stopping logger...")
        self.logger.stop()
        
        console.print("\n[green]✓[/green] Fast-Path shutdown complete.\n")


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Fast-Path Data Plane for Agentic Firewall IDS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Live capture on eth0
  python run_fast_path.py --interface eth0 --mode live

  # Replay from PCAP file
  python run_fast_path.py --mode replay --pcap-file capture.pcap

  # Use custom configuration
  python run_fast_path.py --config configs/fast_path_config.yaml
        """
    )
    
    parser.add_argument(
        '--config', '-c',
        default='configs/fast_path_config.yaml',
        help='Path to configuration file (default: configs/fast_path_config.yaml)'
    )
    parser.add_argument(
        '--interface', '-i',
        help='Network interface for live capture (overrides config)'
    )
    parser.add_argument(
        '--mode', '-m',
        choices=['live', 'replay'],
        help='Capture mode (overrides config)'
    )
    parser.add_argument(
        '--pcap-file', '-p',
        help='PCAP file for replay mode (overrides config)'
    )
    parser.add_argument(
        '--log-level', '-l',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='Logging level (overrides config)'
    )
    parser.add_argument(
        '--blocking-enabled',
        action='store_true',
        help='Enable actual IP blocking (requires sudo/admin)'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Dry run mode - no actual actions taken'
    )
    
    args = parser.parse_args()
    
    # Determine base path
    base_path = str(Path(__file__).parent.parent)
    config_path = os.path.join(base_path, args.config)
    
    # Load configuration (fail fast if missing)
    if not os.path.exists(config_path):
        console.print(f"[red]Configuration file not found:[/red] {config_path}")
        console.print("[red]Start-up aborted. Provide a valid --config path.[/red]\n")
        sys.exit(1)

    console.print(f"[cyan]Loading configuration from:[/cyan] {config_path}\n")
    config = load_config(config_path)
    
    # Apply command-line overrides
    if 'network' not in config:
        config['network'] = {}
    if 'logging' not in config:
        config['logging'] = {}
    if 'actions' not in config:
        config['actions'] = {}
    
    if args.interface:
        config['network']['interface'] = args.interface
    if args.mode:
        config['network']['mode'] = args.mode
    if args.pcap_file:
        config['network']['pcap_file'] = args.pcap_file
        config['network']['mode'] = 'replay'
    if args.log_level:
        config['logging']['level'] = args.log_level
    if args.blocking_enabled:
        config['actions']['blocking_enabled'] = True
    if args.dry_run:
        config['actions']['blocking_enabled'] = False
        config['actions']['rate_limit'] = {'enabled': False}
    
    # Display startup banner
    mode_str = config.get('network', {}).get('mode', 'live')
    interface_str = config.get('network', {}).get('interface', 'eth0')
    blocking = config.get('actions', {}).get('blocking_enabled', False)
    
    banner = Panel(
        Text.from_markup(
            "[bold cyan]Agentic Firewall IDS[/bold cyan]\n"
            "[dim]Fast-Path Data Plane v1.0[/dim]\n\n"
            f"Mode: [yellow]{mode_str.upper()}[/yellow]\n"
            f"Interface: [yellow]{interface_str}[/yellow]\n"
            f"Blocking: [{'green' if blocking else 'red'}]{'ENABLED' if blocking else 'DISABLED'}[/{'green' if blocking else 'red'}]\n\n"
            "[dim]Real-time Intrusion Detection and Prevention[/dim]\n"
            "[dim]XGBoost + Autoencoder Ensemble[/dim]\n"
            "[dim]Target: <1ms latency, >10K flows/sec[/dim]"
        ),
        title="Fast-Path Data Plane",
        border_style="blue",
        padding=(1, 2)
    )
    console.print("\n")
    console.print(banner)
    console.print("\n")
    
    # Create and run engine
    try:
        console.print("[bold]Initializing Fast-Path Engine...[/bold]\n")
        engine = FastPathEngine(config, base_path)
        console.print("[bold green]Fast-Path running. Press Ctrl+C to stop.[/bold green]\n")
        engine.run()
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user[/yellow]")
    except Exception as e:
        console.print(f"\n[bold red]Fatal error:[/bold red] {e}")
        console.print_exception()
        sys.exit(1)


if __name__ == "__main__":
    main()
