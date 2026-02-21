"""
Flow tracking and statistics for CICIDS-2018 feature extraction.
"""

import time
import threading
from typing import Dict, Optional, Tuple, List, Any
from dataclasses import dataclass, field
from collections import defaultdict
import numpy as np

from .packet_capture import PacketInfo


@dataclass
class FlowStatistics:
    """Flow statistics for CICIDS-2018 feature extraction."""
    
    flow_key: Tuple[str, str, int, int, int]  # 5-tuple
    src_ip: str = ""
    dst_ip: str = ""
    src_port: int = 0
    dst_port: int = 0
    protocol: int = 0
    
    start_time: float = 0.0  # Flow start timestamp
    last_seen: float = 0.0   # Last packet timestamp
    flow_duration: float = 0.0  # Duration in microseconds
    


    total_fwd_packets: int = 0  # Packets in forward direction
    total_bwd_packets: int = 0  # Packets in backward direction
    


    total_fwd_bytes: int = 0   # Total bytes forward
    total_bwd_bytes: int = 0   # Total bytes backward
    


    syn_flag_count: int = 0
    fin_flag_count: int = 0
    rst_flag_count: int = 0
    psh_flag_count: int = 0
    ack_flag_count: int = 0
    urg_flag_count: int = 0
    cwe_flag_count: int = 0  # CWR/ECE flags (congestion)
    ece_flag_count: int = 0
    

    fwd_packet_lengths: List[int] = field(default_factory=list)
    bwd_packet_lengths: List[int] = field(default_factory=list)
    

    fwd_iat: List[float] = field(default_factory=list)  # Forward IAT in microseconds
    bwd_iat: List[float] = field(default_factory=list)  # Backward IAT in microseconds
    flow_iat: List[float] = field(default_factory=list)  # Overall flow IAT
    
    _max_list_length: int = field(default=1000, init=False, repr=False)
    
    last_fwd_time: float = 0.0
    last_bwd_time: float = 0.0
    last_packet_time: float = 0.0
    


    fwd_header_length: int = 0  # Cumulative forward header length
    bwd_header_length: int = 0  # Cumulative backward header length
    


    init_fwd_win_bytes: int = -1  # Initial forward window size (-1 = not set)
    init_bwd_win_bytes: int = -1  # Initial backward window size
    

    active_times: List[float] = field(default_factory=list)  # Active periods
    idle_times: List[float] = field(default_factory=list)    # Idle periods
    active_threshold: float = 1000000.0  # 1 second in microseconds
    
    _active_start: float = 0.0
    _last_activity: float = 0.0
    _is_active: bool = False
    


    fwd_psh_flags: int = 0  # PSH flags in forward direction
    fwd_urg_flags: int = 0  # URG flags in forward direction
    fwd_act_data_pkts: int = 0  # Forward packets with payload
    min_seg_size_forward: int = 0  # Minimum segment size forward
    


    is_complete: bool = False  # Flow completed (FIN/RST seen)
    classification_ready: bool = False  # Has enough packets for classification
    last_action: str = "NONE"  # Last action taken on this flow
    
    def __post_init__(self):
        """Initialize computed fields."""
        if self.flow_key:
            self.src_ip = self.flow_key[0]
            self.dst_ip = self.flow_key[1]
            self.src_port = self.flow_key[2]
            self.dst_port = self.flow_key[3]
            self.protocol = self.flow_key[4]


class FlowManager:
    """Thread-safe flow table with O(1) lookup and auto-cleanup."""
    
    def __init__(
        self,
        flow_timeout: float = 120.0,
        min_packets_for_classification: int = 10,
        max_flows: int = 1000000,
        cleanup_interval: float = 30.0
    ):
        """
        Initialize the flow manager.
        """
        self.flow_timeout = flow_timeout
        self.min_packets = min_packets_for_classification
        self.max_flows = max_flows
        self.cleanup_interval = cleanup_interval
        
        self._flows: Dict[Tuple, FlowStatistics] = {}
        
        self._lock = threading.RLock()
        
        self._total_flows_created = 0
        self._total_flows_expired = 0
        self._total_packets_processed = 0
        
        self._cleanup_thread: Optional[threading.Thread] = None
        self._running = False
        
        self._update_times: List[float] = []
        self._max_update_times = 1000
    
    @staticmethod
    def _bounded_append(lst: List, value: Any, max_length: int) -> None:
        """
        Append value to list using rolling window approach.
        When list reaches max_length, oldest entries are removed.
        
        Args:
            lst: The list to append to
            value: The value to append
            max_length: Maximum list length
        """
        if len(lst) >= max_length:
            lst.pop(0)
        lst.append(value)
    
    def start(self) -> None:
        """Start the flow manager and cleanup thread."""
        self._running = True
        self._cleanup_thread = threading.Thread(
            target=self._cleanup_loop,
            daemon=True,
            name="FlowManager-Cleanup"
        )
        self._cleanup_thread.start()
    
    def stop(self) -> None:
        """Stop the flow manager."""
        self._running = False
        if self._cleanup_thread:
            self._cleanup_thread.join(timeout=5.0)
    
    def _cleanup_loop(self) -> None:
        """Background thread for cleaning up expired flows."""
        while self._running:
            time.sleep(self.cleanup_interval)
            self.cleanup_expired_flows()
    
    def update_flow(self, packet: PacketInfo) -> FlowStatistics:
        """Update flow stats with packet, creating new flow if needed."""
        start_time = time.perf_counter()
        
        flow_key = packet.flow_key
        timestamp = packet.timestamp
        timestamp_us = timestamp * 1_000_000  # Convert to microseconds
        
        with self._lock:
            if flow_key in self._flows:
                flow = self._flows[flow_key]
            else:
                if len(self._flows) >= self.max_flows:
                    self._evict_oldest_flow()
                
                flow = FlowStatistics(flow_key=flow_key)
                flow.start_time = timestamp
                flow.protocol = packet.protocol
                flow._active_start = timestamp_us
                flow._last_activity = timestamp_us
                flow._is_active = True
                self._flows[flow_key] = flow
                self._total_flows_created += 1
            
            flow.last_seen = timestamp
            flow.flow_duration = max(0, (timestamp - flow.start_time) * 1_000_000)  # microseconds
            
            if flow.last_packet_time > 0:
                flow_iat = max(0, (timestamp - flow.last_packet_time) * 1_000_000)
                self._bounded_append(flow.flow_iat, flow_iat, flow._max_list_length)
                
                if flow_iat > flow.active_threshold:
                    if flow._is_active:
                        active_duration = flow._last_activity - flow._active_start
                        if active_duration > 0:
                            self._bounded_append(flow.active_times, active_duration, 500)
                        self._bounded_append(flow.idle_times, flow_iat, 500)
                        flow._is_active = False
                    else:
                        self._bounded_append(flow.idle_times, flow_iat, 500)
                    flow._active_start = timestamp_us
                
                flow._last_activity = timestamp_us
            
            flow.last_packet_time = timestamp
            
            if packet.direction == "forward":
                self._update_forward(flow, packet, timestamp, timestamp_us)
            else:
                self._update_backward(flow, packet, timestamp, timestamp_us)
            
            self._update_tcp_flags(flow, packet)
            
            total_packets = flow.total_fwd_packets + flow.total_bwd_packets
            flow.classification_ready = total_packets >= self.min_packets
            
            if packet.tcp_flags_dict.get('FIN') or packet.tcp_flags_dict.get('RST'):
                flow.is_complete = True
            
            self._total_packets_processed += 1
        
        update_time = time.perf_counter() - start_time
        if len(self._update_times) < self._max_update_times:
            self._update_times.append(update_time)
        else:
            self._update_times[len(self._update_times) % self._max_update_times] = update_time
        
        return flow
    
    def _update_forward(
        self,
        flow: FlowStatistics,
        packet: PacketInfo,
        timestamp: float,
        timestamp_us: float
    ) -> None:
        """
        Update forward direction statistics.
        """
        flow.total_fwd_packets += 1
        flow.total_fwd_bytes += packet.total_len
        self._bounded_append(flow.fwd_packet_lengths, packet.total_len, flow._max_list_length)
        flow.fwd_header_length += packet.header_len
        
        if flow.last_fwd_time > 0:
            fwd_iat = max(0, (timestamp - flow.last_fwd_time) * 1_000_000)
            self._bounded_append(flow.fwd_iat, fwd_iat, flow._max_list_length)
        flow.last_fwd_time = timestamp
        
        if flow.init_fwd_win_bytes < 0 and packet.window_size > 0:
            flow.init_fwd_win_bytes = packet.window_size
        
        if packet.tcp_flags_dict.get('PSH'):
            flow.fwd_psh_flags += 1
        if packet.tcp_flags_dict.get('URG'):
            flow.fwd_urg_flags += 1
        
        if packet.payload_len > 0:
            flow.fwd_act_data_pkts += 1
            if flow.min_seg_size_forward == 0 or packet.payload_len < flow.min_seg_size_forward:
                flow.min_seg_size_forward = packet.payload_len
    
    def _update_backward(
        self,
        flow: FlowStatistics,
        packet: PacketInfo,
        timestamp: float,
        timestamp_us: float
    ) -> None:
        """
        Update backward direction statistics.
        """
        flow.total_bwd_packets += 1
        flow.total_bwd_bytes += packet.total_len
        self._bounded_append(flow.bwd_packet_lengths, packet.total_len, flow._max_list_length)
        flow.bwd_header_length += packet.header_len
        
        if flow.last_bwd_time > 0:
            bwd_iat = max(0, (timestamp - flow.last_bwd_time) * 1_000_000)
            self._bounded_append(flow.bwd_iat, bwd_iat, flow._max_list_length)
        flow.last_bwd_time = timestamp
        
        if flow.init_bwd_win_bytes < 0 and packet.window_size > 0:
            flow.init_bwd_win_bytes = packet.window_size
    
    def _update_tcp_flags(self, flow: FlowStatistics, packet: PacketInfo) -> None:
        """
        Update TCP flag counts.
        """
        flags = packet.tcp_flags_dict
        if not flags:
            return
        
        if flags.get('SYN'):
            flow.syn_flag_count += 1
        if flags.get('FIN'):
            flow.fin_flag_count += 1
        if flags.get('RST'):
            flow.rst_flag_count += 1
        if flags.get('PSH'):
            flow.psh_flag_count += 1
        if flags.get('ACK'):
            flow.ack_flag_count += 1
        if flags.get('URG'):
            flow.urg_flag_count += 1
        if flags.get('ECE'):
            flow.ece_flag_count += 1
        if flags.get('CWR'):
            flow.cwe_flag_count += 1
    
    def _evict_oldest_flow(self) -> None:
        """Evict the oldest flow from the table."""
        if not self._flows:
            return
        
        oldest_key = min(self._flows.keys(), key=lambda k: self._flows[k].last_seen)
        del self._flows[oldest_key]
        self._total_flows_expired += 1
    
    def cleanup_expired_flows(self) -> int:
        """
        Remove flows that have been inactive for longer than timeout.
        """
        current_time = time.time()
        cutoff_time = current_time - self.flow_timeout
        
        with self._lock:
            expired_keys = [
                key for key, flow in self._flows.items()
                if flow.last_seen < cutoff_time
            ]
            
            for key in expired_keys:
                del self._flows[key]
                self._total_flows_expired += 1
        
        return len(expired_keys)
    
    def get_flow(self, flow_key: Tuple) -> Optional[FlowStatistics]:
        """
        Get flow statistics by flow key.
            FlowStatistics or None if not found
        """
        with self._lock:
            return self._flows.get(flow_key)
    
    def get_ready_flows(self) -> List[FlowStatistics]:
        """
        Get all flows ready for classification.
        """
        with self._lock:
            return [
                flow for flow in self._flows.values()
                if flow.classification_ready
            ]
    
    def get_all_flows(self) -> List[FlowStatistics]:
        """
        Get all active flows.
        """
        with self._lock:
            return list(self._flows.values())
    
    def remove_flow(self, flow_key: Tuple) -> bool:
        """
        Remove a flow from the table.
            True if flow was removed, False if not found
        """
        with self._lock:
            if flow_key in self._flows:
                del self._flows[flow_key]
                return True
            return False
    
    def clear_all_flows(self) -> int:
        """
        Clear all flows from the table.
        """
        with self._lock:
            count = len(self._flows)
            self._flows.clear()
            return count
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get flow manager statistics.
        """
        with self._lock:
            active_flows = len(self._flows)
            ready_flows = sum(1 for f in self._flows.values() if f.classification_ready)
        
        avg_update_time = (
            np.mean(self._update_times) if self._update_times else 0
        )
        
        return {
            'active_flows': active_flows,
            'ready_flows': ready_flows,
            'total_flows_created': self._total_flows_created,
            'total_flows_expired': self._total_flows_expired,
            'total_packets_processed': self._total_packets_processed,
            'avg_update_time_us': avg_update_time * 1_000_000,
            'max_flows_capacity': self.max_flows,
            'utilization_pct': (active_flows / self.max_flows) * 100
        }
    
    def export_flows(self) -> List[Dict[str, Any]]:
        """
        Export all flows as dictionaries for serialization.
        """
        with self._lock:
            flows = []
            for flow in self._flows.values():
                flows.append({
                    'flow_key': flow.flow_key,
                    'src_ip': flow.src_ip,
                    'dst_ip': flow.dst_ip,
                    'src_port': flow.src_port,
                    'dst_port': flow.dst_port,
                    'protocol': flow.protocol,
                    'start_time': flow.start_time,
                    'last_seen': flow.last_seen,
                    'duration_us': flow.flow_duration,
                    'total_fwd_packets': flow.total_fwd_packets,
                    'total_bwd_packets': flow.total_bwd_packets,
                    'total_fwd_bytes': flow.total_fwd_bytes,
                    'total_bwd_bytes': flow.total_bwd_bytes,
                    'classification_ready': flow.classification_ready,
                    'is_complete': flow.is_complete,
                    'last_action': flow.last_action
                })
            return flows
    
    def __len__(self) -> int:
        """Return number of active flows."""
        return len(self._flows)
    
    def __contains__(self, flow_key: Tuple) -> bool:
        """Check if flow exists."""
        return flow_key in self._flows


def create_flow_manager(config: Dict[str, Any]) -> FlowManager:
    """
    Factory function to create FlowManager from configuration.
        Configured FlowManager instance
    """
    flow_config = config.get('flow', {})
    
    return FlowManager(
        flow_timeout=flow_config.get('timeout', 120.0),
        min_packets_for_classification=flow_config.get('min_packets_for_classification', 10),
        max_flows=flow_config.get('max_flows', 1000000),
        cleanup_interval=flow_config.get('cleanup_interval', 30.0)
    )


if __name__ == "__main__":
    from .packet_capture import PacketInfo
    
    manager = FlowManager(flow_timeout=60, min_packets_for_classification=5)
    manager.start()
    
    flow_key = ("192.168.1.1", "10.0.0.1", 12345, 80, 6)
    
    for i in range(20):
        packet = PacketInfo(
            timestamp=time.time() + i * 0.01,
            src_ip="192.168.1.1",
            dst_ip="10.0.0.1",
            src_port=12345,
            dst_port=80,
            protocol=6,
            payload_len=100 + i * 10,
            header_len=20,
            total_len=120 + i * 10,
            tcp_flags=0x18 if i % 2 == 0 else 0x10,  # PSH+ACK or ACK
            tcp_flags_dict={'PSH': i % 2 == 0, 'ACK': True},
            direction="forward" if i % 2 == 0 else "backward",
            flow_key=flow_key,
            window_size=65535
        )
        
        flow = manager.update_flow(packet)
        
        if flow.classification_ready:
            print(f"Flow ready after {i+1} packets")
            print(f"  Forward: {flow.total_fwd_packets} pkts, {flow.total_fwd_bytes} bytes")
            print(f"  Backward: {flow.total_bwd_packets} pkts, {flow.total_bwd_bytes} bytes")
            print(f"  Duration: {flow.flow_duration:.2f} µs")
    
    stats = manager.get_stats()
    print(f"\nFlow Manager Stats:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    manager.stop()
