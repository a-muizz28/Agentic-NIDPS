"""
Packet capture using Scapy with live and PCAP replay modes.
Groups packets into bidirectional flows using 5-tuple keys.
"""

import time
import threading
from typing import Dict, Optional, Callable, Tuple, Any, Union
from dataclasses import dataclass, field
from collections import deque
from enum import Enum, auto

try:
    from scapy.all import (
        sniff, rdpcap, IP, TCP, UDP, ICMP, Raw,
        Packet as ScapyPacket, conf, get_if_list, IFACES
    )
    from scapy.layers.inet import IP as IPLayer
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False
    ScapyPacket = Any
    IFACES = None

import sys
import logging

logger = logging.getLogger('fast_path.packet_capture')


def resolve_interface_name(interface: str) -> str:
    """Map friendly interface names (e.g. 'Wi-Fi') to device paths on Windows."""
    if not SCAPY_AVAILABLE or IFACES is None:
        return interface
    
    available = get_if_list()
    if interface in available:
        return interface
    
    if sys.platform == 'win32':
        interface_lower = interface.lower()
        
        for iface in IFACES.values():
            if hasattr(iface, 'name') and iface.name:
                if interface_lower == iface.name.lower():
                    device_name = getattr(iface, 'network_name', iface.name)
                    logger.info(f"Resolved '{interface}' to '{device_name}' (friendly: {iface.name})")
                    return device_name
            
            if hasattr(iface, 'description') and iface.description:
                if interface_lower in iface.description.lower():
                    device_name = getattr(iface, 'network_name', iface.name)
                    logger.info(f"Resolved '{interface}' to '{device_name}' ({iface.description})")
                    return device_name
            
            if hasattr(iface, 'guid') and iface.guid:
                if interface_lower in iface.guid.lower():
                    device_name = getattr(iface, 'network_name', iface.name)
                    logger.info(f"Resolved '{interface}' to '{device_name}' (GUID match)")
                    return device_name
    
    logger.warning(f"Could not resolve interface '{interface}'. Available: {available}")
    return interface

import numpy as np


class CaptureMode(Enum):
    """Packet capture mode enumeration."""
    LIVE = auto()
    REPLAY = auto()


@dataclass
class PacketInfo:
    """Parsed packet data for flow processing."""
    timestamp: float
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    payload_len: int
    header_len: int
    total_len: int
    tcp_flags: int = 0
    tcp_flags_dict: Dict[str, bool] = field(default_factory=dict)
    ip_ttl: int = 64
    ip_tos: int = 0
    window_size: int = 0
    raw_packet: Optional[Any] = None
    direction: str = "forward"
    flow_key: Optional[Tuple] = None
    processing_time: float = 0.0


class PacketCapture:
    """Scapy-based packet capture with live and PCAP replay support."""
    
    TCP_FIN = 0x01
    TCP_SYN = 0x02
    TCP_RST = 0x04
    TCP_PSH = 0x08
    TCP_ACK = 0x10
    TCP_URG = 0x20
    TCP_ECE = 0x40
    TCP_CWR = 0x80
    
    def __init__(
        self,
        interface: str = "eth0",
        mode: CaptureMode = CaptureMode.LIVE,
        pcap_file: Optional[str] = None,
        bpf_filter: str = "ip",
        promiscuous: bool = True,
        snap_len: int = 65535,
        packet_callback: Optional[Callable[[PacketInfo], None]] = None
    ):
        if not SCAPY_AVAILABLE:
            raise ImportError(
                "Scapy is required for packet capture. "
                "Install with: pip install scapy"
            )
        
        self.interface = resolve_interface_name(interface)
        self._original_interface = interface
        self.mode = mode
        
        self._last_error: Optional[str] = None
        self.pcap_file = pcap_file
        self.bpf_filter = bpf_filter
        self.promiscuous = promiscuous
        self.snap_len = snap_len
        self.packet_callback = packet_callback
        
        self._packets_captured = 0
        self._packets_processed = 0
        self._packets_dropped = 0
        self._bytes_captured = 0
        self._start_time: Optional[float] = None
        self._last_packet_time: Optional[float] = None
        
        self._known_flows: Dict[Tuple, float] = {}
        
        self._running = False
        self._capture_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        
        self._packet_buffer: deque = deque(maxlen=10000)
        
        conf.sniff_promisc = promiscuous
        
    def _create_flow_key(
        self,
        src_ip: str,
        dst_ip: str,
        src_port: int,
        dst_port: int,
        protocol: int
    ) -> Tuple[str, str, int, int, int]:
        """
        Create a canonical 5-tuple flow key.
        
        The key is ordered so that the same flow always has the same key
        regardless of packet direction. We use lexicographic ordering
        of (IP, port) pairs to ensure consistency.
            Canonical 5-tuple: (ip1, ip2, port1, port2, protocol)
        """
        if (src_ip, src_port) <= (dst_ip, dst_port):
            return (src_ip, dst_ip, src_port, dst_port, protocol)
        else:
            return (dst_ip, src_ip, dst_port, src_port, protocol)
    
    def _determine_direction(
        self,
        src_ip: str,
        src_port: int,
        flow_key: Tuple,
        timestamp: float
    ) -> str:
        """
        Determine if packet is forward or backward direction in flow.
        
        The first packet seen defines the forward direction.
            'forward' or 'backward'
        """
        if flow_key not in self._known_flows:
            self._known_flows[flow_key] = timestamp
            return "forward"
        
        if (src_ip, src_port) == (flow_key[0], flow_key[2]):
            return "forward"
        else:
            return "backward"
    
    def _parse_tcp_flags(self, flags: int) -> Dict[str, bool]:
        """
        Parse TCP flags integer into dictionary.
            Dictionary with flag names as keys and bool values
        """
        return {
            'FIN': bool(flags & self.TCP_FIN),
            'SYN': bool(flags & self.TCP_SYN),
            'RST': bool(flags & self.TCP_RST),
            'PSH': bool(flags & self.TCP_PSH),
            'ACK': bool(flags & self.TCP_ACK),
            'URG': bool(flags & self.TCP_URG),
            'ECE': bool(flags & self.TCP_ECE),
            'CWR': bool(flags & self.TCP_CWR)
        }
    
    def _process_packet(self, packet: ScapyPacket) -> Optional[PacketInfo]:
        """Convert Scapy packet to PacketInfo struct."""
        start_time = time.perf_counter()
        
        if not packet.haslayer(IP):
            return None
        
        try:
            ip_layer = packet[IP]
            
            src_ip = ip_layer.src
            dst_ip = ip_layer.dst
            protocol = ip_layer.proto
            total_len = ip_layer.len
            header_len = ip_layer.ihl * 4  # IHL is in 32-bit words
            ip_ttl = ip_layer.ttl
            ip_tos = ip_layer.tos
            
            src_port = 0
            dst_port = 0
            tcp_flags = 0
            tcp_flags_dict = {}
            window_size = 0
            payload_len = 0
            
            if protocol == 6 and packet.haslayer(TCP):  # TCP
                tcp_layer = packet[TCP]
                src_port = tcp_layer.sport
                dst_port = tcp_layer.dport
                tcp_flags = int(tcp_layer.flags)
                tcp_flags_dict = self._parse_tcp_flags(tcp_flags)
                window_size = tcp_layer.window
                tcp_header_len = tcp_layer.dataofs * 4 if tcp_layer.dataofs else 20
                payload_len = total_len - header_len - tcp_header_len
                
            elif protocol == 17 and packet.haslayer(UDP):  # UDP
                udp_layer = packet[UDP]
                src_port = udp_layer.sport
                dst_port = udp_layer.dport
                payload_len = total_len - header_len - 8
                
            elif protocol == 1 and packet.haslayer(ICMP):  # ICMP
                icmp_layer = packet[ICMP]
                src_port = icmp_layer.type
                dst_port = icmp_layer.code
                payload_len = total_len - header_len - 8  # ICMP header is 8 bytes
            
            flow_key = self._create_flow_key(
                src_ip, dst_ip, src_port, dst_port, protocol
            )
            
            timestamp = float(packet.time)
            direction = self._determine_direction(
                src_ip, src_port, flow_key, timestamp
            )
            
            processing_time = time.perf_counter() - start_time
            
            packet_info = PacketInfo(
                timestamp=timestamp,
                src_ip=src_ip,
                dst_ip=dst_ip,
                src_port=src_port,
                dst_port=dst_port,
                protocol=protocol,
                payload_len=max(0, payload_len),  # Ensure non-negative
                header_len=header_len,
                total_len=total_len,
                tcp_flags=tcp_flags,
                tcp_flags_dict=tcp_flags_dict,
                ip_ttl=ip_ttl,
                ip_tos=ip_tos,
                window_size=window_size,
                raw_packet=packet,
                direction=direction,
                flow_key=flow_key,
                processing_time=processing_time
            )
            
            self._packets_processed += 1
            self._bytes_captured += total_len
            self._last_packet_time = timestamp
            
            return packet_info
            
        except Exception as e:
            self._packets_dropped += 1
            return None
    
    def _packet_handler(self, packet: ScapyPacket) -> None:
        """
        Internal packet handler called by Scapy sniff.
        """
        self._packets_captured += 1
        
        packet_info = self._process_packet(packet)
        
        if packet_info is not None:
            self._packet_buffer.append(packet_info)
            
            if self.packet_callback:
                try:
                    self.packet_callback(packet_info)
                except Exception:
                    pass  # Don't let callback errors stop capture
    
    def start_capture(self, timeout: Optional[float] = None) -> None:
        """
        Start packet capture in a background thread.
        """
        if self._running:
            return
        
        self._running = True
        self._stop_event.clear()
        self._start_time = time.time()
        
        if self.mode == CaptureMode.LIVE:
            self._capture_thread = threading.Thread(
                target=self._live_capture_loop,
                args=(timeout,),
                daemon=True,
                name="PacketCapture-Live"
            )
        else:
            self._capture_thread = threading.Thread(
                target=self._replay_capture_loop,
                daemon=True,
                name="PacketCapture-Replay"
            )
        
        self._capture_thread.start()
    
    def _live_capture_loop(self, timeout: Optional[float]) -> None:
        """
        Main loop for live packet capture.
        """
        logger.info(f"Starting live capture on interface: {self.interface}")
        logger.info(f"Original interface name: {self._original_interface}")
        logger.info(f"BPF filter: {self.bpf_filter}")
        
        try:
            available = get_if_list()
            logger.info(f"Available interfaces: {available}")
        except Exception as e:
            logger.warning(f"Could not list interfaces: {e}")
        
        try:
            sniff(
                iface=self.interface,
                filter=self.bpf_filter,
                prn=self._packet_handler,
                store=False,  # Don't store packets in memory
                stop_filter=lambda _: self._stop_event.is_set(),
                timeout=timeout
            )
        except PermissionError as e:
            self._last_error = f"Permission denied: {e}. Run as Administrator."
            logger.error(self._last_error)
        except OSError as e:
            self._last_error = f"Interface error: {e}. Check interface name."
            logger.error(self._last_error)
            logger.error(f"Tried interface: {self.interface}")
            if IFACES:
                logger.error("Available interfaces:")
                for iface in IFACES.values():
                    desc = getattr(iface, 'description', '')
                    net_name = getattr(iface, 'network_name', '')
                    logger.error(f"  {iface.name}: {desc} [{net_name}]")
        except Exception as e:
            self._last_error = f"Capture error: {type(e).__name__}: {e}"
            logger.error(self._last_error)
        finally:
            self._running = False
            if self._packets_captured == 0 and self._last_error:
                logger.error(f"Capture ended with 0 packets. Last error: {self._last_error}")
    
    def _replay_capture_loop(self) -> None:
        """
        Main loop for PCAP file replay.
        
        Replays packets at their original timing or as fast as possible.
        """
        if not self.pcap_file:
            self._running = False
            return
        
        try:
            packets = rdpcap(self.pcap_file)
            
            first_ts = None
            for packet in packets:
                if self._stop_event.is_set():
                    break
                
                self._packet_handler(packet)
                
            self._running = False
            
        except Exception as e:
            pass
        finally:
            self._running = False
    
    def stop_capture(self) -> None:
        """Stop packet capture gracefully."""
        self._stop_event.set()
        self._running = False
        
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=5.0)
    
    def get_packet(self, block: bool = True, timeout: float = 1.0) -> Optional[PacketInfo]:
        """
        Get next packet from buffer.
            PacketInfo or None if timeout/empty
        """
        if not block:
            if self._packet_buffer:
                return self._packet_buffer.popleft()
            return None
        
        start = time.time()
        while time.time() - start < timeout:
            if self._packet_buffer:
                return self._packet_buffer.popleft()
            if not self._running:
                break
            time.sleep(0.0001)  # 100us sleep
        
        return None
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get capture statistics.
        """
        elapsed = time.time() - self._start_time if self._start_time else 0
        
        return {
            'packets_captured': self._packets_captured,
            'packets_processed': self._packets_processed,
            'packets_dropped': self._packets_dropped,
            'bytes_captured': self._bytes_captured,
            'elapsed_time': elapsed,
            'packets_per_second': self._packets_processed / elapsed if elapsed > 0 else 0,
            'bytes_per_second': self._bytes_captured / elapsed if elapsed > 0 else 0,
            'active_flows': len(self._known_flows),
            'buffer_size': len(self._packet_buffer),
            'running': self._running
        }
    
    def clear_flow_cache(self, older_than: Optional[float] = None) -> int:
        """
        Clear flow direction cache.
            Number of flows cleared
        """
        if older_than is None:
            count = len(self._known_flows)
            self._known_flows.clear()
            return count
        
        to_remove = [
            k for k, v in self._known_flows.items()
            if v < older_than
        ]
        for k in to_remove:
            del self._known_flows[k]
        
        return len(to_remove)
    
    @property
    def is_running(self) -> bool:
        """Check if capture is currently running."""
        return self._running
    
    def __enter__(self) -> 'PacketCapture':
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit - ensure capture is stopped."""
        self.stop_capture()


def create_packet_capture(config: Dict[str, Any]) -> PacketCapture:
    """
    Factory function to create PacketCapture from configuration.
        Configured PacketCapture instance
    """
    network_config = config.get('network', {})
    
    mode = CaptureMode.REPLAY if network_config.get('mode') == 'replay' else CaptureMode.LIVE
    
    return PacketCapture(
        interface=network_config.get('interface', 'eth0'),
        mode=mode,
        pcap_file=network_config.get('pcap_file'),
        bpf_filter=network_config.get('bpf_filter', 'ip'),
        promiscuous=network_config.get('promiscuous', True),
        snap_len=network_config.get('snap_len', 65535)
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Packet Capture Test")
    parser.add_argument('--interface', '-i', default='eth0', help='Network interface')
    parser.add_argument('--mode', '-m', choices=['live', 'replay'], default='live')
    parser.add_argument('--pcap', '-p', help='PCAP file for replay mode')
    parser.add_argument('--count', '-c', type=int, default=100, help='Packets to capture')
    
    args = parser.parse_args()
    
    mode = CaptureMode.REPLAY if args.mode == 'replay' else CaptureMode.LIVE
    
    def packet_callback(pkt: PacketInfo):
        print(f"[{pkt.direction:8s}] {pkt.src_ip}:{pkt.src_port} -> "
              f"{pkt.dst_ip}:{pkt.dst_port} proto={pkt.protocol} "
              f"len={pkt.total_len} time={pkt.processing_time*1e6:.1f}µs")
    
    capture = PacketCapture(
        interface=args.interface,
        mode=mode,
        pcap_file=args.pcap,
        packet_callback=packet_callback
    )
    
    print(f"Starting capture on {args.interface} in {args.mode} mode...")
    capture.start_capture()
    
    try:
        count = 0
        while count < args.count and capture.is_running:
            time.sleep(0.1)
            stats = capture.get_stats()
            count = stats['packets_processed']
    except KeyboardInterrupt:
        print("\nStopping capture...")
    finally:
        capture.stop_capture()
        stats = capture.get_stats()
        print(f"\nCapture Statistics:")
        print(f"  Packets captured: {stats['packets_captured']}")
        print(f"  Packets processed: {stats['packets_processed']}")
        print(f"  Packets dropped: {stats['packets_dropped']}")
        print(f"  Bytes captured: {stats['bytes_captured']}")
        print(f"  Active flows: {stats['active_flows']}")
        print(f"  Packets/sec: {stats['packets_per_second']:.2f}")
