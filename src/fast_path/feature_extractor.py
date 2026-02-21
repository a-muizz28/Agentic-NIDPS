"""
Feature extraction for the 71 CICIDS-2018 features used by XGBoost.
"""

import time
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

from .flow_manager import FlowStatistics


FEATURE_NAMES = [
    "ACK Flag Cnt", "Active Max", "Active Mean", "Active Min", "Active Std",
    "Bwd Header Len", "Bwd IAT Max", "Bwd IAT Mean", "Bwd IAT Min", "Bwd IAT Std",
    "Bwd IAT Tot", "Bwd Pkt Len Max", "Bwd Pkt Len Mean", "Bwd Pkt Len Min",
    "Bwd Pkt Len Std", "Bwd Pkts/s", "Bwd Seg Size Avg", "CWE Flag Count",
    "Down/Up Ratio", "Dst Port", "ECE Flag Cnt", "FIN Flag Cnt", "Flow Byts/s",
    "Flow Duration", "Flow IAT Max", "Flow IAT Mean", "Flow IAT Min", "Flow IAT Std",
    "Flow Pkts/s", "Fwd Act Data Pkts", "Fwd Header Len", "Fwd IAT Max",
    "Fwd IAT Mean", "Fwd IAT Min", "Fwd IAT Std", "Fwd IAT Tot", "Fwd PSH Flags",
    "Fwd Pkt Len Max", "Fwd Pkt Len Mean", "Fwd Pkt Len Min", "Fwd Pkt Len Std",
    "Fwd Pkts/s", "Fwd Seg Size Avg", "Fwd Seg Size Min", "Fwd URG Flags",
    "Idle Max", "Idle Mean", "Idle Min", "Idle Std", "Init Bwd Win Byts",
    "Init Fwd Win Byts", "PSH Flag Cnt", "Pkt Len Max", "Pkt Len Mean",
    "Pkt Len Min", "Pkt Len Std", "Pkt Len Var", "Pkt Size Avg", "Protocol",
    "RST Flag Cnt", "SYN Flag Cnt", "Src Port", "Subflow Bwd Byts",
    "Subflow Bwd Pkts", "Subflow Fwd Byts", "Subflow Fwd Pkts", "Tot Bwd Pkts",
    "Tot Fwd Pkts", "TotLen Bwd Pkts", "TotLen Fwd Pkts", "URG Flag Cnt"
]

FEATURE_INDEX = {name: idx for idx, name in enumerate(FEATURE_NAMES)}

NUM_FEATURES = 71


class FeatureExtractor:
    """Computes 71 CICIDS-2018 features from flow statistics."""
    
    def __init__(self, cache_enabled: bool = True):
        self.feature_names = FEATURE_NAMES
        self.num_features = NUM_FEATURES
        self.cache_enabled = cache_enabled
        
        self._feature_buffer = np.zeros(NUM_FEATURES, dtype=np.float64)
        
        self._cache: Dict[Tuple, Tuple[int, np.ndarray]] = {}
        self._max_cache_size = 10000
        
        self._extraction_times: List[float] = []
        self._max_times = 1000
    
    def extract_features(self, flow: FlowStatistics) -> np.ndarray:
        """Extract 71 CICIDS features from flow statistics."""
        start_time = time.perf_counter()
        
        total_packets = flow.total_fwd_packets + flow.total_bwd_packets
        if self.cache_enabled and flow.flow_key in self._cache:
            cached_count, cached_features = self._cache[flow.flow_key]
            if cached_count == total_packets:
                return cached_features.reshape(1, -1)
        
        features = self._feature_buffer
        features.fill(0.0)
        


        
        duration_us = max(flow.flow_duration, 1.0)  # Avoid division by zero
        duration_s = duration_us / 1_000_000.0
        
        fwd_packets = flow.total_fwd_packets
        bwd_packets = flow.total_bwd_packets
        total_packets = fwd_packets + bwd_packets
        
        fwd_bytes = flow.total_fwd_bytes
        bwd_bytes = flow.total_bwd_bytes
        total_bytes = fwd_bytes + bwd_bytes
        
        fwd_lens = np.array(flow.fwd_packet_lengths, dtype=np.float64) if flow.fwd_packet_lengths else np.array([0.0])
        bwd_lens = np.array(flow.bwd_packet_lengths, dtype=np.float64) if flow.bwd_packet_lengths else np.array([0.0])
        all_lens = np.concatenate([fwd_lens, bwd_lens]) if total_packets > 0 else np.array([0.0])
        
        fwd_iats = np.array(flow.fwd_iat, dtype=np.float64) if flow.fwd_iat else np.array([0.0])
        bwd_iats = np.array(flow.bwd_iat, dtype=np.float64) if flow.bwd_iat else np.array([0.0])
        flow_iats = np.array(flow.flow_iat, dtype=np.float64) if flow.flow_iat else np.array([0.0])
        
        active_times = np.array(flow.active_times, dtype=np.float64) if flow.active_times else np.array([0.0])
        idle_times = np.array(flow.idle_times, dtype=np.float64) if flow.idle_times else np.array([0.0])
        
        features[0] = flow.ack_flag_count
        
        features[1] = np.max(active_times) if len(active_times) > 0 else 0.0  # Active Max
        features[2] = np.mean(active_times) if len(active_times) > 0 else 0.0  # Active Mean
        features[3] = np.min(active_times) if len(active_times) > 0 else 0.0  # Active Min
        features[4] = np.std(active_times) if len(active_times) > 1 else 0.0  # Active Std
        
        features[5] = flow.bwd_header_length
        
        features[6] = np.max(bwd_iats) if len(bwd_iats) > 0 else 0.0  # Bwd IAT Max
        features[7] = np.mean(bwd_iats) if len(bwd_iats) > 0 else 0.0  # Bwd IAT Mean
        features[8] = np.min(bwd_iats) if len(bwd_iats) > 0 else 0.0  # Bwd IAT Min
        features[9] = np.std(bwd_iats) if len(bwd_iats) > 1 else 0.0  # Bwd IAT Std
        features[10] = np.sum(bwd_iats)  # Bwd IAT Tot
        
        features[11] = np.max(bwd_lens) if len(bwd_lens) > 0 else 0.0  # Bwd Pkt Len Max
        features[12] = np.mean(bwd_lens) if len(bwd_lens) > 0 else 0.0  # Bwd Pkt Len Mean
        features[13] = np.min(bwd_lens) if len(bwd_lens) > 0 else 0.0  # Bwd Pkt Len Min
        features[14] = np.std(bwd_lens) if len(bwd_lens) > 1 else 0.0  # Bwd Pkt Len Std
        
        features[15] = bwd_packets / duration_s if duration_s > 0 else 0.0
        
        features[16] = np.mean(bwd_lens) if len(bwd_lens) > 0 else 0.0
        
        features[17] = flow.cwe_flag_count
        
        features[18] = bwd_packets / fwd_packets if fwd_packets > 0 else 0.0
        
        features[19] = flow.dst_port
        
        features[20] = flow.ece_flag_count
        
        features[21] = flow.fin_flag_count
        
        features[22] = total_bytes / duration_s if duration_s > 0 else 0.0
        
        features[23] = duration_us
        
        features[24] = np.max(flow_iats) if len(flow_iats) > 0 else 0.0  # Flow IAT Max
        features[25] = np.mean(flow_iats) if len(flow_iats) > 0 else 0.0  # Flow IAT Mean
        features[26] = np.min(flow_iats) if len(flow_iats) > 0 else 0.0  # Flow IAT Min
        features[27] = np.std(flow_iats) if len(flow_iats) > 1 else 0.0  # Flow IAT Std
        
        features[28] = total_packets / duration_s if duration_s > 0 else 0.0
        
        features[29] = flow.fwd_act_data_pkts
        
        features[30] = flow.fwd_header_length
        
        features[31] = np.max(fwd_iats) if len(fwd_iats) > 0 else 0.0  # Fwd IAT Max
        features[32] = np.mean(fwd_iats) if len(fwd_iats) > 0 else 0.0  # Fwd IAT Mean
        features[33] = np.min(fwd_iats) if len(fwd_iats) > 0 else 0.0  # Fwd IAT Min
        features[34] = np.std(fwd_iats) if len(fwd_iats) > 1 else 0.0  # Fwd IAT Std
        features[35] = np.sum(fwd_iats)  # Fwd IAT Tot
        
        features[36] = flow.fwd_psh_flags
        
        features[37] = np.max(fwd_lens) if len(fwd_lens) > 0 else 0.0  # Fwd Pkt Len Max
        features[38] = np.mean(fwd_lens) if len(fwd_lens) > 0 else 0.0  # Fwd Pkt Len Mean
        features[39] = np.min(fwd_lens) if len(fwd_lens) > 0 else 0.0  # Fwd Pkt Len Min
        features[40] = np.std(fwd_lens) if len(fwd_lens) > 1 else 0.0  # Fwd Pkt Len Std
        
        features[41] = fwd_packets / duration_s if duration_s > 0 else 0.0
        
        features[42] = np.mean(fwd_lens) if len(fwd_lens) > 0 else 0.0
        
        features[43] = flow.min_seg_size_forward
        
        features[44] = flow.fwd_urg_flags
        
        features[45] = np.max(idle_times) if len(idle_times) > 0 else 0.0  # Idle Max
        features[46] = np.mean(idle_times) if len(idle_times) > 0 else 0.0  # Idle Mean
        features[47] = np.min(idle_times) if len(idle_times) > 0 else 0.0  # Idle Min
        features[48] = np.std(idle_times) if len(idle_times) > 1 else 0.0  # Idle Std
        
        features[49] = flow.init_bwd_win_bytes if flow.init_bwd_win_bytes >= 0 else 0
        features[50] = flow.init_fwd_win_bytes if flow.init_fwd_win_bytes >= 0 else 0
        
        features[51] = flow.psh_flag_count
        
        features[52] = np.max(all_lens) if len(all_lens) > 0 else 0.0  # Pkt Len Max
        features[53] = np.mean(all_lens) if len(all_lens) > 0 else 0.0  # Pkt Len Mean
        features[54] = np.min(all_lens) if len(all_lens) > 0 else 0.0  # Pkt Len Min
        features[55] = np.std(all_lens) if len(all_lens) > 1 else 0.0  # Pkt Len Std
        features[56] = np.var(all_lens) if len(all_lens) > 1 else 0.0  # Pkt Len Var
        features[57] = np.mean(all_lens) if len(all_lens) > 0 else 0.0  # Pkt Size Avg
        
        features[58] = flow.protocol
        
        features[59] = flow.rst_flag_count
        
        features[60] = flow.syn_flag_count
        
        features[61] = flow.src_port
        
        features[62] = bwd_bytes  # Subflow Bwd Byts
        features[63] = bwd_packets  # Subflow Bwd Pkts
        features[64] = fwd_bytes  # Subflow Fwd Byts
        features[65] = fwd_packets  # Subflow Fwd Pkts
        
        features[66] = bwd_packets  # Tot Bwd Pkts
        features[67] = fwd_packets  # Tot Fwd Pkts
        
        features[68] = bwd_bytes  # TotLen Bwd Pkts
        features[69] = fwd_bytes  # TotLen Fwd Pkts
        
        features[70] = flow.urg_flag_count
        
        features = np.nan_to_num(features, nan=0.0, posinf=1e10, neginf=-1e10)
        
        result = features.copy()
        
        if self.cache_enabled:
            if len(self._cache) >= self._max_cache_size:
                keys = list(self._cache.keys())[:self._max_cache_size // 2]
                for k in keys:
                    del self._cache[k]
            self._cache[flow.flow_key] = (total_packets, result)
        
        extraction_time = time.perf_counter() - start_time
        if len(self._extraction_times) < self._max_times:
            self._extraction_times.append(extraction_time)
            self._extraction_counter = getattr(self, '_extraction_counter', 0) + 1
        else:
            if not hasattr(self, '_extraction_counter'):
                self._extraction_counter = self._max_times
            idx = self._extraction_counter % self._max_times
            self._extraction_times[idx] = extraction_time
            self._extraction_counter += 1
        
        return result.reshape(1, -1)
    
    def extract_features_batch(
        self,
        flows: List[FlowStatistics]
    ) -> np.ndarray:
        """
        Extract features for multiple flows (batch processing).
            NumPy array of shape (n_flows, 71)
        """
        if not flows:
            return np.zeros((0, NUM_FEATURES), dtype=np.float64)
        
        batch_features = np.zeros((len(flows), NUM_FEATURES), dtype=np.float64)
        
        for i, flow in enumerate(flows):
            batch_features[i, :] = self.extract_features(flow).flatten()
        
        return batch_features
    
    def get_feature_names(self) -> List[str]:
        """
        Get list of feature names in order.
        """
        return self.feature_names.copy()
    
    def get_feature_index(self, feature_name: str) -> int:
        """
        Get index of a feature by name.
            Index of the feature (0-70)
            
        Raises:
            KeyError: If feature name not found
        """
        return FEATURE_INDEX[feature_name]
    
    def clear_cache(self) -> int:
        """
        Clear the feature cache.
        """
        count = len(self._cache)
        self._cache.clear()
        return count
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get feature extractor statistics.
        """
        avg_time = np.mean(self._extraction_times) if self._extraction_times else 0
        max_time = np.max(self._extraction_times) if self._extraction_times else 0
        
        return {
            'num_features': self.num_features,
            'cache_enabled': self.cache_enabled,
            'cache_size': len(self._cache),
            'avg_extraction_time_us': avg_time * 1_000_000,
            'max_extraction_time_us': max_time * 1_000_000,
            'extractions_tracked': len(self._extraction_times)
        }


class AnomalyFeatureExtractor:
    """Extracts 40-feature subset for Autoencoder from full flow features."""
    
    ANOMALY_FEATURE_NAMES = [
        "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
        "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
        "Bwd IAT Mean", "Bwd IAT Std", "Fwd Pkt Len Std", "Bwd Pkt Len Std",
        "Pkt Len Std", "Pkt Len Var", "Fwd Pkt Len Mean", "Bwd Pkt Len Mean",
        "Pkt Len Mean", "Flow Pkts/s", "Flow Byts/s", "Fwd Pkts/s",
        "Bwd Pkts/s", "Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts",
        "TotLen Fwd Pkts", "TotLen Bwd Pkts", "Down/Up Ratio", "SYN Flag Cnt",
        "FIN Flag Cnt", "RST Flag Cnt", "PSH Flag Cnt", "ACK Flag Cnt",
        "Fwd Seg Size Avg", "Bwd Seg Size Avg", "Active Mean", "Active Std",
        "Idle Mean", "Idle Std", "Init Fwd Win Byts", "Init Bwd Win Byts"
    ]
    
    ANOMALY_TO_FULL_INDEX = [
        FEATURE_INDEX[name] for name in ANOMALY_FEATURE_NAMES
    ]
    
    def __init__(self, base_extractor: Optional[FeatureExtractor] = None):
        """
        Initialize the anomaly feature extractor.
        """
        self.base_extractor = base_extractor or FeatureExtractor()
        self.feature_names = self.ANOMALY_FEATURE_NAMES
        self.num_features = len(self.ANOMALY_FEATURE_NAMES)
        self._index_mapping = np.array(self.ANOMALY_TO_FULL_INDEX, dtype=np.int32)
    
    def extract_features(self, flow: FlowStatistics) -> np.ndarray:
        """
        Extract 40 features for anomaly detection.
            NumPy array of shape (1, 40)
        """
        full_features = self.base_extractor.extract_features(flow).flatten()
        
        anomaly_features = full_features[self._index_mapping]
        
        return anomaly_features.reshape(1, -1)
    
    def extract_from_full_features(self, full_features: np.ndarray) -> np.ndarray:
        """
        Extract anomaly features from pre-computed full features.
            NumPy array of shape (1, 40)
        """
        flat = full_features.flatten()
        return flat[self._index_mapping].reshape(1, -1)


def create_feature_extractor(config: Dict[str, Any]) -> FeatureExtractor:
    """
    Factory function to create FeatureExtractor from configuration.
        Configured FeatureExtractor instance
    """
    opt_config = config.get('optimization', {})
    
    return FeatureExtractor(
        cache_enabled=opt_config.get('feature_cache_size', 1000) > 0
    )


if __name__ == "__main__":
    from .flow_manager import FlowStatistics
    import random
    
    flow = FlowStatistics(
        flow_key=("192.168.1.1", "10.0.0.1", 12345, 80, 6),
        start_time=time.time(),
        last_seen=time.time() + 0.5,
        flow_duration=500000.0,  # 500ms in microseconds
        total_fwd_packets=50,
        total_bwd_packets=30,
        total_fwd_bytes=5000,
        total_bwd_bytes=3000,
        syn_flag_count=1,
        fin_flag_count=1,
        ack_flag_count=75,
        psh_flag_count=20,
        fwd_packet_lengths=[100 + random.randint(0, 50) for _ in range(50)],
        bwd_packet_lengths=[80 + random.randint(0, 30) for _ in range(30)],
        fwd_iat=[1000 + random.randint(0, 500) for _ in range(49)],
        bwd_iat=[1200 + random.randint(0, 600) for _ in range(29)],
        flow_iat=[500 + random.randint(0, 200) for _ in range(79)],
        fwd_header_length=1000,
        bwd_header_length=600,
        init_fwd_win_bytes=65535,
        init_bwd_win_bytes=65535,
        active_times=[100000, 200000],
        idle_times=[50000, 30000],
        fwd_psh_flags=10,
        fwd_urg_flags=0,
        fwd_act_data_pkts=45,
        min_seg_size_forward=20
    )
    
    extractor = FeatureExtractor()
    
    times = []
    for _ in range(1000):
        start = time.perf_counter()
        features = extractor.extract_features(flow)
        times.append(time.perf_counter() - start)
    
    print(f"Feature Extraction Benchmark (1000 iterations):")
    print(f"  Shape: {features.shape}")
    print(f"  Mean time: {np.mean(times) * 1_000_000:.2f} µs")
    print(f"  Max time: {np.max(times) * 1_000_000:.2f} µs")
    print(f"  Min time: {np.min(times) * 1_000_000:.2f} µs")
    
    print(f"\nFeature Names ({len(FEATURE_NAMES)}):")
    for i, (name, value) in enumerate(zip(FEATURE_NAMES, features.flatten())):
        print(f"  [{i:2d}] {name:25s} = {value:.4f}")
    
    anomaly_extractor = AnomalyFeatureExtractor(extractor)
    anomaly_features = anomaly_extractor.extract_features(flow)
    print(f"\nAnomaly Features Shape: {anomaly_features.shape}")
