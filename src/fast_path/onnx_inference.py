"""
ONNX Runtime inference utilities for universal model deployment.

This module provides high-performance inference using ONNX models,
allowing cross-platform deployment without framework dependencies.
"""

import json
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
from dataclasses import dataclass

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    logging.warning("ONNX Runtime not available. Install with: pip install onnxruntime")


@dataclass
class ONNXModelConfig:
    """Configuration for ONNX model."""
    path: str
    type: str
    input_features: int
    output_classes: Optional[list] = None
    scaler_path: Optional[str] = None


class ONNXInferenceEngine:
    XGB_LOG1P_FEATURES = {
        'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min',
        'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min',
        'Bwd IAT Mean', 'Bwd IAT Std', 'Fwd Pkt Len Std', 'Bwd Pkt Len Std',
        'Pkt Len Std', 'Pkt Len Var', 'Fwd Pkt Len Mean', 'Bwd Pkt Len Mean',
        'Pkt Len Mean', 'Flow Pkts/s', 'Flow Byts/s', 'Fwd Pkts/s',
        'Bwd Pkts/s', 'Flow Duration', 'Tot Fwd Pkts', 'Tot Bwd Pkts',
        'TotLen Fwd Pkts', 'TotLen Bwd Pkts', 'Down/Up Ratio'
    }
    XGB_BINARY_FLAG_FEATURES = {
        'SYN Flag Cnt', 'FIN Flag Cnt', 'RST Flag Cnt', 'PSH Flag Cnt', 'ACK Flag Cnt'
    }
    XGB_FEATURE_NAMES = [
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

    def _preprocess_xgb_features(self, features: np.ndarray) -> np.ndarray:
        """
        Apply log1p and binary flag preprocessing to XGBoost features.
        """
        features_proc = features.copy()
        for idx, name in enumerate(self.XGB_FEATURE_NAMES):
            if name in self.XGB_LOG1P_FEATURES:
                features_proc[:, idx] = np.log1p(np.maximum(features_proc[:, idx], 0))
            if name in self.XGB_BINARY_FLAG_FEATURES:
                features_proc[:, idx] = np.minimum(features_proc[:, idx], 1.0)
        return features_proc
    
    def __init__(
        self,
        model_dir: Path,
        config_path: Optional[Path] = None,
        use_gpu: bool = False
    ):
        """
        Initialize ONNX inference engine.
        
        Args:
            model_dir: Directory containing ONNX models
            config_path: Path to ONNX configuration file
            use_gpu: Whether to use GPU for inference (requires onnxruntime-gpu)
        """
        if not ONNX_AVAILABLE:
            raise RuntimeError("ONNX Runtime is not installed. Install with: pip install onnxruntime")
        
        self.model_dir = Path(model_dir)
        self.logger = logging.getLogger(__name__)
        
        if use_gpu:
            self.providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        else:
            self.providers = ['CPUExecutionProvider']
        
        if config_path is None:
            config_path = self.model_dir / "onnx_config.json"
        
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.sessions: Dict[str, ort.InferenceSession] = {}
        self._load_models()
        
        self.logger.info(f"Initialized ONNX Inference Engine with providers: {self.providers}")
    
    def _load_models(self):
        """Load all ONNX models into inference sessions."""
        session_options = ort.SessionOptions()
        
        if "runtime" in self.config:
            runtime_config = self.config["runtime"]
            if "session_options" in runtime_config:
                opts = runtime_config["session_options"]
                session_options.intra_op_num_threads = opts.get("intra_op_num_threads", 4)
                session_options.inter_op_num_threads = opts.get("inter_op_num_threads", 4)
                
                opt_level_str = opts.get("graph_optimization_level", "ORT_ENABLE_ALL")
                opt_level_map = {
                    "ORT_DISABLE_ALL": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
                    "ORT_ENABLE_BASIC": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                    "ORT_ENABLE_EXTENDED": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
                    "ORT_ENABLE_ALL": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
                }
                session_options.graph_optimization_level = opt_level_map.get(
                    opt_level_str,
                    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                )
        
        for model_name, model_config in self.config["models"].items():
            model_path = self.model_dir.parent / model_config["path"]
            
            if not model_path.exists():
                self.logger.warning(f"Model file not found: {model_path}")
                continue
            
            try:
                session = ort.InferenceSession(
                    str(model_path),
                    sess_options=session_options,
                    providers=self.providers
                )
                self.sessions[model_name] = session
                
                input_name = session.get_inputs()[0].name
                input_shape = session.get_inputs()[0].shape
                output_name = session.get_outputs()[0].name
                output_shape = session.get_outputs()[0].shape
                
                self.logger.info(
                    f"Loaded {model_name}: "
                    f"input={input_name}{input_shape}, "
                    f"output={output_name}{output_shape}"
                )
                
            except Exception as e:
                self.logger.error(f"Failed to load {model_name}: {e}")
    
    def predict_xgboost(self, features: np.ndarray, apply_preprocessing: bool = True, apply_scaling: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run XGBoost classification inference.
        
        Args:
            features: Input features array of shape (batch_size, n_features)
        
        Returns:
            Tuple of (predictions, probabilities)
        """
        if "xgboost_classifier" not in self.sessions:
            raise RuntimeError("XGBoost classifier not loaded")
        
        session = self.sessions["xgboost_classifier"]
        
        if features.dtype != np.float32:
            features = features.astype(np.float32)
        
        if apply_preprocessing:
            features = self._preprocess_xgb_features(features)
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: features})
        predictions = outputs[0]
        probabilities = outputs[1]
        return predictions, probabilities
    
    LOG1P_FEATURES = {
        'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min',
        'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min',
        'Bwd IAT Mean', 'Bwd IAT Std', 'Fwd Pkt Len Std', 'Bwd Pkt Len Std',
        'Pkt Len Std', 'Pkt Len Var', 'Fwd Pkt Len Mean', 'Bwd Pkt Len Mean',
        'Pkt Len Mean', 'Flow Pkts/s', 'Flow Byts/s', 'Fwd Pkts/s',
        'Bwd Pkts/s', 'Flow Duration', 'Tot Fwd Pkts', 'Tot Bwd Pkts',
        'TotLen Fwd Pkts', 'TotLen Bwd Pkts', 'Down/Up Ratio'
    }
    BINARY_FLAG_FEATURES = {
        'SYN Flag Cnt', 'FIN Flag Cnt', 'RST Flag Cnt', 'PSH Flag Cnt', 'ACK Flag Cnt'
    }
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

    def _preprocess_anomaly_features(self, features: np.ndarray) -> np.ndarray:
        """
        Apply log1p and binary flag preprocessing to anomaly features.
        """
        features_proc = features.copy()
        for idx, name in enumerate(self.ANOMALY_FEATURE_NAMES):
            if name in self.LOG1P_FEATURES:
                features_proc[:, idx] = np.log1p(np.maximum(features_proc[:, idx], 0))
            if name in self.BINARY_FLAG_FEATURES:
                features_proc[:, idx] = np.minimum(features_proc[:, idx], 1.0)
        return features_proc

    def predict_anomaly(
        self,
        features: np.ndarray,
        apply_scaling: bool = True
    ) -> Tuple[np.ndarray, float]:
        """
        Run Autoencoder anomaly detection inference with preprocessing and scaling.
        This matches the original notebook logic:
        1. Apply log1p to skewed features
        2. Apply binary flag conversion
        3. Apply MinMaxScaler (fit on benign only, transform on all)
        4. Feed to ONNX autoencoder
        5. Compute MSE between input and reconstruction (in scaled space)
        """
        if "autoencoder_detector" not in self.sessions:
            raise RuntimeError("Autoencoder detector not loaded")
        if features.dtype != np.float32:
            features = features.astype(np.float32)
        features_proc = self._preprocess_anomaly_features(features)
        if apply_scaling:
            if "minmax_scaler" not in self.sessions:
                raise RuntimeError("MinMaxScaler not loaded for autoencoder path")
            scaler_session = self.sessions["minmax_scaler"]
            input_name = scaler_session.get_inputs()[0].name
            features_scaled = scaler_session.run(None, {input_name: features_proc})[0]
        else:
            features_scaled = features_proc
        ae_session = self.sessions["autoencoder_detector"]
        input_name = ae_session.get_inputs()[0].name
        reconstructions = ae_session.run(None, {input_name: features_scaled})[0]
        mse = np.mean((features_scaled - reconstructions) ** 2, axis=1)
        return reconstructions, mse
    
    def transform_scaler(self, features: np.ndarray) -> np.ndarray:
        """
        Apply MinMaxScaler transformation.
        
        Args:
            features: Input features array
        
        Returns:
            Scaled features
        """
        if "minmax_scaler" not in self.sessions:
            raise RuntimeError("MinMaxScaler not loaded")
        
        if features.dtype != np.float32:
            features = features.astype(np.float32)
        
        session = self.sessions["minmax_scaler"]
        input_name = session.get_inputs()[0].name
        
        return session.run(None, {input_name: features})[0]
    
    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """Get detailed information about a loaded model."""
        if model_name not in self.sessions:
            return {"error": "Model not loaded"}
        
        session = self.sessions[model_name]
        
        inputs = []
        for inp in session.get_inputs():
            inputs.append({
                "name": inp.name,
                "shape": inp.shape,
                "type": inp.type
            })
        
        outputs = []
        for out in session.get_outputs():
            outputs.append({
                "name": out.name,
                "shape": out.shape,
                "type": out.type
            })
        
        return {
            "inputs": inputs,
            "outputs": outputs,
            "providers": session.get_providers()
        }
    
    def benchmark(
        self,
        model_name: str,
        input_shape: Tuple[int, ...],
        num_iterations: int = 100
    ) -> Dict[str, float]:
        """
        Benchmark inference performance.
        
        Args:
            model_name: Name of model to benchmark
            input_shape: Shape of input tensor
            num_iterations: Number of inference iterations
        
        Returns:
            Performance metrics dictionary
        """
        import time
        
        if model_name not in self.sessions:
            raise RuntimeError(f"Model {model_name} not loaded")
        
        session = self.sessions[model_name]
        input_name = session.get_inputs()[0].name
        
        dummy_input = np.random.rand(*input_shape).astype(np.float32)
        
        for _ in range(10):
            session.run(None, {input_name: dummy_input})
        
        latencies = []
        for _ in range(num_iterations):
            start = time.perf_counter()
            session.run(None, {input_name: dummy_input})
            latencies.append(time.perf_counter() - start)
        
        latencies = np.array(latencies) * 1000  # Convert to ms
        
        return {
            "mean_latency_ms": float(np.mean(latencies)),
            "median_latency_ms": float(np.median(latencies)),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
            "p99_latency_ms": float(np.percentile(latencies, 99)),
            "min_latency_ms": float(np.min(latencies)),
            "max_latency_ms": float(np.max(latencies)),
            "throughput_qps": float(1000.0 / np.mean(latencies))
        }


def create_onnx_engine(
    model_dir: str = "models",
    use_gpu: bool = False
) -> ONNXInferenceEngine:
    """
    Factory function to create ONNX inference engine.
    
    Args:
        model_dir: Directory containing ONNX models
        use_gpu: Whether to use GPU for inference
    
    Returns:
        Initialized ONNXInferenceEngine
    """
    project_root = Path(__file__).parent.parent.parent
    model_path = project_root / model_dir
    
    return ONNXInferenceEngine(model_path, use_gpu=use_gpu)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    try:
        engine = create_onnx_engine()
        
        print("\n=== Testing XGBoost Classifier ===")
        xgb_config = engine.config["models"]["xgboost_classifier"]
        n_features = xgb_config["input_features"]
        test_features = np.random.rand(5, n_features).astype(np.float32)
        predictions, probabilities = engine.predict_xgboost(test_features)
        print(f"Predictions: {predictions}")
        print(f"Probabilities shape: {probabilities.shape}")
        
        print("\n=== Testing Autoencoder ===")
        test_features = np.random.rand(5, 40).astype(np.float32)
        reconstructions, mse = engine.predict_anomaly(test_features)
        print(f"Reconstruction errors: {mse}")
        
        print("\n=== Benchmarking XGBoost ===")
        xgb_config = engine.config["models"]["xgboost_classifier"]
        n_features = xgb_config["input_features"]
        metrics = engine.benchmark("xgboost_classifier", (1, n_features), num_iterations=100)
        for key, value in metrics.items():
            print(f"  {key}: {value:.3f}")
        
        print("\n=== Benchmarking Autoencoder ===")
        metrics = engine.benchmark("autoencoder_detector", (1, 40), num_iterations=100)
        for key, value in metrics.items():
            print(f"  {key}: {value:.3f}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
