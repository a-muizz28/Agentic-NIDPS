"""
ML inference engine for XGBoost and Autoencoder models.
"""


import os
import time
import json
from typing import Dict, Tuple, Optional, List, Any
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class XGBoostPrediction:
    """XGBoost prediction result."""
    prediction: int
    confidence: float
    inference_time_us: float


@dataclass
class AutoencoderPrediction:
    """Autoencoder anomaly detection result."""
    mse: float
    is_anomaly: bool
    threshold: float
    inference_time_us: float


@dataclass
class EnsemblePrediction:
    """Combined XGBoost + Autoencoder prediction."""
    xgboost: XGBoostPrediction
    autoencoder: AutoencoderPrediction
    combined_is_attack: bool
    total_inference_time_us: float











class MLEngine:
    """Combined XGBoost + Autoencoder inference engine using ONNX models."""
    
    def __init__(
        self,
        xgboost_model_path: str,
        autoencoder_model_path: str,
        autoencoder_scaler_path: str,
        xgboost_feature_names_path: Optional[str] = None,
        autoencoder_feature_names_path: Optional[str] = None,
        autoencoder_threshold: float = 0.005591,
        device: str = "cpu",
        xgboost_threads: int = 0,
        use_onnx: bool = True
    ):
        """
        Initialize the ML engine with ONNX models only.
        """
        self.use_onnx = True
        self.autoencoder_threshold = autoencoder_threshold
        self.onnx_engine = None
        self.xgboost_available = False
        self.autoencoder_available = False
        try:
            from .onnx_inference import create_onnx_engine
            model_dir = Path(xgboost_model_path).parent.parent
            self.onnx_engine = create_onnx_engine(model_dir=str(model_dir))
            self.xgboost_available = True
            self.autoencoder_available = True
            print("✓ Using ONNX models (2-3x faster inference)")
        except Exception as e:
            raise RuntimeError(f"ONNX models not available: {e}")
        from .feature_extractor import AnomalyFeatureExtractor, FeatureExtractor
        self._base_extractor = FeatureExtractor()
        self._anomaly_extractor = AnomalyFeatureExtractor(self._base_extractor)
    
    def predict(
        self,
        features: np.ndarray,
        anomaly_features: Optional[np.ndarray] = None
    ) -> EnsemblePrediction:
        """
        Make ensemble prediction using ONNX models only.
        """
        start_time = time.perf_counter()
        features_np = features.astype(np.float32) if not features.dtype == np.float32 else features
        predictions, probabilities = self.onnx_engine.predict_xgboost(features_np, apply_preprocessing=True, apply_scaling=False)
        xgb_pred = XGBoostPrediction(
            prediction=int(predictions[0]),
            confidence=float(probabilities[0, 1]),  # Malicious probability
            inference_time_us=(time.perf_counter() - start_time) * 1_000_000
        )
        if anomaly_features is None:
            anomaly_features = self._anomaly_extractor.extract_from_full_features(features)
        anomaly_features_np = anomaly_features.astype(np.float32) if not anomaly_features.dtype == np.float32 else anomaly_features
        reconstructions, mse = self.onnx_engine.predict_anomaly(anomaly_features_np, apply_scaling=True)
        ae_pred = AutoencoderPrediction(
            mse=float(mse[0]),
            is_anomaly=bool(mse[0] > self.autoencoder_threshold),
            threshold=self.autoencoder_threshold,
            inference_time_us=(time.perf_counter() - start_time) * 1_000_000
        )
        combined_is_attack = (
            (xgb_pred.prediction == 1) or ae_pred.is_anomaly
        )
        total_time = (time.perf_counter() - start_time) * 1_000_000
        if not hasattr(self, '_total_inference_times'):
            self._total_inference_times = []
            self._max_times = 1000
            self._time_counter = 0
        if len(self._total_inference_times) < self._max_times:
            self._total_inference_times.append(total_time)
        else:
            idx = self._time_counter % self._max_times
            self._total_inference_times[idx] = total_time
        self._time_counter = getattr(self, '_time_counter', 0) + 1
        return EnsemblePrediction(
            xgboost=xgb_pred,
            autoencoder=ae_pred,
            combined_is_attack=combined_is_attack,
            total_inference_time_us=total_time
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get combined statistics from ONNX models."""
        stats = {
            'onnx_engine': True,
            'avg_total_inference_time_us': (
                np.mean(self._total_inference_times) 
                if hasattr(self, '_total_inference_times') and self._total_inference_times else 0
            ),
            'max_total_inference_time_us': (
                np.max(self._total_inference_times)
                if hasattr(self, '_total_inference_times') and self._total_inference_times else 0
            ),
            'inference_count': len(self._total_inference_times) if hasattr(self, '_total_inference_times') else 0
        }
        return stats


def create_ml_engine(config: Dict[str, Any], base_path: str = ".") -> MLEngine:
    """
    Factory function to create MLEngine from configuration.
        Configured MLEngine instance
    """
    models_config = config.get('models', {})
    xgb_config = models_config.get('xgboost', {})
    ae_config = models_config.get('autoencoder', {})
    
    policy_config = config.get('policy', {})
    thresholds_config = policy_config.get('thresholds', {})
    
    ae_base_threshold = thresholds_config.get('ae_base_threshold')
    if ae_base_threshold is None:
        ae_base_threshold = ae_config.get('threshold', 0.005591)
    
    print(f"[DEBUG] Loading ML Engine with ae_base_threshold={ae_base_threshold:.6f}")
    print(f"[DEBUG]   - From policy.thresholds.ae_base_threshold: {thresholds_config.get('ae_base_threshold')}")
    print(f"[DEBUG]   - From models.autoencoder.threshold: {ae_config.get('threshold')}")
    
    return MLEngine(
        xgboost_model_path=os.path.join(
            base_path, xgb_config.get('model_path', 'models/xgboost/xgboost_classifier.pkl')
        ),
        autoencoder_model_path=os.path.join(
            base_path, ae_config.get('model_path', 'models/anomaly/autoencoder_detector.pth')
        ),
        autoencoder_scaler_path=os.path.join(
            base_path, ae_config.get('scaler_path', 'models/anomaly/minmax_scaler.pkl')
        ),
        xgboost_feature_names_path=os.path.join(
            base_path, xgb_config.get('feature_names_path', 'models/xgboost/feature_names.json')
        ),
        autoencoder_feature_names_path=os.path.join(
            base_path, ae_config.get('feature_names_path', 'models/anomaly/anomaly_feature_names.json')
        ),
        autoencoder_threshold=ae_base_threshold,  # Use policy threshold, not trained value
        device=ae_config.get('device', 'cpu'),
        xgboost_threads=xgb_config.get('n_threads', 0)
    )


if __name__ == "__main__":
    import random
    
    print("ML Engine Test")
    print("=" * 50)
    
    xgb_path = "models/xgboost/xgboost_classifier.pkl"
    ae_path = "models/anomaly/autoencoder_detector.pth"
    scaler_path = "models/anomaly/minmax_scaler.pkl"
    
    if not os.path.exists(xgb_path):
        print(f"XGBoost model not found at: {xgb_path}")
        print("Run training first or provide correct path.")
    else:
        print(f"XGBoost model found: {xgb_path}")
    
    if not os.path.exists(ae_path):
        print(f"Autoencoder model not found at: {ae_path}")
    else:
        print(f"Autoencoder model found: {ae_path}")
    
    print("\nGenerating random test features...")
    test_features_71 = np.random.randn(1, 71).astype(np.float64)
    test_features_40 = np.random.randn(1, 40).astype(np.float64)
    
    print(f"Full features shape: {test_features_71.shape}")
    print(f"Anomaly features shape: {test_features_40.shape}")
    
    try:
        engine = MLEngine(
            xgboost_model_path=xgb_path,
            autoencoder_model_path=ae_path,
            autoencoder_scaler_path=scaler_path
        )
        
        print("\nML Engine initialized successfully!")
        print(f"XGBoost available: {engine.xgboost_available}")
        print(f"Autoencoder available: {engine.autoencoder_available}")
        
        print("\nBenchmarking inference (100 iterations)...")
        times = []
        for _ in range(100):
            start = time.perf_counter()
            result = engine.predict(test_features_71, test_features_40)
            times.append((time.perf_counter() - start) * 1_000_000)
        
        print(f"Mean inference time: {np.mean(times):.2f} µs")
        print(f"Max inference time: {np.max(times):.2f} µs")
        print(f"Min inference time: {np.min(times):.2f} µs")
        
        stats = engine.get_stats()
        print(f"\nEngine Stats:")
        for key, value in stats.items():
            if not isinstance(value, dict):
                print(f"  {key}: {value}")
    
    except Exception as e:
        print(f"\nFailed to initialize ML Engine: {e}")
        print("This is expected if models haven't been trained yet.")
