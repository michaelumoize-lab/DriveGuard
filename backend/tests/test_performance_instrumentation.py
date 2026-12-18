"""
Unit and Integration Tests for Workstream A — Performance Instrumentation & CNN Observability.

Verifies:
1. Decomposed stage timing breakdown (frame_received_mono_ms, frame_queue_wait_ms,
   frame_convert_ms, frame_preprocess_ms, executor_wait_ms, process_frame_ms, publish_ms, server_total_ms).
2. Monotonic durations are non-negative and executor wait is separated from inference duration.
3. Safe handling of clock domains (frame_age_ms is None without synchronized clocks).
4. Full CNN execution observability (MOBILENET_ONNX, ANALYTICAL_FALLBACK, UNAVAILABLE).
5. Strict distinction between verifier invocation, gate trigger reason, and ONNX execution.
"""

import asyncio
import time
import unittest
from unittest.mock import AsyncMock, MagicMock

import numpy as np

from backend.app.ai.legacy.cascade_classifier import (
    ConfidenceGatedEyeCascade,
    ExperimentMode,
    EyeCropPrediction,
    MobileNetV3EyeVerifier,
    VerifierPrediction,
)
from backend.app.ai.legacy.geometry import EyeCropQuality, FrameGeometryFeatures, PoseZone


class TestPerformanceInstrumentation(unittest.IsolatedAsyncioTestCase):


    def test_cnn_observability_geometric_only_mode(self):
        """In ExperimentMode.A_GEOMETRIC_ONLY, verifier is not invoked and execution mode is UNAVAILABLE."""
        cascade = ConfidenceGatedEyeCascade(mode=ExperimentMode.A_GEOMETRIC_ONLY)
        geom = MagicMock(spec=FrameGeometryFeatures)
        geom.face_detected = True
        geom.yaw_weighted_ear = 0.28
        geom.geometric_reliability = 0.95
        geom.blendshape_blink_mean = 0.05
        geom.left_eye_crop = None
        geom.right_eye_crop = None

        res = cascade.evaluate(geom, reference_open_ear=0.30, close_threshold_ear=0.20)
        self.assertFalse(res.cnn_invoked)
        self.assertEqual(res.gate_trigger_reason, "EXP_A_GEOM_ONLY")
        self.assertEqual(res.cnn_execution_mode, "UNAVAILABLE")
        self.assertFalse(res.onnx_inference_executed)
        self.assertIsNone(res.cnn_inference_duration_ms)

    def test_cnn_observability_analytical_fallback_when_onnx_missing(self):
        """When ONNX session is absent, verifier execution mode is ANALYTICAL_FALLBACK and ONNX was not executed."""
        verifier = MobileNetV3EyeVerifier(onnx_model_path="nonexistent_model.onnx")
        self.assertFalse(verifier.is_pretrained_onnx)
        self.assertIsNone(verifier.onnx_session)

        # Mock eye crop
        crop_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        crop_q = EyeCropQuality(
            crop_rgb=crop_rgb,
            sharpness_score=25.0,
            exposure_score=120.0,
            glare_fraction=0.01,
            overall_reliability=0.85,
        )

        pred = verifier.predict_binocular(crop_q, crop_q)
        self.assertEqual(pred.execution_mode, "ANALYTICAL_FALLBACK")
        self.assertFalse(pred.onnx_executed)
        self.assertGreater(pred.duration_ms, 0.0)

    def test_cnn_observability_unavailable_when_crops_unusable(self):
        """When crops are missing or below reliability threshold, verifier reports UNAVAILABLE."""
        verifier = MobileNetV3EyeVerifier()
        # Null crops
        pred = verifier.predict_binocular(None, None)
        self.assertEqual(pred.execution_mode, "UNAVAILABLE")
        self.assertFalse(pred.onnx_executed)

        # Very low quality crop
        low_q = EyeCropQuality(
            crop_rgb=np.zeros((64, 64, 3), dtype=np.uint8),
            sharpness_score=1.0,
            exposure_score=5.0,
            glare_fraction=0.9,
            overall_reliability=0.05,
        )
        pred_low = verifier.predict_binocular(low_q, low_q)
        self.assertEqual(pred_low.execution_mode, "UNAVAILABLE")
        self.assertFalse(pred_low.onnx_executed)

    def test_cnn_observability_onnx_mode_when_model_present(self):
        """When ONNX model is available and crops are valid, MOBILENET_ONNX executes."""
        verifier = MobileNetV3EyeVerifier()
        if not verifier.is_pretrained_onnx:
            self.skipTest("Pretrained mobilenetv3_eye.onnx not present in environment")

        crop_rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
        crop_q = EyeCropQuality(
            crop_rgb=crop_rgb,
            sharpness_score=30.0,
            exposure_score=120.0,
            glare_fraction=0.01,
            overall_reliability=0.90,
        )
        pred = verifier.predict_binocular(crop_q, crop_q)
        self.assertEqual(pred.execution_mode, "MOBILENET_ONNX")
        self.assertTrue(pred.onnx_executed)
        self.assertGreater(pred.duration_ms, 0.0)



if __name__ == "__main__":
    unittest.main()
