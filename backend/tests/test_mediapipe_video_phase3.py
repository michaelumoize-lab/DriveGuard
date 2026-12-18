"""
Phase 3 Verification Tests: MediaPipe VIDEO Mode, Temporal Landmark Tracking & Session Isolation
1. VIDEO-mode initialization.
2. Successful sequential frame processing.
3. Strictly increasing timestamps per instance.
4. Duplicate timestamp handling without crash or corruption.
5. Out-of-order timestamp handling without crash.
6. Two simultaneous independent sessions with isolated tracking.
7. Concurrent multi-session thread execution without collision.
8. Session termination, engine closing, and landmarker resource cleanup.
9. Reconnection lifecycle and new session creation.
10. Frame drops and large temporal gap handling.
11. Regression testing for EAR, MAR, head pose, and cascade outputs.
"""

import asyncio
import unittest
import numpy as np
import cv2

from backend.app.ai.legacy.landmarker import DriveGuardFaceLandmarker


class TestMediaPipeVideoPhase3(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        # Create a synthetic 640x480 test image (BGR)
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Draw a synthetic face/oval with eye-like features so landmarker pipeline handles it cleanly
        cv2.ellipse(self.frame, (320, 240), (120, 160), 0, 0, 360, (200, 200, 200), -1)
        cv2.circle(self.frame, (280, 210), 15, (50, 50, 50), -1)
        cv2.circle(self.frame, (360, 210), 15, (50, 50, 50), -1)

    def test_01_video_mode_initialization(self):
        """Verify that DriveGuardFaceLandmarker initializes with running_mode='VIDEO' by default."""
        lm = DriveGuardFaceLandmarker(running_mode="VIDEO")
        self.assertEqual(lm.running_mode, "VIDEO")
        diag = lm.get_diagnostics()
        self.assertEqual(diag["running_mode"], "VIDEO")
        self.assertIsNone(diag["last_timestamp_ms"])
        self.assertEqual(diag["duplicate_or_unordered_count"], 0)
        self.assertFalse(diag["is_closed"])
        lm.close()
        self.assertTrue(lm.get_diagnostics()["is_closed"])

    def test_02_sequential_frame_processing_monotonic_timestamps(self):
        """Verify sequential frames with strictly increasing timestamps process smoothly."""
        lm = DriveGuardFaceLandmarker(running_mode="VIDEO")
        if not lm.get_diagnostics()["use_tasks_api"]:
            lm.close()
            self.skipTest("Tasks API is not active in this environment")

        timestamps = [1000.0, 1040.0, 1080.0, 1120.0]

        for ts in timestamps:
            features, lms = lm.process_frame(self.frame, timestamp_ms=ts)
            self.assertEqual(features.timestamp_ms, ts)
            diag = lm.get_diagnostics()
            self.assertEqual(diag["last_timestamp_ms"], int(ts))
            self.assertEqual(diag["duplicate_or_unordered_count"], 0)
            self.assertEqual(diag["inference_exceptions_count"], 0)

        lm.close()

    def test_03_duplicate_timestamp_handling(self):
        """Verify safe timestamp policy: duplicate timestamps must not crash MediaPipe and must increment monotonically."""
        lm = DriveGuardFaceLandmarker(running_mode="VIDEO")
        if not lm.get_diagnostics()["use_tasks_api"]:
            lm.close()
            self.skipTest("Tasks API is not active in this environment")

        # 1. First frame at 2000ms
        lm.process_frame(self.frame, timestamp_ms=2000.0)
        self.assertEqual(lm.get_diagnostics()["last_timestamp_ms"], 2000)

        # 2. Duplicate frame also at 2000ms
        features, _ = lm.process_frame(self.frame, timestamp_ms=2000.0)
        diag = lm.get_diagnostics()

        # Must record diagnostic and enforce strict +1ms monotonicity
        self.assertEqual(diag["duplicate_or_unordered_count"], 1)
        self.assertEqual(diag["last_timestamp_ms"], 2001)
        self.assertEqual(diag["inference_exceptions_count"], 0)

        # 3. Subsequent valid frame at 2040ms
        lm.process_frame(self.frame, timestamp_ms=2040.0)
        self.assertEqual(lm.get_diagnostics()["last_timestamp_ms"], 2040)

        lm.close()

    def test_04_out_of_order_timestamp_handling(self):
        """Verify that older/out-of-order timestamps do not crash or violate monotonicity."""
        lm = DriveGuardFaceLandmarker(running_mode="VIDEO")
        if not lm.get_diagnostics()["use_tasks_api"]:
            lm.close()
            self.skipTest("Tasks API is not active in this environment")

        # Frame at 3000ms
        lm.process_frame(self.frame, timestamp_ms=3000.0)
        self.assertEqual(lm.get_diagnostics()["last_timestamp_ms"], 3000)

        # Out-of-order frame at 2950ms (50ms in the past)
        features, _ = lm.process_frame(self.frame, timestamp_ms=2950.0)
        diag = lm.get_diagnostics()

        self.assertEqual(diag["duplicate_or_unordered_count"], 1)
        self.assertEqual(diag["last_timestamp_ms"], 3001)
        self.assertEqual(diag["inference_exceptions_count"], 0)

        lm.close()








if __name__ == "__main__":
    unittest.main()
