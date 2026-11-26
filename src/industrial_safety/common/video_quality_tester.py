
import cv2
import time
import numpy as np
from collections import deque

class VideoQualityTester:

    def __init__(self, source_fps, is_live=False):

        self.source_fps = source_fps
        self.is_live = is_live

        # Performance
        self.captured_frames = 0
        self.processed_frames = 0

        self.capture_times = deque()
        self.start_time = None

        self.capture_fps = 0
        self.processing_fps = 0
        self.inference_fps = 0

        self.total_processing_time = 0
        self.total_inference_time = 0

        self.latency_ms = 0
        self.frame_drops = 0

        # Stability
        self.read_failures = 0
        self.last_frame_time = None
        self.stability = "STABLE"

        # Quality
        self.previous_gray = None
        self.metrics = {}

        self.problems = []

        self.enhancement_status = "NOT REQUIRED"

        self.analysis_interval = 15
        self.last_analysis_frame = -1

    # ==========================================
    # 1. Capture FPS
    # ==========================================

    def record_capture(self):

        now = time.perf_counter()

        self.captured_frames += 1

        if self.start_time is None:
            self.start_time = now

        self.capture_times.append(now)

        while (
            self.capture_times
            and now - self.capture_times[0] > 2
        ):
            self.capture_times.popleft()

        if len(self.capture_times) > 1:

            duration = (
                self.capture_times[-1]
                - self.capture_times[0]
            )

            if duration > 0:

                self.capture_fps = (
                    len(self.capture_times) - 1
                ) / duration

        # Stability monitoring
        if self.last_frame_time is not None:

            interval = now - self.last_frame_time

            if interval > max(1.0, 3 / self.source_fps):

                self.stability = "INTERRUPTION DETECTED"

            else:

                self.stability = "STABLE"

        self.last_frame_time = now

    # ==========================================
    # 2. Processing FPS
    # ==========================================

    def record_processing(self, processing_time, inference_time, latency):

        self.processed_frames += 1

        self.total_processing_time += processing_time

        self.total_inference_time += inference_time

        self.latency_ms = latency * 1000

        elapsed = (
            time.perf_counter() - self.start_time
        )

        if elapsed > 0:

            self.processing_fps = (
                self.processed_frames / elapsed
            )

        if inference_time > 0:

            self.inference_fps = 1 / inference_time

    # ==========================================
    # 3. Frame Drops
    # ==========================================

    def calculate_drops(self):

        if not self.is_live or self.start_time is None:
            return 0

        elapsed = (
            time.perf_counter() - self.start_time
        )

        expected = int(elapsed * self.source_fps)

        self.frame_drops = max(
            0,
            expected - self.captured_frames
        )

        return self.frame_drops

    # ==========================================
    # 4. Quality Analysis
    # ==========================================

    def analyze_quality(self, frame):

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        height, width = gray.shape

        brightness = float(np.mean(gray))

        contrast = float(np.std(gray))

        sharpness = float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F
            ).var()
        )

        # Noise estimation
        smooth = cv2.GaussianBlur(
            gray,
            (3, 3),
            0
        )

        noise = float(
            np.mean(
                np.abs(
                    gray.astype(np.float32)
                    - smooth.astype(np.float32)
                )
            )
        )

        # Motion estimation
        motion = 0

        if self.previous_gray is not None:

            difference = cv2.absdiff(
                gray,
                self.previous_gray
            )

            motion = float(np.mean(difference))

        self.previous_gray = gray.copy()

        self.metrics = {

            "Resolution": f"{width}x{height}",

            "Brightness": brightness,

            "Contrast": contrast,

            "Sharpness": sharpness,

            "Noise": noise,

            "Motion": motion

        }

        # Quality Problems
        self.problems = []

        if width < 640 or height < 480:
            self.problems.append("LOW RESOLUTION")

        if brightness < 65:
            self.problems.append("LOW BRIGHTNESS")

        if contrast < 35:
            self.problems.append("LOW CONTRAST")

        if sharpness < 50:
            self.problems.append("LOW SHARPNESS")

        if noise > 18:
            self.problems.append("HIGH NOISE")

        self.last_analysis_frame = self.processed_frames

        return self.metrics

    # ==========================================
    # 5. Automatic Enhancement
    # ==========================================

    def enhance_frame(self, frame):

        enhanced = frame.copy()

        changed = False

        brightness = self.metrics.get("Brightness", 128)

        contrast = self.metrics.get("Contrast", 50)

        sharpness = self.metrics.get("Sharpness", 100)

        noise = self.metrics.get("Noise", 0)

        # Brightness and Contrast
        if brightness < 65 or contrast < 35:

            lab = cv2.cvtColor(
                enhanced,
                cv2.COLOR_BGR2LAB
            )

            l, a, b = cv2.split(lab)

            clahe = cv2.createCLAHE(
                clipLimit=2.0,
                tileGridSize=(8, 8)
            )

            l = clahe.apply(l)

            enhanced = cv2.cvtColor(
                cv2.merge((l, a, b)),
                cv2.COLOR_LAB2BGR
            )

            changed = True

        # Noise Reduction
        if noise > 18:

            enhanced = cv2.fastNlMeansDenoisingColored(
                enhanced,
                None,
                5,
                5,
                7,
                21
            )

            changed = True

        # Sharpness Enhancement
        if sharpness < 50:

            blurred = cv2.GaussianBlur(
                enhanced,
                (0, 0),
                1
            )

            enhanced = cv2.addWeighted(
                enhanced,
                1.3,
                blurred,
                -0.3,
                0
            )

            changed = True

        self.enhancement_status = (
            "ENHANCED" if changed else "NOT REQUIRED"
        )

        return enhanced

    # ==========================================
    # 6. Quality Processing
    # ==========================================

    def process_quality(self, frame):

        if (
            self.processed_frames == 0
            or self.processed_frames % self.analysis_interval == 0
        ):

            self.analyze_quality(frame)

        return self.enhance_frame(frame)

    # ==========================================
    # 7. Stability
    # ==========================================

    def record_failure(self):

        self.read_failures += 1

        self.stability = "READ FAILURE"

    # ==========================================
    # 8. Display Information
    # ==========================================

    def display_info(self, frame):

        drops = self.calculate_drops()

        lines = [

            f"Source FPS: {self.source_fps:.1f}",

            f"Capture FPS: {self.capture_fps:.1f}",

            f"Processing FPS: {self.processing_fps:.1f}",

            f"Inference FPS: {self.inference_fps:.1f}",

            f"Frame Drops: {drops}",

            f"Latency: {self.latency_ms:.1f} ms",

            f"Resolution: {self.metrics.get('Resolution', 'N/A')}",

            f"Brightness: {self.metrics.get('Brightness', 0):.1f}",

            f"Sharpness: {self.metrics.get('Sharpness', 0):.1f}",

            f"Noise: {self.metrics.get('Noise', 0):.1f}",

            f"Motion: {self.metrics.get('Motion', 0):.1f}",

            f"Stability: {self.stability}",

            f"Enhancement: {self.enhancement_status}"

        ]

        for i, line in enumerate(lines):

            cv2.putText(
                frame,
                line,
                (15, 25 + i * 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 0),
                2
            )

        return frame

    # ==========================================
    # 9. Final Report
    # ==========================================

    def print_report(self):

        print("\n========== FINAL PERFORMANCE REPORT ==========")

        avg_inference = (
            self.total_inference_time / self.processed_frames
            if self.processed_frames else 0
        )

        avg_processing = (
            self.total_processing_time / self.processed_frames
            if self.processed_frames else 0
        )

        results = {

            "Source FPS": self.source_fps,

            "Actual Capture FPS": self.capture_fps,

            "Processing FPS": self.processing_fps,

            "Inference FPS": self.inference_fps,

            "Frames Captured": self.captured_frames,

            "Frames Processed": self.processed_frames,

            "Estimated Frame Drops": self.calculate_drops(),

            "Average Inference Time (ms)": avg_inference * 1000,

            "Average Processing Time (ms)": avg_processing * 1000,

            "Latency (ms)": self.latency_ms,

            "Read Failures": self.read_failures,

            "Stability": self.stability,

            "Enhancement": self.enhancement_status

        }

        for key, value in results.items():

            if isinstance(value, float):
                value = round(value, 2)

            print(f"{key}: {value}")

        print("\n========== FINAL QUALITY REPORT ==========")

        for key, value in self.metrics.items():

            print(f"{key}: {value}")

        print("\nDetected Problems:")

        print(self.problems if self.problems else "No Problems")

        print("\n==========================================")