
import cv2
import time

from ultralytics import YOLO
from video_quality_tester import VideoQualityTester

# ==========================================
# 1. Load YOLO Model
# ==========================================

model = YOLO("yolo26s.pt")

device = 0

# ==========================================
# 2. Video Input
# ==========================================

#اكتب بدل مسار الفيديو رقم 0 لتشغيل الكاميرا
source = "videos/test_video_1.mp4"

cap = cv2.VideoCapture(source)

if not cap.isOpened():

    print("Error: Cannot open video source")

    exit()

# ==========================================
# 3. Video Information
# ==========================================

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

source_fps = cap.get(cv2.CAP_PROP_FPS)

if source_fps <= 0:
    source_fps = 30.0

is_live = isinstance(source, int)

print("\nVideo Information")
print("-------------------------")

print("Resolution:", width, "x", height)

print("Source FPS:", source_fps)

print("GPU Device: CUDA:0")

# ==========================================
# 4. Initialize Tester
# ==========================================

tester = VideoQualityTester(
    source_fps=source_fps,
    is_live=is_live
)

# ==========================================
# 5. Main Pipeline
# ==========================================

while True:

    frame_start = time.perf_counter()

    # Read Frame
    ret, frame = cap.read()

    if not ret:

        tester.record_failure()

        break

    tester.record_capture()

    capture_time = time.perf_counter()

    # Quality Analysis and Enhancement
    frame = tester.process_quality(frame)

    # YOLO Inference
    inference_start = time.perf_counter()

    results = model.predict(
        frame,
        device=device,
        verbose=False
    )

    inference_end = time.perf_counter()

    inference_time = inference_end - inference_start

    # Draw Detection Results
    processed_frame = results[0].plot()

    # Total Processing Time
    frame_end = time.perf_counter()

    processing_time = frame_end - frame_start

    # Pipeline Latency
    latency = frame_end - capture_time

    # Update Performance Metrics
    tester.record_processing(
        processing_time,
        inference_time,
        latency
    )

    # Display Performance and Quality
    processed_frame = tester.display_info(
        processed_frame
    )

    cv2.imshow(
        "Industrial Safety AI - Performance & Quality",
        processed_frame
    )

    # Maintain Original Video Speed
    elapsed = time.perf_counter() - frame_start

    frame_time = 1 / source_fps

    remaining = frame_time - elapsed

    if remaining > 0:

        time.sleep(remaining)

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break

# ==========================================
# 6. Release Resources
# ==========================================

cap.release()

cv2.destroyAllWindows()

# ==========================================
# 7. Final Report
# ==========================================

tester.print_report()
