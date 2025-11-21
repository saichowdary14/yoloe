# main2.py
import os
import cv2
from ultralytics import YOLOE
from extract_frames import extract_keyframes

VIDEO_PATH = "videos\ppe-1.mp4"
FRAME_DIR = "output/frames"
REPORT_PATH = "output/report.txt"

print("Extracting frames...")
total_frames = extract_keyframes(VIDEO_PATH, FRAME_DIR, fps_interval=2)
print(f"Extracted {total_frames} frames")


# ------------------------------------------------
# 1. Load YOLO-E Model
# ------------------------------------------------
model = YOLOE("yoloe-11l-seg.pt")

# ------------------------------------------------
# 2. MULTIPLE PROMPTS INPUT
# ------------------------------------------------
print("\nExample prompts:")
print("  person wearing helmet, person wearing shoes, person wearing safety vest\n")

prompt_input = input("Enter prompts (comma separated): ")

classes = [p.strip() for p in prompt_input.split(",") if p.strip()]

if len(classes) == 0:
    classes = ["person wearing helmet"]

print("\nUsing prompts:", classes)

# ------------------------------------------------
# 3. Generate embeddings
# ------------------------------------------------
embeddings = model.get_text_pe(classes)
model.set_classes(classes, embeddings)

# ------------------------------------------------
# 4. Process extracted keyframes
# ------------------------------------------------
frame_files = sorted(os.listdir(FRAME_DIR))
print(f"\nFound {len(frame_files)} frames.\n")

all_reports = []

for idx, frame_name in enumerate(frame_files):

    frame_path = os.path.join(FRAME_DIR, frame_name)
    print(f"\n--- Processing: {frame_name} ---")

    # Predict on single image
    result = model.predict(
        source=frame_path,
        show=True,
        save=False,
        conf=0.25
    )[0]



    # Track detection per prompt
    frame_result = {p: False for p in classes}

#     # Mark only correctly matching prompts as TRUE
    for box in result.boxes:
        cls_id = int(box.cls[0])
        detected_label = result.names[cls_id]

        if detected_label in frame_result:
            frame_result[detected_label] = True

    # Print result for all prompts
    for p in classes:
        if frame_result[p]:
            print(f"YES  → {p}")
            all_reports.append(f"{frame_name}: YES → {p} \n\n")
        else:
            print(f"NO   → {p}")
            all_reports.append(f"{frame_name}: NO → {p} \n\n")

    # Save annotated output
    annotated = result.plot()
    cv2.imwrite(f"output/annotated_{idx}.jpg", annotated)

# ------------------------------------------------
# 5. Save results to report.txt (UTF-8 FIX)
# ------------------------------------------------
with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(all_reports))

print("\nDone! All frames processed. Report saved.\n")
