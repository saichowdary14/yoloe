import cv2
import os

def extract_keyframes(video_path, output_dir, fps_interval=1):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception("Error: Unable to open video")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(video_fps * fps_interval)
    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            filename = f"{output_dir}/frame_{saved_count}.jpg"
            cv2.imwrite(filename, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    return saved_count

