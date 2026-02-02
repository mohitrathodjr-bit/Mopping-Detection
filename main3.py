import cv2
import subprocess
import numpy as np
import time
import threading
import torch
from datetime import datetime, timedelta
from ultralytics.models.sam import SAM3SemanticPredictor
import pytz

# ===================== CONFIG =====================
INPUT_RTMP  = "rtmp://wb2025.vmukti.com:80/live-record/ATPL-908616-ARCIS"
OUTPUT_RTMP = "rtmp://wb2025.vmukti.com:80/live-record/ATPL-908616-ARCIS-AI"

# Enhanced prompts for mopping machine detection - multiple angles and variations
TEXT_PROMPTS = [
    "mopping machine", "floor cleaning vehicle", "industrial floor scrubber", "cleaning robot",
    "floor scrubber machine", "ride-on scrubber", "automated cleaner",
    "cleaning machine from behind", "floor cleaning equipment rear view", "floor sweeper"
]

MODEL_PATH = "/home/vmukti/Mohit/SAM-Test/box/sam3.pt"
CONF = 0.40  # Lowered from 0.30 to detect smaller/distant objects
DEVICE = "cuda"       
TARGET_FPS = 20  
INFERENCE_SIZE = 770  # Increased from 640 for better small object detection
FRAME_SKIP = 4

# Detection parameters
PERSISTENCE_FRAMES = 60  # Keep tracking for 60 frames after last detection
MATCH_THRESHOLD = 80
MIN_AREA = 50  # Reduced from 100 to detect smaller objects
# =================================================

frame_buffer = None
latest_grouped_bboxes = []
results_lock = threading.Lock()
keep_running = True

IST = pytz.timezone('Asia/Kolkata')

def draw_styled_label(img, text, pos, font_scale=0.5, color=(255, 255, 255), bgcolor=(0, 0, 0)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (w, h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    cv2.rectangle(img, (x, y - h - baseline), (x + w + 5, y + baseline), bgcolor, -1)
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

def ai_worker_thread():
    global frame_buffer, latest_grouped_bboxes
    try:
        predictor = SAM3SemanticPredictor(overrides=dict(
            conf=CONF, task="segment", model=MODEL_PATH, device=DEVICE, 
            imgsz=INFERENCE_SIZE, half=True, verbose=False
        ))
    except Exception as e:
        print(f"AI Init Error: {e}")
        return

    while keep_running:
        if frame_buffer is None:
            time.sleep(0.01)
            continue
        with results_lock:
            img = frame_buffer.copy()
        
        h_orig, w_orig = img.shape[:2]
        try:
            with torch.inference_mode():
                results = predictor(img, text=TEXT_PROMPTS)
            
            temp_bboxes = []
            if results and results[0].masks is not None:
                masks_data = results[0].masks.data.cpu().numpy()
                for mask in masks_data:
                    m_uint8 = (mask > 0.5).astype(np.uint8)
                    m_resized = cv2.resize(m_uint8, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
                    area = np.sum(m_resized)
                    if area < MIN_AREA: continue 
                    x, y, w, h = cv2.boundingRect(m_resized)
                    temp_bboxes.append((x, y, w, h))

            with results_lock:
                latest_grouped_bboxes = temp_bboxes
        except Exception as e:
            print(f"AI Error: {e}")
        time.sleep(0.001)

def run_stream():
    global frame_buffer, keep_running
    active_alerts = {}
    next_id = 0
    frame_count = 0

    base_datetime = datetime.now(IST)

    ai_thread = threading.Thread(target=ai_worker_thread, daemon=True)
    ai_thread.start()

    while keep_running:
        cap = cv2.VideoCapture(INPUT_RTMP)
        if not cap.isOpened():
            time.sleep(5)
            continue

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        ffmpeg_cmd = [
            "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", str(TARGET_FPS), "-i", "-", 
            "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", 
            "-b:v", "2500k", "-f", "flv", OUTPUT_RTMP
        ]
        process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                elapsed_sec = frame_count / TARGET_FPS
                current_time = base_datetime + timedelta(seconds=elapsed_sec)
                
                if frame_count % FRAME_SKIP == 0:
                    with results_lock:
                        frame_buffer = frame
                
                frame_count += 1

                with results_lock:
                    current_ai_boxes = list(latest_grouped_bboxes)

                output = frame.copy()

                # Tracking Logic
                matched_boxes = set()
                for box in current_ai_boxes:
                    bx, by, bw, bh = box
                    cx, cy = bx + bw/2, by + bh/2
                    matched_id = None
                    for tid, data in active_alerts.items():
                        ox, oy, ow, oh = data["last_box"]
                        dist = np.sqrt((cx-(ox+ow/2))**2 + (cy-(oy+oh/2))**2)
                        if dist < MATCH_THRESHOLD:
                            matched_id = tid
                            break
                    
                    if matched_id is not None:
                        active_alerts[matched_id].update({
                            "last_box": box, 
                            "frames_left": PERSISTENCE_FRAMES,
                            "currently_detected": True
                        })
                        matched_boxes.add(matched_id)
                    else:
                        active_alerts[next_id] = {
                            "start": current_time, 
                            "last_box": box, 
                            "frames_left": PERSISTENCE_FRAMES,
                            "currently_detected": True
                        }
                        matched_boxes.add(next_id)
                        next_id += 1
                
                # Update persistence for unmatched alerts
                for tid in list(active_alerts.keys()):
                    if tid not in matched_boxes:
                        active_alerts[tid]["currently_detected"] = False
                        active_alerts[tid]["frames_left"] -= 1

                # UI Overlay
                header_text = f"MOPPING MACHINE DETECTION | {current_time.strftime('%Y-%m-%d %H:%M:%S')} IST"
                draw_styled_label(output, header_text, (20, 40), font_scale=0.7, bgcolor=(0, 100, 0))
                
                y_off = 80
                for tid, data in list(active_alerts.items()):
                    if data["frames_left"] > 0:
                        bx, by, bw, bh = data["last_box"]
                        stay_duration = int((current_time - data["start"]).total_seconds())
                        start_str = data["start"].strftime("%H:%M:%S")
                        
                        # Box Label
                        obj_label = f"MOPPING MACHINE | STAY: {stay_duration}s"
                        cv2.rectangle(output, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
                        draw_styled_label(output, obj_label, (bx, by - 10), bgcolor=(0, 100, 0))
                        
                        # Status Log
                        log_msg = f"Entry: {start_str} | Stay: {stay_duration}s"
                        draw_styled_label(output, log_msg, (20, y_off), font_scale=0.6, color=(255, 255, 255), bgcolor=(0, 0, 0))
                        y_off += 30
                    else:
                        # Remove expired alerts
                        del active_alerts[tid]

                process.stdin.write(output.tobytes())

        except Exception as e:
            print(f"Error: {e}")
        finally:
            cap.release()
            if process.stdin:
                process.stdin.close()
            process.terminate()

if __name__ == "__main__":
    try:
        run_stream()
    except KeyboardInterrupt:
        keep_running = False