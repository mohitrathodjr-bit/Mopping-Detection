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

TIME_MODE = "realtime" 
MANUAL_START_TIME = "2025-12-14 20:08:10" 

# Focused prompts for railway cleaning equipment
TEXT_PROMPTS = [
    "mopping machine", "floor cleaning vehicle", "industrial floor scrubber", "cleaning robot"
]

MODEL_PATH = "/home/vmukti/Mohit/SAM-Test/box/sam3.pt"
CONF = 0.30  # Lowered slightly to ensure the machine is caught consistently
DEVICE = "cuda"       
TARGET_FPS = 20  
INFERENCE_SIZE = 640

FRAME_SKIP = 4  # Process AI every 4th frame to balance load

# TRACKING & PERSISTENCE
MERGE_DISTANCE = 10
PERSISTENCE_FRAMES = 60 
MAX_DETECTION_AREA_RATIO = 0.40  # Mopping machines can be large in frame
MATCH_THRESHOLD = 80 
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

def get_grouped_boxes(boxes, thresh):
    if not boxes: return []
    current_boxes = list(boxes)
    changed = True
    while changed:
        changed = False
        new_boxes = []
        skip = set()
        for i in range(len(current_boxes)):
            if i in skip: continue
            x1, y1, w1, h1 = current_boxes[i]
            for j in range(i + 1, len(current_boxes)):
                if j in skip: continue
                x2, y2, w2, h2 = current_boxes[j]
                if not (x1 + w1 + thresh < x2 or x2 + w2 + thresh < x1 or 
                        y1 + h1 + thresh < y2 or y2 + h2 + thresh < y1):
                    nx1, ny1 = min(x1, x2), min(y1, y2)
                    nx2, ny2 = max(x1+w1, x2+w2), max(y1+h1, y2+h2)
                    x1, y1, w1, h1 = nx1, ny1, nx2-nx1, ny2-ny1
                    skip.add(j)
                    changed = True
            new_boxes.append((x1, y1, w1, h1))
            skip.add(i)
        current_boxes = new_boxes
    return current_boxes

def ai_worker_thread():
    global frame_buffer, latest_grouped_bboxes
    try:
        predictor = SAM3SemanticPredictor(overrides=dict(
            conf=CONF, task="segment", model=MODEL_PATH, device=DEVICE, 
            imgsz=INFERENCE_SIZE, half=True, verbose=False
        ))
    except Exception as e:
        print(f"❌ AI Init Error: {e}")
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
                    if area < 100: continue 
                    if area > (h_orig * w_orig * MAX_DETECTION_AREA_RATIO): continue
                    x, y, w, h = cv2.boundingRect(m_resized)
                    temp_bboxes.append((x, y, w, h))

            grouped = get_grouped_boxes(temp_bboxes, MERGE_DISTANCE)
            with results_lock:
                latest_grouped_bboxes = grouped
        except Exception as e:
            print(f"AI Error: {e}")
        time.sleep(0.001)

def run_stream():
    global frame_buffer, keep_running
    active_alerts = {}
    next_id = 0
    frame_count = 0  

    if TIME_MODE == "manual":
        base_datetime = datetime.strptime(MANUAL_START_TIME, "%Y-%m-%d %H:%M:%S")
        base_datetime = IST.localize(base_datetime)
    else:
        base_datetime = datetime.now(IST)

    ai_thread = threading.Thread(target=ai_worker_thread, daemon=True)
    ai_thread.start()

    while keep_running:
        cap = cv2.VideoCapture(INPUT_RTMP)
        if not cap.isOpened():
            time.sleep(5); continue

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
                if not ret: break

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
                        active_alerts[matched_id].update({"last_box": box, "frames_left": PERSISTENCE_FRAMES})
                    else:
                        active_alerts[next_id] = {"start": current_time, "last_box": box, "frames_left": PERSISTENCE_FRAMES}
                        next_id += 1

                # UI Overlay
                header_text = f"RAILWAY CLEANING MONITOR | {current_time.strftime('%Y-%m-%d %H:%M:%S')} IST"
                draw_styled_label(output, header_text, (20, 40), font_scale=0.7, bgcolor=(139, 0, 0))
                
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
                        
                        # Sidebar Status Log
                        log_msg = f"● MACHINE {tid} | Entry: {start_str} | Stay: {stay_duration}s"
                        draw_styled_label(output, log_msg, (20, y_off), font_scale=0.6, color=(255, 255, 255), bgcolor=(0, 0, 0))
                        y_off += 30
                        data["frames_left"] -= 1
                    else:
                        del active_alerts[tid]

                process.stdin.write(output.tobytes())

        except Exception as e: print(f"Error: {e}")
        finally:
            cap.release()
            if process.stdin: process.stdin.close()
            process.terminate()

if __name__ == "__main__":
    try: run_stream()
    except KeyboardInterrupt: keep_running = False