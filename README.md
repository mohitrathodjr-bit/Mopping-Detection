# 🧹 Real-Time Mopping Machine Detection (SAM3)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Ultralytics](https://img.shields.io/badge/SAM3-Segment%20Anything-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-green)
![FFmpeg](https://img.shields.io/badge/FFmpeg-Live%20Stream-red)

An AI-powered video analytics system designed to detect and track **industrial floor cleaning machines** (scrubbers, moppers, sweepers) in real-time RTMP streams. It utilizes the **SAM3 (Segment Anything Model 3)** architecture with text-prompted segmentation to identify equipment, track usage duration, and re-stream the annotated footage.

---

## ✨ Key Features

- **Text-Prompted Detection:** Uses advanced prompts (e.g., "mopping machine", "floor scrubber", "cleaning robot") to identify specific industrial equipment without custom training.
- **Robust Tracking:** Implements a persistence buffer (`PERSISTENCE_FRAMES`) to keep tracking objects even if detection flickers or is briefly obstructed.
- **Real-Time Overlay:**
  - Draws bounding boxes around detected machines.
  - Displays "Stay Duration" timers.
  - Sidebar logging of entry times and duration.
- **RTMP In/Out:** Ingests a live stream and pushes the processed feed to a media server via FFmpeg.
- **Threaded Architecture:** Decouples AI inference from frame rendering to maintain stream stability.

---

## 🛠️ Prerequisites

### 1. Hardware
- **NVIDIA GPU:** Required for real-time inference (CUDA support).
- **RAM:** 8GB+ recommended.

### 2. Software
- **FFmpeg:** Must be installed and accessible via system PATH.
  - *Ubuntu:* `sudo apt install ffmpeg`
  - *Windows:* [Download FFmpeg](https://ffmpeg.org/download.html)
- **Python:** 3.9 or higher.

---

## 📦 Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/your-repo-name.git
    cd your-repo-name
    ```

2.  **Install Python dependencies:**
    ```bash
    pip install opencv-python numpy ultralytics pytz
    ```

3.  **Install PyTorch (CUDA Version):**
    *Visit [pytorch.org](https://pytorch.org/) for the command matching your CUDA version. Example for CUDA 12.1:*
    ```bash
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    ```

---

## 🧠 Model Setup (Hugging Face)

This project relies on the **SAM3** model weights (`sam3.pt`). Due to licensing and size, this file is **Gated** and hosted on Hugging Face.

### ⚠️ Important: You must download the model manually.

1.  **Request Access:** Go to the [Ultralytics/SAM3 Hugging Face page](https://huggingface.co/) (or the official repository) and accept the license terms if required.
2.  **Download:** Download the `sam3.pt` file.
3.  **Configure Path:**
    - Place the file in your project directory.
    - Open `main.py` and update the `MODEL_PATH` variable to point to your file:
      ```python
      # Example if file is in the same folder
      MODEL_PATH = "sam3.pt" 
      ```

---

## ⚙️ Configuration

Open `main.py` to adjust the settings at the top of the file:

| Variable | Description |
| :--- | :--- |
| `INPUT_RTMP` | The source video stream URL. |
| `OUTPUT_RTMP` | The destination URL where the AI stream is sent. |
| `TEXT_PROMPTS` | Keywords for the AI to detect (e.g., "floor scrubber"). |
| `CONF` | Detection confidence threshold (Default: `0.40`). |
| `INFERENCE_SIZE` | Resolution for AI processing (Higher = Accurate but slower). |
| `FRAME_SKIP` | Process every Nth frame to save resources. |

---

## 🚀 Usage

1.  Ensure your RTMP server (e.g., Ant Media, Wowza, MediaMTX) is running.
2.  Run the script:
    ```bash
    python main3.py
    ```
3.  The script will:
    - Load the SAM3 model on CUDA.
    - Connect to `INPUT_RTMP`.
    - Detect mopping machines and overlay data.
    - Push the result to `OUTPUT_RTMP`.

---

## 📝 Troubleshooting

- **Stream lags:** Increase `FRAME_SKIP` (e.g., to 6) or reduce `INFERENCE_SIZE` (e.g., to 640).
- **No detections:** Check if the object in the video matches the `TEXT_PROMPTS`. You can add more descriptive words to the list.
- **Model not found error:** Ensure `MODEL_PATH` in the code matches the actual location of your `sam3.pt` file.

---

## 📜 License
This project is for educational and industrial monitoring purposes. Please check the SAM3 license regarding commercial use.