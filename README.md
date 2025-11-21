
# 🛡️ YOLO-E PPE Detection Pipeline

A full workflow for extracting keyframes from videos, detecting PPE compliance using **YOLO‑E**, and generating annotated outputs and reports.

---

## 📌 Overview

This project automates PPE detection using **YOLO‑E segmentation + natural-language prompts** such as:

```
person wearing helmet, person wearing safety vest
```

The system:
- Extracts keyframes  
- Detects PPE items  
- Saves annotated images  
- Generates a detailed report per frame  

It is designed to verify whether workers in industrial or construction environments are **following safety instructions** such as wearing helmets, masks, vests, and shoes.

---

# 📘 Understanding the System (Theory + Real Use Case)

Ensuring safety in high‑risk workplaces is critical. Workers must follow PPE rules at all times, but manually monitoring compliance is time‑consuming and unrealistic.

This project uses **computer vision + natural-language AI** to automate this entire process.

### 🔍 How It Works Internally

1. **Video Input**  
   A CCTV or recorded video is given as input.

2. **Keyframe Extraction**  
   Frames are extracted at fixed intervals (e.g., every 1–2 seconds) to reduce processing overhead while still capturing events.

3. **YOLO‑E with Natural Prompts**  
   YOLO‑E understands prompts like:  
   - “person wearing helmet”  
   - “person wearing mask”  
   - “worker wearing safety vest”  

   These prompts are converted into embeddings and matched with detections.

4. **Frame‑Wise PPE Compliance Check**  
   For each frame, the system checks:  
   - Is the person wearing required equipment?  
   - If yes → **YES**  
   - If not → **NO**

5. **Annotated Outputs**  
   Bounding boxes + segmentation masks + labels are drawn on images.

6. **Report Generation**  
   A detailed `report.txt` file shows PPE compliance for each frame.

---

## 🧭 Real‑World Use Case Example

In a construction site, workers must wear:
- Helmet  
- Safety vest  
- Protective shoes  
- Mask  

This system automatically checks all workers in every extracted frame.

### Example Output:

```
frame_0.jpg: YES → person wearing helmet  
frame_0.jpg: NO  → person wearing safety vest
frame_0.jpg: YES → person wearing shoes
```

This helps:
✔️ Identify safety violations  
✔️ Maintain compliance logs  
✔️ Improve workplace safety  
✔️ Automate monitoring 24/7  

---

## 🚀 Features

- 🎞️ Automatic keyframe extraction (OpenCV)  
- 🧠 Natural-language prompt detection  
- ✔️ YES / NO compliance output  
- 🖼️ Annotated detection frames  
- 📄 report.txt summary generation  
- 📡 Ideal for safety analysis, surveillance & automation  

---

## 📂 Project Structure

```
project/
│
├── main2.py                 
├── extract_frames.py        
│
├── videos/
│   └── ppe-1.mp4            
│
├── output/
│   ├── frames/              
│   ├── annotated_*.jpg      
│   └── report.txt           
│
└── yoloe-11l-seg.pt         
```

---

## 📦 Installation

### Install required packages
```bash
pip install ultralytics opencv-python
```

### Add YOLO‑E model
Place the model file in the project directory:
```
yoloe-11l-seg.pt
```

---

## ▶️ How to Run

1. Place your input video inside `videos/`  
2. Run the script:
```bash
python main2.py
```
3. Provide prompts when asked:
```
person wearing helmet, person wearing shoes
```

---

## 📄 Output Details

### ✔️ `output/report.txt`
Shows PPE compliance per frame:
```
frame_0.jpg: YES → person wearing helmet
frame_0.jpg: NO  → person wearing safety vest
```

### ✔️ Annotated Frames
Stored as:
```
output/annotated_0.jpg
output/annotated_1.jpg
```

---

## 🧠 Pipeline Logic Summary

1. Load YOLO‑E  
2. Generate text embeddings  
3. Extract frames  
4. Predict PPE per frame  
5. Match detections to prompts  
6. Save annotated images  
7. Create final report  

---

## 🙌 Author
Developed by **Vamsi**  
Designed for industrial safety automation and compliance monitoring.

---

## 📬 Need Enhancements?

I can help you add:
- Real‑time webcam PPE detection  
- Violation alert system  
- Dashboard UI  
- Cloud upload & monitoring system  
- Multi‑camera support  

Just ask!

