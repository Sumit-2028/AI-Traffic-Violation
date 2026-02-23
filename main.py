import cv2
import easyocr
import mysql.connector
from ultralytics import YOLO
import torch
from datetime import datetime

# --- CONFIGURATION ---
VIDEO_SOURCE = 0          # Webcam. Change to "video.mp4" for file.
CONFIDENCE_THRESHOLD = 0.5
DB_PASSWORD = "@Sumit2028"  # Database password

# --- SYSTEM CHECK ---
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"\n[SYSTEM] 🚀 Hardware Accelerator: {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}")

# --- DATABASE LOGGING ---
def log_to_db(violation_type, plate_text, bike_id, conf):
    try:
        db = mysql.connector.connect(
            host="localhost", user="root", password=DB_PASSWORD, database="traffic_ai"
        )
        cursor = db.cursor()
        sql = "INSERT INTO violations (violation_type, plate_number, location, confidence) VALUES (%s, %s, %s, %s)"
        val = (violation_type, plate_text, f"Bike_ID_{bike_id}", float(conf))
        cursor.execute(sql, val)
        db.commit()
        print(f"   └── [💾 DATABASE] Saved: {violation_type} | Plate: {plate_text}")
        db.close()
    except Exception as e:
        print(f"   └── [❌ DB ERROR] {e}")

# --- LOAD MODELS ---
print("[SYSTEM] ⏳ Loading Traffic Model (YOLOv8)...")
model_traffic = YOLO('yolov8n.pt') 
model_traffic.to(device)

print("[SYSTEM] ⏳ Loading Helmet Model...")
try:
    model_helmet = YOLO('helmet.pt') # Ensure 'helmet.pt' is in the folder
    model_helmet.to(device)
    HAS_HELMET_MODEL = True
    print("[SYSTEM] ✅ Helmet Model Loaded!")
except Exception as e:
    print(f"[SYSTEM] ⚠️ 'helmet.pt' not found. Skipping helmet checks. ({e})")
    HAS_HELMET_MODEL = False

print("[SYSTEM] ⏳ Loading OCR Engine...")
reader = easyocr.Reader(['en'], gpu=True) 

# --- HELPER: CHECK HELMET ---
def is_wearing_helmet(rider_crop):
    if not HAS_HELMET_MODEL: return True
    # Run helmet model on the cropped rider image
    results = model_helmet(rider_crop, verbose=False)
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            # ADJUST THIS based on your specific helmet model's classes
            # Usually: 0 = Helmet, 1 = No Helmet (or Head)
            if cls == 1: 
                return False 
    return True

# --- MAIN LOOP ---
cap = cv2.VideoCapture(VIDEO_SOURCE)
cap.set(3, 1280)
cap.set(4, 720)

print(f"\n[SYSTEM] ✅ Camera Active. Press 'q' to exit.\n")

while True:
    ret, frame = cap.read()
    if not ret: break

    # 1. Detect Traffic (Bikes & Persons)
    results = model_traffic.track(frame, persist=True, verbose=False, classes=[0, 3])
    
    bikes = []
    persons = []

    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            id = int(box.id[0]) if box.id is not None else -1
            cls = int(box.cls[0])
            conf = box.conf[0]

            if cls == 3 and conf > 0.5: # Motorcycle
                bikes.append({'box': [x1, y1, x2, y2], 'id': id})
            elif cls == 0 and conf > 0.5: # Person
                persons.append([x1, y1, x2, y2])

    # 2. Logic Per Bike
    if len(bikes) > 0:
        print(f"--- Frame {datetime.now().strftime('%H:%M:%S')} ---")

    for bike in bikes:
        bx1, by1, bx2, by2 = bike['box']
        bid = bike['id']
        
        # A. Find Riders on this Bike
        riders = []
        for p in persons:
            px1, py1, px2, py2 = p
            p_center_x = (px1 + px2) // 2
            p_center_y = (py1 + py2) // 2
            
            # Check if person center is inside bike box
            if bx1 < p_center_x < bx2 and by1 < p_center_y < by2:
                riders.append(p)
                cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 255, 0), 2) # Green Rider Box

        rider_count = len(riders)
        violations = []

        # B. Check Helmets (Only if riders exist)
        helmet_violation = False
        if rider_count > 0:
            for rider in riders:
                rx1, ry1, rx2, ry2 = rider
                rider_img = frame[ry1:ry2, rx1:rx2]
                if rider_img.size > 0:
                    if not is_wearing_helmet(rider_img):
                        helmet_violation = True
                        cv2.rectangle(frame, (rx1, ry1), (rx2, ry1+30), (0, 0, 255), 2) # Red Head Box

        # C. Build Violation List
        if rider_count > 2:
            violations.append("Triple Riding")
        if helmet_violation:
            violations.append("No Helmet")

        # D. Handle Status
        if len(violations) > 0:
            violation_text = " & ".join(violations)
            status = f"VIOLATION ({violation_text})"
            color = (0, 0, 255) # Red

            # Draw Alert
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 4)
            cv2.putText(frame, status, (bx1, by1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            print(f" > Bike {bid}: {status}")

            # E. OCR & Save (Only on Violation)
            # Crop ONLY the bottom 50% of the bike for the plate to increase accuracy
            bike_height = by2 - by1
            plate_roi = frame[by1 + int(bike_height / 2):by2, bx1:bx2] 
            
            try:
                ocr_out = reader.readtext(plate_roi)
                for (bbox, text, prob) in ocr_out:
                    if prob > 0.4:
                        clean_text = ''.join(e for e in text if e.isalnum())
                        if len(clean_text) > 4:
                            print(f"   └── [👁️ OCR] Found Plate: {clean_text}")
                            cv2.putText(frame, f"Plate: {clean_text}", (bx1, by2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                            log_to_db(violation_text, clean_text, bid, prob)
            except:
                pass
        else:
            print(f" > Bike {bid}: Safe ({rider_count} Riders)")
            cv2.putText(frame, f"Safe: {rider_count}", (bx1, by1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Traffic AI System", frame)
    
    # Press 'q' to quit the video window
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()