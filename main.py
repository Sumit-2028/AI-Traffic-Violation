import cv2
import math
import easyocr
import mysql.connector
from ultralytics import YOLO
import torch

# --- CONFIGURATION ---
VIDEO_SOURCE = 0 # Webcam
# VIDEO_SOURCE = "traffic_video.mp4" # Use this for file
CONFIDENCE_THRESHOLD = 0.5

# --- CHECK GPU ---
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"🚀 Running on: {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}")

# --- DATABASE ---
def log_violation(violation_list, plate_text, bike_id):
    try:
        # Join multiple violations with " & " (e.g., "Triple Riding & No Helmet")
        violation_str = " & ".join(violation_list)
        
        db = mysql.connector.connect(
            host="localhost", user="root", password="password", database="traffic_ai"
        )
        cursor = db.cursor()
        sql = "INSERT INTO violations (violation_type, plate_number, location, confidence) VALUES (%s, %s, %s, %s)"
        val = (violation_str, plate_text, f"Bike_ID_{bike_id}", 0.99)
        cursor.execute(sql, val)
        db.commit()
        print(f"[💾 SAVED] {violation_str} | Plate: {plate_text}")
        db.close()
    except Exception as e:
        print(f"[⚠️ DB ERROR] {e}")

# --- LOAD MODELS ---
print("⏳ Loading Standard YOLOv8 (for Bikes/Persons)...")
model_traffic = YOLO('yolov8n.pt') 
model_traffic.to(device)

print("⏳ Loading Helmet Model (Make sure you have helmet.pt)...")
# Note: You must have a 'helmet.pt' file in your folder. 
# If you don't have one yet, this line will fail. See instructions below.
try:
    model_helmet = YOLO('helmet.pt') 
    model_helmet.to(device)
    HAS_HELMET_MODEL = True
except:
    print("⚠️ 'helmet.pt' not found! Skipping helmet detection.")
    HAS_HELMET_MODEL = False

print("⏳ Loading OCR Engine...")
reader = easyocr.Reader(['en'], gpu=True) 

# --- HELMET CHECK FUNCTION ---
def check_helmet(rider_img):
    if not HAS_HELMET_MODEL:
        return True # Assume wearing helmet if we can't check
    
    # Run the helmet model on just the rider's image (cropped)
    results = model_helmet(rider_img, verbose=False)
    for r in results:
        for box in r.boxes:
            # You need to know your model's class IDs. 
            # Usually: 0 = Helmet, 1 = No Helmet (Check your specific model)
            cls = int(box.cls[0]) 
            if cls == 1: # Assuming 1 is 'No Helmet'
                return False 
    return True # Default to True if nothing detected

# --- MAIN LOOP ---
cap = cv2.VideoCapture(VIDEO_SOURCE)

while True:
    ret, frame = cap.read()
    if not ret: break

    # 1. Detect Bikes & Persons
    results = model_traffic.track(frame, persist=True, verbose=False, classes=[0, 3])
    
    bikes = []
    persons = []

    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            id = int(box.id[0]) if box.id is not None else -1
            cls = int(box.cls[0])

            if cls == 3: # Motorcycle
                bikes.append({'box': [x1, y1, x2, y2], 'id': id})
            elif cls == 0: # Person
                persons.append([x1, y1, x2, y2])

    # 2. Analyze Each Bike
    for bike in bikes:
        bx1, by1, bx2, by2 = bike['box']
        bike_id = bike['id']
        
        # Identify Riders on this Bike
        riders = []
        for p in persons:
            px1, py1, px2, py2 = p
            p_center_x = (px1 + px2) // 2
            p_center_y = (py1 + py2) // 2
            
            # If person center is inside bike box
            if bx1 < p_center_x < bx2 and by1 < p_center_y < by2:
                riders.append(p)
                # Draw Green Box on Riders
                cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 255, 0), 2)

        rider_count = len(riders)
        violations = []

        # --- LOGIC STEP 1: Check Helmet for EACH Rider ---
        helmet_violation = False
        if rider_count > 0:
            for rider in riders:
                rx1, ry1, rx2, ry2 = rider
                # Crop the rider to check for helmet
                rider_img = frame[ry1:ry2, rx1:rx2]
                if rider_img.size > 0:
                    wearing_helmet = check_helmet(rider_img)
                    if not wearing_helmet:
                        helmet_violation = True
                        # Draw Red Box on Head
                        cv2.rectangle(frame, (rx1, ry1), (rx2, ry1+50), (0, 0, 255), 2)

        # --- LOGIC STEP 2: Build Violation List ---
        
        # Rule A: Triple Riding
        if rider_count > 2:
            violations.append("Triple Riding")
        
        # Rule B: No Helmet (Applied to everyone)
        if helmet_violation:
            violations.append("No Helmet")

        # --- LOGIC STEP 3: Take Action ---
        if len(violations) > 0:
            violation_text = " & ".join(violations)
            color = (0, 0, 255) # Red

            # Draw Box & Text
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 4)
            cv2.putText(frame, f"VIOLATION: {violation_text}", (bx1, by1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # OCR & Save
            # (Only saving if we haven't saved this bike recently - simplified here)
            bike_roi = frame[by1:by2, bx1:bx2]
            try:
                ocr_out = reader.readtext(bike_roi)
                for (bbox, text, prob) in ocr_out:
                    if prob > 0.4:
                        clean_text = ''.join(e for e in text if e.isalnum())
                        if len(clean_text) > 4:
                            # Show Plate on Screen
                            cv2.putText(frame, f"Plate: {clean_text}", (bx1, by2 + 30), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                            
                            print(f"🚨 FOUND VIOLATION: {violation_text} | Plate: {clean_text}")
                            log_violation(violations, clean_text, bike_id)
            except:
                pass
        
        else:
            # Safe Rider
            cv2.putText(frame, f"Safe ({rider_count})", (bx1, by1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Traffic AI", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()