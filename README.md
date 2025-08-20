import cv2
import mediapipe as mp
import numpy as np
import os
from datetime import datetime

# ======= ตั้งค่าการบันทึกลง Excel/CSV =======
PREFERRED_XLSX = True
XLSX_PATH = "squat_log.xlsx"
CSV_PATH = "squat_log.csv"

use_xlsx = False
wb = ws = None
# บันทึกแบบ “รายรอบ” (rep): 1 รอบ = นั่งลงถึงจุดล่างสุดแล้วลุกกลับมายืน
headers = [
    "timestamp", "rep", 
    "knee_min_angle", "back_max_angle",
    "knee_ok_in_rep", "back_ok_in_rep"
]

def init_writer():
    """เตรียมไฟล์เขียนผลลัพธ์"""
    global use_xlsx, wb, ws
    if PREFERRED_XLSX:
        try:
            from openpyxl import Workbook, load_workbook
            use_xlsx = True
            if os.path.exists(XLSX_PATH):
                wb = load_workbook(XLSX_PATH)
                ws = wb.active
                # เติม header หากยังไม่มี
                first_cell = ws.cell(row=1, column=1).value
                if ws.max_row == 1 and (first_cell is None or str(first_cell).strip() == ""):
                    for i, h in enumerate(headers, start=1):
                        ws.cell(row=1, column=i, value=h)
                    wb.save(XLSX_PATH)
            else:
                wb = Workbook()
                ws = wb.active
                ws.title = "log"
                for i, h in enumerate(headers, start=1):
                    ws.cell(row=1, column=i, value=h)
                wb.save(XLSX_PATH)
        except Exception:
            use_xlsx = False
    if not use_xlsx:
        if not os.path.exists(CSV_PATH):
            with open(CSV_PATH, "w", encoding="utf-8") as f:
                f.write(",".join(headers) + "\n")

def save_row(row):
    """บันทึก 1 แถวลงไฟล์"""
    global use_xlsx, wb, ws
    if use_xlsx and wb and ws:
        ws.append(row)
        wb.save(XLSX_PATH)
    else:
        line = ",".join([str(x) for x in row])
        with open(CSV_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")

init_writer()

# ======= ค่ากำหนดเกณฑ์ท่าทาง =======
STAND_THRESHOLD = 165     # ยืนตรง: เข่าเหยียด > ค่านี้
BOTTOM_THRESHOLD = 90     # ลึกพอ: เข่างอ < ค่านี้

# เกณฑ์ “ถูก” รายเฟรม
KNEE_OK_MIN, KNEE_OK_MAX = 50, 180
BACK_OK_MIN, BACK_OK_MAX = 0, 35

# ======= ส่วนตรวจจับท่าทาง =======
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# ✅ เปิดกล้อง UC-684
cap = cv2.VideoCapture(1)   # ถ้า 1 ไม่ติด ลองเปลี่ยนเป็น 0 หรือ 2
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

def calculate_angle(a, b, c):
    """คำนวณมุมจากจุด 3 จุด"""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(np.degrees(radians))
    if angle > 180:
        angle = 360 - angle
    return angle

# ======= ตัวแปรสถานะรายรอบ =======
rep_count = 0
rep_active = False
hit_bottom = False

rep_knee_error = False
rep_back_error = False

rep_knee_min = 999.0
rep_back_max = 0.0

last_rep_knee_ok = None
last_rep_back_ok = None
last_knee_min = None
last_back_max = None

if not cap.isOpened():
    print("ไม่สามารถเปิดกล้อง UC-684 ได้")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("ไม่สามารถรับภาพจากกล้อง")
        break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        landmarks = results.pose_landmarks.landmark

        # ใช้ข้างซ้าย
        ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE].x, landmarks[mp_pose.PoseLandmark.LEFT_ANKLE].y]
        knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE].x, landmarks[mp_pose.PoseLandmark.LEFT_KNEE].y]
        hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP].x, landmarks[mp_pose.PoseLandmark.LEFT_HIP].y]
        shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].y]

        knee_angle = calculate_angle(hip, knee, ankle)
        back_angle = calculate_angle(hip, shoulder, ankle)

        # แสดงมุม
        cv2.putText(image, f"Knee Angle: {int(knee_angle)}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
        cv2.putText(image, f"Back Angle: {int(back_angle)}", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

        # ======= เครื่องจักรสถานะรายรอบ =======
        is_standing = knee_angle > STAND_THRESHOLD
        is_bottom = knee_angle < BOTTOM_THRESHOLD

        if not rep_active:
            if not is_standing:  # เริ่มรอบ
                rep_active = True
                hit_bottom = False
                rep_knee_error = False
                rep_back_error = False
                rep_knee_min = 999.0
                rep_back_max = 0.0
        else:
            rep_knee_min = min(rep_knee_min, knee_angle)
            rep_back_max = max(rep_back_max, back_angle)

            if not (KNEE_OK_MIN <= knee_angle <= KNEE_OK_MAX):
                rep_knee_error = True
            if not (BACK_OK_MIN <= back_angle <= BACK_OK_MAX):
                rep_back_error = True

            if is_bottom:
                hit_bottom = True

            if hit_bottom and is_standing:  # จบรอบ
                rep_count += 1
                knee_ok_in_rep = 0 if rep_knee_error else 1
                back_ok_in_rep = 0 if rep_back_error else 1

                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                row = [
                    now, rep_count,
                    int(rep_knee_min), int(rep_back_max),
                    knee_ok_in_rep, back_ok_in_rep
                ]
                save_row(row)

                last_rep_knee_ok = knee_ok_in_rep
                last_rep_back_ok = back_ok_in_rep
                last_knee_min = int(rep_knee_min)
                last_back_max = int(rep_back_max)

                rep_active = False
                hit_bottom = False

        # ======= แสดงผลสรุปบนหน้าจอ =======
        cv2.putText(image, f"Reps: {rep_count}", (50, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        if last_rep_knee_ok is not None and last_rep_back_ok is not None:
            knee_text = "OK" if last_rep_knee_ok == 1 else "Wrong"
            back_text = "OK" if last_rep_back_ok == 1 else "Wrong"
            cv2.putText(image, f"Knee:{knee_text} (min {last_knee_min})", (50, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 200, 0) if knee_text=="OK" else (0, 0, 255), 2)
            cv2.putText(image, f"Back:{back_text} (max {last_back_max})", (50, 220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 200, 0) if back_text=="OK" else (0, 0, 255), 2)

    cv2.imshow('Squat Rep Tracker (UC-684)', image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
