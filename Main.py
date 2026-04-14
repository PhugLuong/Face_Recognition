import os
import pickle
import numpy as np
import cv2
import face_recognition
import cvzone
import json
from datetime import datetime
import time

# Load student data from JSON
def load_students():
    if os.path.exists("students.json"):
        with open("students.json", "r") as f:
            return json.load(f)
    return {}

# Save attendance log for the day
def save_attendance_log(studentInfo):
    log_file = "attendance_log.json"
    today_date = datetime.now().strftime("%Y-%m-%d")

    # Đọc file nếu tồn tại, nếu không thì tạo dữ liệu mới
    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            attendance_log = json.load(f)
    else:
        attendance_log = {}

    # Nếu ngày hôm nay chưa có log, tạo mới danh sách
    if today_date not in attendance_log:
        attendance_log[today_date] = []

    # Kiểm tra nếu sinh viên đã có trong danh sách điểm danh hôm nay chưa
    student_exist = any(entry["id"] == studentInfo["id"] for entry in attendance_log[today_date])
    
    if not student_exist:
        attendance_log[today_date].append({
            "id": studentInfo["id"],
            "name": studentInfo["name"],
            "major": studentInfo["major"],
            "attendance_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_attendance": studentInfo["total_attendance"]
        })

    # Ghi lại vào file
    with open(log_file, "w") as f:
        json.dump(attendance_log, f, indent=4)



cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

imgBackground = cv2.imread('Files/Resources/background.png')

# Importing the mode images into a list
folderModePath = 'Files/Resources/Modes'
modePathList = os.listdir(folderModePath)
imgModeList = [cv2.imread(os.path.join(folderModePath, path)) for path in modePathList]

# Load the encoding file
print("Loading Encode File ...")
file = open('EncodeStudent', 'rb')
encodeListKnownWithIds = pickle.load(file)
file.close()
encodeListKnown, studentIds = encodeListKnownWithIds
print("Encode File Loaded")

modeType = 0
counter = 0
id = -1
imgStudent = []
students = load_students()
scanning = False  # Trạng thái điểm danh

while True:
    success, img = cap.read()
    imgBackground[162:162 + 480, 55:55 + 640] = img
    imgBackground[44:44 + 633, 808:808 + 414] = imgModeList[modeType]

    # Hiển thị hướng dẫn
    cv2.putText(imgBackground, "Press 's' to scan", (850, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):  # Nhấn 's' để bắt đầu quét khuôn mặt
        scanning = True
        modeType = 1
        counter = 0

    if scanning:
        imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
        imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

        faceCurFrame = face_recognition.face_locations(imgS)
        encodeCurFrame = face_recognition.face_encodings(imgS, faceCurFrame)

        if faceCurFrame:
            for encodeFace, faceLoc in zip(encodeCurFrame, faceCurFrame):
                matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
                faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
                matchIndex = np.argmin(faceDis)

                if matches[matchIndex] and faceDis[matchIndex] < 0.37:
                    id = studentIds[matchIndex]
                    y1, x2, y2, x1 = faceLoc
                    y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
                    bbox = 55+x1, 162+y1, x2-x1, y2-y1 
                    imgBackground = cvzone.cornerRect(imgBackground, bbox, rt=0)

                    if counter == 0:
                        counter = 1
                        modeType = 1
                else:
                    modeType = 4
                    imgModeList[modeType] = cv2.resize(imgModeList[modeType], (414, 633)) 
                    imgBackground[44:44 + 633, 808:808 + 414] = imgModeList[modeType]
                    cv2.imshow("Face Attendance", imgBackground)
                    cv2.waitKey(1)
                    time.sleep(2)
                    scanning = False

            if counter != 0:
                if counter == 1:
                    studentInfo = students.get(id, None)
                    if studentInfo:
                        last_attendance = datetime.strptime(studentInfo['last_attendance_time'], "%Y-%m-%d %H:%M:%S")
                        secondsElapsed = (datetime.now() - last_attendance).total_seconds()
                        if secondsElapsed > 60:
                            studentInfo['total_attendance'] += 1
                            studentInfo['last_attendance_time'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            studentInfo['id'] = id
                            save_attendance_log(studentInfo)
                        else:
                            modeType = 3
                            counter = 0
                            imgBackground[44:44 + 633, 808:808 + 414] = imgModeList[modeType]
                            cv2.imshow("Face Attendance", imgBackground)  
                            cv2.waitKey(1)  
                            time.sleep(1)  
                            scanning = False

                if modeType != 3:
                    if 10 < counter < 20:
                        modeType = 2

                    imgBackground[44:44 + 633, 808:808 + 414] = imgModeList[modeType]
                    if counter <= 10:
                        cv2.putText(imgBackground, str(studentInfo['total_attendance']), (861, 125),
                                    cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 1)
                        cv2.putText(imgBackground, str(studentInfo['major']), (1006, 550),
                                    cv2.FONT_HERSHEY_COMPLEX, 0.5, (255, 255, 255), 1)
                        cv2.putText(imgBackground, str(id), (1006, 493),
                                    cv2.FONT_HERSHEY_COMPLEX, 0.5, (255, 255, 255), 1)
                        cv2.putText(imgBackground, str(studentInfo['standing']), (910, 625),
                                    cv2.FONT_HERSHEY_COMPLEX, 0.6, (100, 100, 100), 1)
                        cv2.putText(imgBackground, str(studentInfo['year']), (1025, 625),
                                    cv2.FONT_HERSHEY_COMPLEX, 0.6, (100, 100, 100), 1)
                        cv2.putText(imgBackground, str(studentInfo['starting_year']), (1125, 625),
                                    cv2.FONT_HERSHEY_COMPLEX, 0.6, (100, 100, 100), 1)
                        (w, h), _ = cv2.getTextSize(studentInfo['name'], cv2.FONT_HERSHEY_COMPLEX, 1, 1)
                        offset = (414 - w) // 2
                        cv2.putText(imgBackground, studentInfo['name'], (808 + offset, 445),
                                    cv2.FONT_HERSHEY_COMPLEX, 1, (50, 50, 50), 1)

                        imgStudent = cv2.imread(f'Files/Images/{id}.png')
                        imgStudent = cv2.resize(imgStudent, (216, 216))
                        imgBackground[175:175 + 216, 909:909 + 216] = imgStudent

                    counter += 1
                    if counter >= 20:
                        counter = 0
                        modeType = 0
                        studentInfo = {}
                        imgStudent = []
                        imgBackground[44:44 + 633, 808:808 + 414] = imgModeList[modeType]
                        scanning = False  # Dừng quét sau khi điểm danh

    else:
        modeType = 0
        counter = 0

    cv2.imshow("Face Attendance", imgBackground)
    if key == ord('q'):  # Thoát khi bấm 'q'
        break

cap.release()
cv2.destroyAllWindows()
