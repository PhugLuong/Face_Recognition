import cv2
import face_recognition
import pickle
import os
import json
import tkinter as tk
from tkinter import messagebox
from datetime import datetime
from PIL import Image, ImageTk

# Load student data from JSON
def load_students():
    if os.path.exists("students.json"):
        with open("students.json", "r") as f:
            return json.load(f)
    return {}

# Save student data to JSON
def save_students(students):
    with open("students.json", "w") as f:
        json.dump(students, f, indent=4)

# Load encodings from file
def load_encodings():
    if os.path.exists("EncodeStudent"):
        with open("EncodeStudent", 'rb') as file:
            encodeListKnownWithIds = pickle.load(file)
            return encodeListKnownWithIds[0]  # Return only encoding list
    return []

# Check if face is duplicate
def is_duplicate_face(encoding, known_encodings):
    if not known_encodings:
        return False
    distances = face_recognition.face_distance(known_encodings, encoding)
    return any(distance < 0.37 for distance in distances)

# Capture face image
def capture_face():
    cap = cv2.VideoCapture(0)
    cap.set(3, 640)
    cap.set(4, 480)
    
    known_encodings = load_encodings()
    
    while True:
        success, img = cap.read()
        cv2.imshow("Chụp ảnh sinh viên", img)
        key = cv2.waitKey(1)

        if key == 32:  # SPACE key to capture
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(img_rgb)

            if encodings:
                encoding = encodings[0]
                if is_duplicate_face(encoding, known_encodings):
                    messagebox.showerror("Lỗi", "Khuôn mặt này đã tồn tại trong hệ thống!")
                    cap.release()
                    cv2.destroyAllWindows()
                    return None
                else:
                    cap.release()
                    cv2.destroyAllWindows()
                    return img, encoding
            else:
                messagebox.showerror("Lỗi", "Không tìm thấy khuôn mặt! Vui lòng thử lại.")

# Save student data
def save_student():
    student_id = entry_id.get()
    name = entry_name.get()
    major = entry_major.get()
    starting_year = entry_start_year.get()
    standing = entry_standing.get()
    year = entry_year.get()
    
    if not student_id or not name or not major or not starting_year or not standing or not year:
        messagebox.showerror("Lỗi", "Vui lòng nhập đầy đủ thông tin sinh viên!")
        return
    
    students = load_students()
    if student_id in students:
        messagebox.showerror("Lỗi", "Sinh viên đã tồn tại!")
        return
    
    result = capture_face()
    if result is None:
        return
    
    img, encoding = result
    
    students[student_id] = {
        "name": name,
        "major": major,
        "starting_year": int(starting_year),
        "total_attendance": 0,
        "standing": standing,
        "year": int(year),
        "last_attendance_time": "2000-01-01 00:00:00"
    }
    save_students(students)
    
    img_path = f"Files/Images/{student_id}.png"
    cv2.imwrite(img_path, img)
    messagebox.showinfo("Thành công", f"Ảnh đã lưu: {img_path}")
    
    update_encoding_list()
    messagebox.showinfo("Thành công", f"Đã thêm sinh viên {name} (ID: {student_id}) vào hệ thống!")

# Update face encodings
def update_encoding_list():
    folderPath = 'Files/Images'
    pathList = os.listdir(folderPath)
    imgList = []
    studentIds = []
    
    for path in pathList:
        img = cv2.imread(os.path.join(folderPath, path))
        if img is not None:
            imgList.append(img)
            studentIds.append(os.path.splitext(path)[0])

    encodeListKnown = [face_recognition.face_encodings(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))[0] for img in imgList]
    encodeListKnownWithIds = [encodeListKnown, studentIds]
    
    with open("EncodeStudent", 'wb') as file:
        pickle.dump(encodeListKnownWithIds, file)
    
    print("Encoding Updated & File Saved")

# GUI setup
root = tk.Tk()
root.title("Thêm Sinh Viên")
root.geometry("300x300")

tk.Label(root, text="ID Sinh Viên:").pack()
entry_id = tk.Entry(root)
entry_id.pack()

tk.Label(root, text="Tên Sinh Viên:").pack()
entry_name = tk.Entry(root)
entry_name.pack()

tk.Label(root, text="Chuyên Ngành:").pack()
entry_major = tk.Entry(root)
entry_major.pack()

tk.Label(root, text="Năm Bắt Đầu:").pack()
entry_start_year = tk.Entry(root)
entry_start_year.pack()

tk.Label(root, text="Xếp Loại (G/B):").pack()
entry_standing = tk.Entry(root)
entry_standing.pack()

tk.Label(root, text="Số Năm Học:").pack()
entry_year = tk.Entry(root)
entry_year.pack()

tk.Button(root, text="Thêm Sinh Viên", command=save_student).pack()
root.mainloop()
