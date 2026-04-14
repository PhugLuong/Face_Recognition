import face_recognition
import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score

# Thư mục chứa tất cả dữ liệu test
root_folder = "testData"

# Lấy danh sách tất cả người (tên thư mục)
person_folders = [f for f in os.listdir(root_folder) if os.path.isdir(os.path.join(root_folder, f))]

# Tạo encoding đại diện cho mỗi người
known_encodings = []
known_labels = []

for person in person_folders:
    person_folder = os.path.join(root_folder, person)
    image_files = [f for f in os.listdir(person_folder) if f.endswith(('jpg', 'png', 'jpeg'))]

    if len(image_files) == 0:
        print(f"Thư mục {person} không có ảnh nào, bỏ qua.")
        continue

    # Chọn ảnh đầu tiên làm ảnh chuẩn để so sánh
    reference_image_path = os.path.join(person_folder, image_files[0])  
    reference_image = face_recognition.load_image_file(reference_image_path)
    reference_encoding = face_recognition.face_encodings(reference_image)

    if len(reference_encoding) == 0:
        print(f"Không tìm thấy khuôn mặt trong ảnh gốc của {person}, bỏ qua.")
        continue

    known_encodings.append(reference_encoding[0])
    known_labels.append(person)

# Dữ liệu đánh giá
y_true = []
y_pred = []

# Duyệt qua từng người để kiểm tra
for person in person_folders:
    person_folder = os.path.join(root_folder, person)
    image_files = [f for f in os.listdir(person_folder) if f.endswith(('jpg', 'png', 'jpeg'))]

    for image_name in image_files:
        image_path = os.path.join(person_folder, image_name)

        # Đọc ảnh test
        test_image = face_recognition.load_image_file(image_path)
        test_encodings = face_recognition.face_encodings(test_image)

        if len(test_encodings) > 0:
            test_encoding = test_encodings[0]

            # So sánh với tất cả người đã lưu
            matches = face_recognition.compare_faces(known_encodings, test_encoding)
            face_distances = face_recognition.face_distance(known_encodings, test_encoding)

            best_match_index = np.argmin(face_distances)  # Tìm chỉ số của khuôn mặt khớp nhất

            if matches[best_match_index]:  # Nếu có khớp
                predicted_label = known_labels[best_match_index]
            else:
                predicted_label = "Unknown"  # Nếu không khớp với ai

            # Cập nhật dữ liệu cho confusion matrix
            y_true.append(person)  # Nhãn thực tế là tên thư mục
            y_pred.append(predicted_label)  # Nhãn dự đoán

# Tạo Confusion Matrix
labels = person_folders + ["Unknown"]
cm = confusion_matrix(y_true, y_pred, labels=labels)

# Tính Accuracy
accuracy = accuracy_score(y_true, y_pred)
print(f"Accuracy: {accuracy:.2%}")  

# Vẽ Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title(f"Face Recognition Confusion Matrix\nAccuracy: {accuracy:.2%}")
plt.show()
