import cv2
import os
import numpy as np
from insightface.app import FaceAnalysis

# ----------------------------
# 🔧 ตั้งค่าโมเดล InsightFace
# ----------------------------
app = FaceAnalysis(name='buffalo_l', allowed_modules=['detection', 'recognition'])
app.prepare(ctx_id=0, det_size=(640, 640))

# ----------------------------
# 📂 โหลดข้อมูลใบหน้าที่รู้จัก
# ----------------------------
known_faces = {}
dataset_dir = 'datasets'  # โฟลเดอร์หลักที่เก็บโฟลเดอร์แต่ละคน

for person_name in os.listdir(dataset_dir):
    person_path = os.path.join(dataset_dir, person_name)
    if not os.path.isdir(person_path):
        continue

    embeddings = []
    for filename in os.listdir(person_path):
        if not filename.lower().endswith(('.jpg', '.png', '.jpeg')):
            continue

        img_path = os.path.join(person_path, filename)
        img = cv2.imread(img_path)
        if img is None:
            continue

        faces = app.get(img)
        if len(faces) > 0:
            # ใช้ใบหน้าที่ Align แล้วเพื่อความแม่นยำสูงขึ้น
            aligned_face = faces[0].normed_embedding
            emb = aligned_face / np.linalg.norm(aligned_face)
            embeddings.append(emb)

    if embeddings:
        known_faces[person_name] = embeddings
        print(f"[INFO] Loaded {len(embeddings)} faces for {person_name}")

print(f"\n✅ Total registered people: {len(known_faces)}\n")

# ----------------------------
# 🎥 เปิดกล้องตรวจจับ
# ----------------------------
video_capture = cv2.VideoCapture(0)

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    faces = app.get(frame)
    for face in faces:
        bbox = face.bbox.astype(int)
        embedding = face.normed_embedding / np.linalg.norm(face.normed_embedding)

        best_name = "Unknown"
        best_similarity = 0

        # ----------------------------
        # 🔍 เทียบกับทุกคนในฐานข้อมูล
        # ----------------------------
        for name, emb_list in known_faces.items():
            # คำนวณ cosine similarity กับทุก embedding ของคนๆ นั้น
            sims = [np.dot(embedding, known_emb) for known_emb in emb_list]
            sim = ((np.max(sims) + 1) / 2) * 100  # แปลงจาก -1~1 → 0~100%
            if sim > best_similarity:
                best_similarity = sim
                best_name = name

        # ----------------------------
        # 🎯 แสดงผลลัพธ์
        # ----------------------------
        threshold_similarity = 70
        if best_similarity < threshold_similarity:  # หากความคล้าย < 70% ถือว่า Unknown
            best_name = "Unknown"
            color = (0, 0, 255)  # 🔴 แดง
            # text = f"{best_name} ({best_similarity:.1f}%)"
            text = best_name
        else:
            color = (0, 255, 0)  # 🟢 เขียว
            text = f"{best_name} ({best_similarity:.1f}%)"

        # วาดกรอบ + ชื่อ
        cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
        cv2.putText(frame, text, (bbox[0], bbox[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow('Video', frame)

    # กด 'q' เพื่อออก
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
