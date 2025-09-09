import cv2
import os
import numpy as np
from insightface.app import FaceAnalysis

# -----------------------
# 1. เตรียมโมเดล InsightFace
# -----------------------
app = FaceAnalysis(allowed_modules=['detection', 'recognition'])
app.prepare(ctx_id=0, det_size=(1024, 1024))  # เพิ่ม det_size เพื่อ detect ใบหน้าเล็ก, ctx_id=-1 ถ้า CPU

# -----------------------
# 2. สร้างฐาน known_faces จากหลายรูปต่อคน
# -----------------------
known_faces = {}
dataset_dir = 'datasets'  # โฟลเดอร์หลักเก็บรูปคน

for person_name in os.listdir(dataset_dir):
    person_path = os.path.join(dataset_dir, person_name)
    if os.path.isdir(person_path):
        embeddings = []
        for filename in os.listdir(person_path):
            if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
                img_path = os.path.join(person_path, filename)
                img = cv2.imread(img_path)
                faces = app.get(img)
                if len(faces) > 0:
                    embeddings.append(faces[0].embedding)
                else:
                    print(f"[Warning] ไม่พบใบหน้าใน {filename}")
        if embeddings:
            # ใช้ค่าเฉลี่ย embedding หลายรูป
            known_faces[person_name] = np.mean(embeddings, axis=0)
            print(f"[Info] สร้าง embedding ให้ {person_name} จาก {len(embeddings)} รูป")

# Debug: ตรวจสอบ embedding
print("\n[Debug] Known faces embeddings:")
for name, emb in known_faces.items():
    print(name, emb[:5], emb.shape)

# -----------------------
# 3. ฟังก์ชันแปลง distance -> similarity %
# -----------------------
def get_similarity(dist, threshold=1.2):
    """
    dist: Euclidean distance
    threshold: ระยะสูงสุดที่ยอมรับ *
    คืนค่า similarity เป็น %
    """
    similarity = max(0, (1 - dist / threshold)) * 100
    return similarity

# -----------------------
# 4. เปิดวิดีโอ
# -----------------------
video_capture = cv2.VideoCapture("GPS.mp4")

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    faces = app.get(frame)

    for face in faces:
        bbox = face.bbox.astype(int)
        embedding = face.embedding

        # Debug: embedding จากวิดีโอ
        print("Video face embedding:", embedding[:5], embedding.shape)

        # -----------------------
        # เปรียบเทียบกับ known_faces
        # -----------------------
        best_name = "Unknown"
        best_similarity = 0

        for name, known_emb in known_faces.items():
            embedding_norm = embedding / np.linalg.norm(embedding)
            known_emb_norm = known_emb / np.linalg.norm(known_emb)
            dist = np.linalg.norm(embedding_norm - known_emb_norm) / 2  # normalized 0-1

            sim = get_similarity(dist, threshold=1.2)
            print(f"[Debug] Compare with {name}: dist={dist:.4f}, sim={sim:.2f}%")
            if sim > best_similarity:
                best_similarity = sim
                best_name = name

        # -----------------------
        # ตรวจสอบ threshold 60%
        # -----------------------
        threshold_similarity = 60
        if best_similarity < threshold_similarity:
            best_name = "Unknown"
            box_color = (0, 0, 255)  # แดง BGR
            text = best_name  # ไม่โชว์ %
        else:
            box_color = (0, 255, 0)  # เขียว BGR
            text = f"{best_name} ({best_similarity:.1f}%)"  # โชว์ %

        # แสดงกรอบและข้อความ
        cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), box_color, 2)
        cv2.putText(frame, text, (bbox[0], bbox[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, box_color, 2)

    cv2.imshow('Video', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
