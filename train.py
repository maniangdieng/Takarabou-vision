import cv2
import numpy as np
import os

# Dossier des données
data_dir = "data"

# Haar Cascade pour détecter les visages
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

faces = []
labels = []
label_map = {}
current_label = 0

# Parcours des dossiers (1 dossier = 1 personne)
for person_name in os.listdir(data_dir):
    person_dir = os.path.join(data_dir, person_name)
    if not os.path.isdir(person_dir):
        continue

    label_map[current_label] = person_name
    print(f"📁 Apprentissage : {person_name} → label {current_label}")

    for filename in os.listdir(person_dir):
        if filename.lower().endswith((".jpg", ".png", ".jpeg")):
            img_path = os.path.join(person_dir, filename)

            image = cv2.imread(img_path)
            if image is None:
                print(f"⚠️ Image invalide : {img_path}")
                continue

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            detected_faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5
            )

            if len(detected_faces) == 0:
                print(f"❌ Aucun visage détecté : {img_path}")
                continue

            for (x, y, w, h) in detected_faces:
                face = gray[y:y+h, x:x+w]
                face = cv2.resize(face, (200, 200))
                faces.append(face)
                labels.append(current_label)

    current_label += 1

# Vérification
if len(faces) == 0:
    print("❌ ERREUR : Aucun visage utilisable trouvé")
    exit(1)

print(f"\n✅ {len(faces)} visages appris pour {len(label_map)} personnes")

# Entraînement du modèle LBPH
model = cv2.face.LBPHFaceRecognizer_create(
    radius=1,
    neighbors=8,
    grid_x=8,
    grid_y=8
)

model.train(faces, np.array(labels))

# Sauvegarde
model.save("face_model.yml")
np.save("labels.npy", label_map)

print("💾 Modèle sauvegardé → face_model.yml")
print("💾 Labels sauvegardés → labels.npy")
