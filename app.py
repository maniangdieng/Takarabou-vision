from flask import Flask, render_template, Response
import cv2
import numpy as np
import os

app = Flask(__name__)

# --- Chemins des fichiers modèles ---
MODEL_PATH = "face_model.yml"
LABELS_PATH = "labels.npy"

if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
    print("❌ ERREUR : Modèle introuvable → lance train.py d'abord")
    exit(1)

# --- Charger le modèle LBPH ---
model = cv2.face.LBPHFaceRecognizer_create()
model.read(MODEL_PATH)

# --- Charger les labels ---
label_map = np.load(LABELS_PATH, allow_pickle=True).item()

# --- Haar Cascade pour la détection des visages ---
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

video_capture = None

# --- Génération du flux vidéo pour Flask ---
def gen_frames():
    global video_capture
    if video_capture is None or not video_capture.isOpened():
        video_capture = cv2.VideoCapture(0)
        video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while True:
        success, frame = video_capture.read()
        if not success:
            break

        # Convertir en niveaux de gris pour la reconnaissance
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Détection des visages
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50,50)
        )

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face, (200, 200))

            # Reconnaissance
            label_id, confidence = model.predict(face_resized)
            name = label_map.get(label_id, "Inconnu")

            # Déterminer la couleur et le texte
            if confidence < 70:  # seuil pour considérer la personne reconnue
                color = (0, 255, 0)  # vert si reconnu
                label_text = f"{name} ({100-int(confidence)}%)"
            else:
                color = (0, 0, 255)  # rouge si inconnu
                label_text = "Inconnu"

            # Dessiner rectangle et texte
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label_text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Encoder l'image pour Flask
        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

    if video_capture is not None:
        video_capture.release()

# --- Routes Flask ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# --- Lancer le serveur Flask ---
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
