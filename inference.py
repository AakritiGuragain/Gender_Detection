import cv2
import joblib
import numpy as np

from insightface.app import FaceAnalysis
from insightface.utils import face_align

# =========================================================
# LOAD MODEL (SVC)
# =========================================================
model = joblib.load("gender_rbf_arcface.pkl")  # your trained SVC model

# =========================================================
# LOAD ARCFACE
# =========================================================
app = FaceAnalysis(
    name='buffalo_l',
    providers=['CPUExecutionProvider']
)

app.prepare(ctx_id=0)

# Get recognition backbone
rec_model = None
for name, m in app.models.items():
    if 'recognition' in name.lower() or 'w600k' in name.lower():
        rec_model = m
        break

if rec_model is None:
    rec_model = app.models.get('recognition')

print("ArcFace loaded successfully.")


# =========================================================
# INFERENCE FUNCTION
# =========================================================
def predict_gender(image_path):

    img = cv2.imread(image_path)

    if img is None:
        print("Could not load image.")
        return

    faces = app.get(img)

    if len(faces) == 0:
        print("No face detected.")
        return

    # largest face
    faces = sorted(
        faces,
        key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]),
        reverse=True
    )

    face = faces[0]
    bbox = face.bbox.astype(int)

    # align face
    aligned = face_align.norm_crop(img, landmark=face.kps)

    # TTA embeddings
    emb_views = []
    for view in [aligned, cv2.flip(aligned, 1)]:
        feat = rec_model.get_feat(view).flatten()
        feat = feat / (np.linalg.norm(feat) + 1e-8)
        emb_views.append(feat)

    embedding = np.mean(emb_views, axis=0)
    embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
    embedding = embedding.reshape(1, -1)

    # =====================================================
    # PREDICTION
    # =====================================================
    pred = model.predict(embedding)[0]
    label = "Female" if pred == 1 else "Male"

    # =====================================================
    # CONFIDENCE (SVC)
    # =====================================================
    score = None
    confidence = None

    if hasattr(model, "decision_function"):
        score = float(model.decision_function(embedding)[0])
        confidence = 1 / (1 + np.exp(-score))  # sigmoid normalization

    # =====================================================
    # OUTPUT
    # =====================================================
    print("\n==============================")
    print("PREDICTION RESULT")
    print("==============================")

    print(f"Predicted Label : {label}")

    if confidence is not None:
        print(f"Confidence      : {confidence:.4f}")

    if score is not None:
        print(f"Score           : {score:.4f}")

    print(f"Face Score      : {getattr(face, 'det_score', None)}")
    print(f"Embedding Norm  : {np.linalg.norm(embedding):.4f}")

    # =====================================================
    # VISUALIZATION
    # =====================================================
    display_text = label
    if confidence is not None:
        display_text += f" {confidence*100:.1f}%"

    cv2.rectangle(img, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0,255,0), 2)

    cv2.putText(
        img,
        display_text,
        (bbox[0], bbox[1]-10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0,255,0),
        2
    )

    cv2.imshow("Gender Prediction", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# =========================================================
# RUN
# =========================================================
image_path = input("Enter image path: ")
predict_gender(image_path)