
import cv2
import numpy as np
from insightface.app import FaceAnalysis

app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

app.prepare(ctx_id=-1, det_size=(640, 640))

cap = cv2.VideoCapture(0)

previous_embedding = None

print("Face embedding test started. Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    faces = app.get(frame)

    if len(faces) > 0:

        # Select the largest detected face
        face = max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) *
                          (f.bbox[3] - f.bbox[1])
        )

        # Extract normalized ArcFace embedding
        embedding = face.normed_embedding

        print("Embedding shape:", embedding.shape)

        if previous_embedding is not None:

            similarity = float(
                np.dot(previous_embedding, embedding)
            )

            print(
                "Face similarity:",
                round(similarity, 4)
            )

        previous_embedding = embedding.copy()

        x1, y1, x2, y2 = map(int, face.bbox)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Face Embedding Generated",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    cv2.imshow("ArcFace Embedding Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
