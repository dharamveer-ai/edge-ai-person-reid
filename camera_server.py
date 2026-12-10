from flask import Flask, Response
import cv2
import time

app = Flask(__name__)

camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

def generate_frames():
    while True:
        success, frame = camera.read()

        if not success:
            time.sleep(0.1)
            continue

        success, buffer = cv2.imencode(
            ".jpg", frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        )

        if not success:
            continue

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            buffer.tobytes() + b'\r\n'
        )

@app.route("/")
def home():
    return "Laptop Camera Server Running"

@app.route("/health")
def health():
    return "Camera Server OK"

@app.route("/video")
def video():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

if __name__ == "__main__":
    if not camera.isOpened():
        print("ERROR: Laptop camera not detected")
    else:
        print("Laptop camera started successfully")

    app.run(host="0.0.0.0", port=5001, threaded=True)
