from flask import Flask, render_template, request
import cv2
from ultralytics import YOLO

app = Flask(__name__)

# Load YOLOv8 model
model = YOLO("yolov8n.pt")


@app.route("/")
def home():
    return render_template("index.html", status="🟢 Status : Ready")


@app.route("/start", methods=["POST"])
def start():
    cap = cv2.VideoCapture(0)

    cv2.namedWindow("CodeAlpha Object Detection", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("CodeAlpha Object Detection", 900, 650)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        for box in results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            print(f"{model.names[cls]} : {conf:.2f}")
        annotated_frame = results[0].plot()

        cv2.imshow("CodeAlpha Object Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    return render_template(
        "index.html",
        status="🟢 Camera Started Successfully! Press Q to Stop."
    )


if __name__ == "__main__":
    app.run(debug=True)