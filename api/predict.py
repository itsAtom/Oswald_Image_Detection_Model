
from http.server import BaseHTTPRequestHandler
from ultralytics import YOLO
from PIL import Image
import io
import json
import base64

from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / "exp-2.pt"
model = YOLO(str(MODEL_PATH))

class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            content_length = int(self.headers["Content-Length"])
            body = self.rfile.read(content_length)
            data = json.loads(body)

            image_data = base64.b64decode(data["image"].split(",")[1])
            image = Image.open(io.BytesIO(image_data)).convert("RGB")

            results = model.predict(image, conf=0.25)

            detections = []

            for result in results:
                for box in result.boxes:
                    detections.append({
                        "confidence": round(float(box.conf[0]), 3),
                        "class": int(box.cls[0]),
                        "coordinates": [
                            round(float(x), 2)
                            for x in box.xyxy[0].tolist()
                        ]
                    })

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            self.wfile.write(json.dumps({
                "detections": detections
            }).encode())

        except Exception as e:
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "error": str(e)
            }).encode())

