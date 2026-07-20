import os
import cv2
import numpy as np

from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load trained model
model = load_model("model/traffic_model.h5")

classNames = [
    "Speed Limit 20",
    "Speed Limit 30",
    "Speed Limit 50",
    "Speed Limit 60",
    "Speed Limit 70",
    "Speed Limit 80",
    "End Speed Limit 80",
    "Speed Limit 100",
    "Speed Limit 120",
    "No Passing",
    "No Passing for Heavy Vehicles",
    "Right of Way",
    "Priority Road",
    "Yield",
    "Stop",
    "No Vehicles",
    "Heavy Vehicles Prohibited",
    "No Entry",
    "General Caution",
    "Dangerous Curve Left",
    "Dangerous Curve Right",
    "Double Curve",
    "Bumpy Road",
    "Slippery Road",
    "Road Narrows",
    "Road Work",
    "Traffic Signals",
    "Pedestrians",
    "Children Crossing",
    "Bicycles Crossing",
    "Beware of Ice",
    "Wild Animals",
    "End Speed + Passing Limits",
    "Turn Right Ahead",
    "Turn Left Ahead",
    "Ahead Only",
    "Go Straight or Right",
    "Go Straight or Left",
    "Keep Right",
    "Keep Left",
    "Roundabout",
    "End No Passing",
    "End No Passing by Heavy Vehicles"
]


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = ""
    confidence = 0.0
    image_path = ""

    if request.method == "POST":

        if "image" not in request.files:
            return render_template(
                "index.html",
                prediction="No image selected.",
                confidence="",
                image=""
            )

        file = request.files["image"]

        if file.filename == "":
            return render_template(
                "index.html",
                prediction="No image selected.",
                confidence="",
                image=""
            )

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            file.filename
        )

        file.save(filepath)

        image = cv2.imread(filepath)

        image = cv2.resize(image, (30, 30))
        image = image.astype("float32") / 255.0
        image = np.expand_dims(image, axis=0)

        predictionArray = model.predict(image, verbose=0)

        predictedClass = np.argmax(predictionArray)

        confidence = float(np.max(predictionArray) * 100)

        prediction = classNames[predictedClass]

        image_path = filepath

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=round(confidence, 2),
        image=image_path
    )


if __name__ == "__main__":
    app.run(debug=True)