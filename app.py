# from flask import Flask, request, jsonify, render_template
# import joblib
# import numpy as np
# from pathlib import Path

# app = Flask(__name__)

# # load model
# model_data = joblib.load("model.pkl")
# pipeline = model_data["pipeline"]
# class_names = model_data["class_names"]

# @app.route("/")
# def home():
#     return render_template("index.html")

# @app.route("/predict", methods=["POST"])
# def predict():
#     file = request.files["file"]

#     # dummy features (replace with real ML later)
#     features = np.random.rand(1, 10)

#     pred = pipeline.predict(features)[0]
#     prob = pipeline.predict_proba(features)[0]

#     return jsonify({
#         "label": class_names[pred],
#         "confidence": float(max(prob))
#     })

# if __name__ == "__main__":
#     app.run(debug=True)
from flask import Flask, request, jsonify, render_template
from pathlib import Path
from ml_model import predict, load_model

app = Flask(__name__)

# load model once
pipeline, class_names = load_model(Path("model.pkl"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict_route():
    file = request.files["file"]

    file_path = Path("uploads") / file.filename
    file.save(file_path)

    result = predict(file_path, pipeline, class_names)

    print("ML RESULT:", result)

    # return jsonify({
    #     "label": result.get("label"),
    #     "confidence": result.get("confidence")
    # })
    return jsonify({
        "label": result.get("label", "unknown"),
        "confidence": float(result.get("confidence", 0)),
        "gps": result.get("gps")
    })

if __name__ == "__main__":
    app.run(debug=True)

# if __name__ == "__main__":
#     app.run(debug=True)

# @app.route("/predict", methods=["POST"])
# def predict_route():
#     file = request.files["file"]

#     file_path = Path("uploads") / file.filename
#     file.save(file_path)

#     # TEMP FIX (fake output)
#     return jsonify({
#         "label": "plastic",
#         "confidence": 0.85
#     })

