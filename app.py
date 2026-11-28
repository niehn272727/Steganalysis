from flask import Flask, render_template, request
from model import predict_image
import os

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":
        file = request.files.get("image")

        if file and file.filename:
            os.makedirs("uploads", exist_ok=True)

            path = os.path.join("uploads", file.filename)
            file.save(path)

            prediction, score = predict_image(path)

            result = {
                "filename": file.filename,
                "prediction": prediction,
                "score": score
            }

        else:
            result = {
                "error": "Chưa chọn ảnh."
            }

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
