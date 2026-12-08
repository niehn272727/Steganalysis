"""StegaDetect - Flask application."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from inference.engine import (
    MODEL_REGISTRY,
    list_models,
    missing_files,
    predict_file,
    get_threshold,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 51 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".pgm", ".png", ".bmp",
    ".tif", ".tiff", ".wav"
}


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    selected_model = "spam"

    if request.method == "POST":
        selected_model = request.form.get("model", "spam")
        file = request.files.get("file")

        try:
            if selected_model not in MODEL_REGISTRY:
                raise ValueError("Mô hình không hợp lệ.")

            if missing_files(selected_model):
                raise ValueError("Mô hình chưa sẵn sàng.")

            if not file or not file.filename:
                raise ValueError("Vui lòng chọn file.")

            filename = secure_filename(file.filename)

            if not filename:
                raise ValueError("Tên file không hợp lệ.")

            suffix = Path(filename).suffix.lower()

            if suffix not in ALLOWED_EXTENSIONS:
                raise ValueError("Định dạng không được hỗ trợ.")

            with TemporaryDirectory() as temp_dir:
                file_path = Path(temp_dir) / filename
                file.save(file_path)

                prediction = predict_file(
                    file_path,
                    selected_model
                )

                threshold = get_threshold(selected_model)

                result = {
                    "filename": filename,
                    "prediction": (
                        "Stego" if prediction.label == 1
                        else "Cover"
                    ),
                    "label": prediction.label,
                    "score": float(prediction.score),
                    "threshold": threshold,
                    "model_name": prediction.model_name,
                    "elapsed_sec": prediction.elapsed_sec,
                    "modality": MODEL_REGISTRY[
                        selected_model
                    ]["modality"],
                }

        except (ValueError, FileNotFoundError) as exc:
            result = {"error": str(exc)}

        except Exception:
            app.logger.exception("Inference failed")
            result = {
                "error": "Phân tích thất bại. "
                         "Vui lòng kiểm tra file hoặc model."
            }

    return render_template(
        "index.html",
        result=result,
        models=list_models(),
        selected_model=selected_model,
    )


@app.errorhandler(413)
def file_too_large(error):
    return render_template(
        "index.html",
        result={"error": "File tải lên quá lớn."},
        models=list_models(),
        selected_model="spam",
    ), 413


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False,
    )