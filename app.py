"""StegaDetect - Flask application."""

import os
from pathlib import Path
from PIL import Image
from tempfile import TemporaryDirectory

from flask import Flask, render_template, request, send_from_directory, abort
from werkzeug.utils import secure_filename

from inference.external_view import (
    load_external,
    EXTERNAL_FIGURE_DIR,
    EXTERNAL_FIGURES,
)
from inference.preview import build_preview
from inference.model_view import group_models
from inference.stage3_view import load_stage3
from inference.external_final_view import (
    load_external_final,
    EXTERNAL_FINAL_FIGURES,
    EXTERNAL_FINAL_FIGURE_DIR,
)
from inference.optimization_view import (
    load_optimization,
    OPTIMIZATION_DIR,
    OPTIMIZATION_FIGURES,
)
from inference.benchmark_view import (
    load_benchmark, REPORT_DIR, FIGURES
)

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


@app.template_global()
def figure_dimensions(group, filename):
    """Return intrinsic dimensions of approved dashboard figures."""
    sources = {
        "benchmark": (
            REPORT_DIR / "figures",
            {name for figures in FIGURES.values()
             for name, title in figures},
        ),
        "optimization": (
            OPTIMIZATION_DIR,
            {name for name, title in OPTIMIZATION_FIGURES},
        ),
        "external": (
            EXTERNAL_FIGURE_DIR,
            {name for name, title in EXTERNAL_FIGURES},
        ),
        "external_final": (
            EXTERNAL_FINAL_FIGURE_DIR,
            {name for name, title in EXTERNAL_FINAL_FIGURES},
        ),
    }

    if group not in sources:
        return None

    directory, allowed = sources[group]

    if filename not in allowed:
        return None

    try:
        with Image.open(directory / filename) as img:
            return img.size
    except (OSError, ValueError):
        return None


@app.context_processor
def benchmark_context():
    try:
        return {"benchmark": load_benchmark()}
    except Exception:
        app.logger.exception("Benchmark loading failed")
        return {"benchmark": None}


@app.route("/benchmark/figures/<filename>")
def benchmark_figure(filename):
    allowed = {
        name
        for figures in FIGURES.values()
        for name, title in figures
    }

    if filename not in allowed:
        abort(404)

    return send_from_directory(
        REPORT_DIR / "figures",
        filename
    )


@app.context_processor
def optimization_context():
    try:
        return {"optimization": load_optimization()}
    except Exception:
        app.logger.exception("Optimization loading failed")
        return {"optimization": None}


@app.route("/optimization/figures/<filename>")
def optimization_figure(filename):
    allowed = {
        name for name, title in OPTIMIZATION_FIGURES
    }

    if filename not in allowed:
        abort(404)

    return send_from_directory(
        OPTIMIZATION_DIR,
        filename
    )


@app.context_processor
def external_context():
    try:
        return {"external": load_external()}
    except Exception:
        app.logger.exception("External evaluation loading failed")
        return {"external": None}


@app.route("/external/figures/<filename>")
def external_figure(filename):
    allowed = {
        name for name, title in EXTERNAL_FIGURES
    }

    if filename not in allowed:
        abort(404)

    return send_from_directory(
        EXTERNAL_FIGURE_DIR,
        filename
    )



@app.context_processor
def model_groups_context():
    return {
        "model_groups": group_models(list_models())
    }



@app.context_processor
def stage3_context():
    try:
        return {"stage3": load_stage3()}
    except Exception:
        app.logger.exception("Stage 3 loading failed")
        return {"stage3": None}



@app.context_processor
def external_final_context():
    try:
        return {"external_final": load_external_final()}
    except Exception:
        app.logger.exception("External Final loading failed")
        return {"external_final": None}


@app.route("/external-final/figures/<filename>")
def external_final_figure(filename):
    allowed = {
        name for name, title in EXTERNAL_FINAL_FIGURES
    }

    if filename not in allowed:
        abort(404)

    return send_from_directory(
        EXTERNAL_FINAL_FIGURE_DIR,
        filename,
    )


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

                preview = None

                try:
                    preview = build_preview(
                        file_path,
                        MODEL_REGISTRY[selected_model]["modality"]
                    )
                except Exception:
                    app.logger.exception("Preview generation failed")

                result = {
                    "preview": preview,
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