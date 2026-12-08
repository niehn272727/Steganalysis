document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("analysis-form");
    const fileInput = document.getElementById("file");
    const fileName = document.getElementById("file-name");
    const modelSelect = document.getElementById("model");
    const inputGuide = document.getElementById("input-guide");
    const analyzeButton = document.getElementById("analyze-button");

    const MAX_SIZE = 50 * 1024 * 1024;

    const IMAGE_EXTENSIONS = [
        ".pgm", ".png", ".bmp", ".tif", ".tiff"
    ];

    const AUDIO_EXTENSIONS = [".wav"];

    function getModality() {
        const option =
            modelSelect.options[modelSelect.selectedIndex];

        return option?.dataset.modality || "image";
    }

    function getAllowedExtensions() {
        return getModality() === "audio"
            ? AUDIO_EXTENSIONS
            : IMAGE_EXTENSIONS;
    }

    function updateGuide() {
        const modality = getModality();

        if (modality === "audio") {
            fileInput.accept = ".wav";

            inputGuide.textContent =
                "Audio WAV PCM 16-bit, mono, " +
                "16 kHz, thời lượng đúng 3 giây.";
        } else {
            fileInput.accept = IMAGE_EXTENSIONS.join(",");

            inputGuide.textContent =
                "Ảnh grayscale 8-bit, " +
                "kích thước 256 × 256 pixels.";
        }
    }

    function validateFile() {
        fileInput.setCustomValidity("");

        const file = fileInput.files[0];

        if (!file) {
            fileName.textContent = "Chưa chọn file";
            return false;
        }

        const extension = "." +
            file.name.split(".").pop().toLowerCase();

        const sizeMB = (file.size / 1024 / 1024).toFixed(2);

        fileName.textContent =
            `${file.name} (${sizeMB} MB)`;

        if (file.size > MAX_SIZE) {
            fileInput.setCustomValidity(
                "File vượt quá giới hạn 50 MB."
            );

            return false;
        }

        if (!getAllowedExtensions().includes(extension)) {
            fileInput.setCustomValidity(
                "Định dạng file không phù hợp với mô hình."
            );

            return false;
        }

        return true;
    }

    fileInput.addEventListener("change", () => {
        validateFile();
        fileInput.reportValidity();
    });

    modelSelect.addEventListener("change", () => {
        updateGuide();
        validateFile();
    });

    form.addEventListener("submit", (event) => {
        if (!validateFile()) {
            event.preventDefault();
            fileInput.reportValidity();
            return;
        }

        analyzeButton.disabled = true;
        analyzeButton.textContent = "Đang phân tích...";
    });

    window.addEventListener("pageshow", () => {
        analyzeButton.disabled = false;
        analyzeButton.textContent = "Phân tích dữ liệu";
    });

    updateGuide();
});