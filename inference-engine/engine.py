import os
import time
import cv2
import numpy as np
import onnxruntime as ort


class HybridImageEngine:
    """Engine pengenalan gambar MobileNetV2 ONNX yang ringan untuk Jetson (aarch64) & Azure Backup (x86_64)."""

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, model_path: str, labels_path: str):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Model ONNX tidak ditemukan di '{model_path}'. "
                "Jalankan 'python models/download_model.py' terlebih dahulu."
            )
        self.model_path = model_path
        self.labels = self._load_labels(labels_path)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Batasi intra_op thread opsional via env agar ramah RAM 1 GiB di VM Azure
        threads = int(os.environ.get("ORT_NUM_THREADS", "0"))
        if threads > 0:
            sess_opts.intra_op_num_threads = threads

        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    @staticmethod
    def _load_labels(labels_path: str):
        if os.path.isfile(labels_path):
            with open(labels_path, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
            if lines:
                return lines
        return [f"class_{i}" for i in range(1000)]

    def _preprocess(self, image_bgr: np.ndarray) -> np.ndarray:
        h, w = image_bgr.shape[:2]
        side = min(h, w)
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        cropped = image_bgr[y0 : y0 + side, x0 : x0 + side]
        resized = cv2.resize(cropped, (224, 224), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - self.MEAN) / self.STD
        return np.transpose(norm, (2, 0, 1))[None, ...]

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits)
        exp = np.exp(shifted)
        return exp / np.sum(exp)

    def predict(self, image_bgr: np.ndarray, top_k: int = 3):
        blob = self._preprocess(image_bgr)
        t0 = time.perf_counter()
        outputs = self.session.run(None, {self.input_name: blob})
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        probs = self._softmax(outputs[0][0])
        top_indices = np.argsort(probs)[::-1][:top_k]

        predictions = []
        for idx in top_indices:
            cid = int(idx)
            label = self.labels[cid] if cid < len(self.labels) else f"class_{cid}"
            predictions.append({
                "class_id": cid,
                "label": label,
                "confidence": round(float(probs[cid]), 4),
                "confidence_pct": round(float(probs[cid]) * 100.0, 2),
            })

        return predictions, inference_ms
