import os
import platform
import socket
from functools import wraps

import requests
from flask import Flask, jsonify, render_template, request, Response

app = Flask(__name__)

EDGE_URL = os.environ.get("EDGE_URL", "http://inference:5000").rstrip("/")
BACKUP_URL = os.environ.get("BACKUP_URL", "").rstrip("/")
EDGE_TOKEN = os.environ.get("EDGE_TOKEN", "").strip()
REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "30"))


def forward_request(base_url, path, method="GET", **kwargs):
    headers = kwargs.pop("headers", {})
    headers["X-Edge-Token"] = EDGE_TOKEN

    return requests.request(
        method,
        f"{base_url}{path}",
        headers=headers,
        timeout=REQUEST_TIMEOUT,
        **kwargs,
    )


def request_inference(path, method="GET", **kwargs):
    """Gunakan Jetson terlebih dahulu, lalu Azure backup jika gagal."""
    if not EDGE_TOKEN:
        return None, "EDGE_TOKEN belum dikonfigurasi."

    try:
        response = forward_request(EDGE_URL, path, method, **kwargs)
        if response.status_code < 500:
            return response, None
    except requests.RequestException:
        pass

    if BACKUP_URL:
        try:
            response = forward_request(BACKUP_URL, path, method, **kwargs)
            return response, None
        except requests.RequestException:
            pass

    return None, "Layanan primary dan backup tidak tersedia."


def admin_required(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        auth = request.authorization
        username = os.environ.get("ADMIN_USER", "")
        password = os.environ.get("ADMIN_PASSWORD", "")

        if (
            not username
            or not password
            or not auth
            or auth.username != username
            or auth.password != password
        ):
            return Response(
                "Authentication required",
                401,
                {"WWW-Authenticate": 'Basic realm="UAS Admin"'},
            )

        return func(*args, **kwargs)

    return wrapper


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/admin")
@admin_required
def admin_page():
    return render_template("admin.html")


@app.get("/health")
def health():
    return jsonify({
        "status": "healthy",
        "service": "sesi-4-cloud-dashboard",
        "hostname": socket.gethostname(),
        "architecture": platform.machine(),
        "kernel": platform.release(),
    })


@app.post("/api/predict")
def predict():
    if "image" not in request.files:
        return jsonify({"error": "File gambar wajib dikirim."}), 400

    image = request.files["image"]

    response, error = request_inference(
        "/api/predict",
        method="POST",
        files={
            "image": (
                image.filename or "upload.jpg",
                image.stream,
                image.content_type or "application/octet-stream",
            )
        },
    )

    if error:
        return jsonify({"error": error}), 503

    return Response(
        response.content,
        status=response.status_code,
        content_type=response.headers.get("Content-Type", "application/json"),
    )


@app.get("/api/stats")
@admin_required
def stats():
    response, error = request_inference("/api/stats")

    if error:
        return jsonify({"error": error}), 503

    return Response(
        response.content,
        status=response.status_code,
        content_type="application/json",
    )


@app.post("/api/stats/reset")
@admin_required
def reset_stats():
    response, error = request_inference(
        "/api/stats/reset",
        method="POST",
    )

    if error:
        return jsonify({"error": error}), 503

    return Response(
        response.content,
        status=response.status_code,
        content_type="application/json",
    )


@app.get("/api/stats/export")
@admin_required
def export_stats():
    response, error = request_inference("/api/stats/export")

    if error:
        return jsonify({"error": error}), 503

    return Response(
        response.content,
        status=response.status_code,
        content_type="application/json",
        headers={
            "Content-Disposition":
            'attachment; filename="hybrid_failover_stats.json"'
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(host="0.0.0.0", port=port)