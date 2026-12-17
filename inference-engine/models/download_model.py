import os
import urllib.request

BASE_DIR = os.path.dirname(__file__)
MODEL_URL = "https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx"
LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"

MODEL_PATH = os.path.join(BASE_DIR, "mobilenetv2-12.onnx")
LABELS_PATH = os.path.join(BASE_DIR, "imagenet_classes.txt")


def download_if_missing(url: str, dest: str, min_bytes: int):
    if os.path.isfile(dest) and os.path.getsize(dest) >= min_bytes:
        print(f"Sudah tersedia: {dest} ({os.path.getsize(dest):,} bytes)")
        return
    print(f"Mengunduh {url} -> {dest} ...")
    urllib.request.urlretrieve(url, dest)
    print(f"Selesai: {dest} ({os.path.getsize(dest):,} bytes)")


def main():
    download_if_missing(MODEL_URL, MODEL_PATH, 1_000_000)
    download_if_missing(LABELS_URL, LABELS_PATH, 5_000)


if __name__ == "__main__":
    main()
