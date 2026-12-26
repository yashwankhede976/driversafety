"""Download the MediaPipe Face Landmarker model used for accurate eye detection.

Run once:  python download_model.py

The file is about 3.7 MB and is saved to models/face_landmarker.task, which is
git-ignored. Its SHA-256 checksum is verified so a corrupted or tampered
download is rejected. This is the only time the app contacts Google's model
storage; detection afterwards runs fully offline.
"""

import hashlib
import os
import sys
import tempfile
import urllib.request

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "face_landmarker.task")


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if os.path.isfile(DEST) and sha256_of(DEST) == MODEL_SHA256:
        print(f"Model already present and verified: {DEST}")
        return 0

    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    print(f"Downloading {MODEL_URL}")
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(DEST), suffix=".part")
    os.close(fd)
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp_path)
        actual = sha256_of(tmp_path)
        if actual != MODEL_SHA256:
            print(f"Checksum mismatch.\n  expected {MODEL_SHA256}\n  got      {actual}", file=sys.stderr)
            return 1
        os.replace(tmp_path, DEST)
    except OSError as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    print(f"Saved and verified: {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
