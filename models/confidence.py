import insightface
from insightface.app import FaceAnalysis
from PIL import Image
from pathlib import Path
from pillow_heif import register_heif_opener
import numpy as np

register_heif_opener()

PHOTO_DIR = Path("data/photos")

# -----------------------
# INIT FACE ANALYSIS
# -----------------------
app = FaceAnalysis(allowed_modules=['detection', 'genderage'])
app.prepare(ctx_id=0 if True else -1, det_size=(640, 640))  # ctx_id=-1 uses CPU

# -----------------------
# LOAD IMAGES
# -----------------------
def load_images(directory: Path):
    images = []
    for file in directory.iterdir():
        if file.suffix.lower() in [".jpg", ".jpeg", ".heic"]:
            try:
                img = Image.open(file).convert("RGB")
                images.append((file, img))
            except Exception as e:
                print(f"Skipping {file}: {e}")
    return images

# -----------------------
# FACE / EXPRESSION SCORE
# -----------------------
def face_score(image: Image.Image):
    img_np = np.array(image)
    faces = app.get(img_np)

    if len(faces) == 0:
        return 0.0

    scores = []
    for face in faces:
        conf = face.det_score
       
        scores.append(conf)

    return max(scores)

# -----------------------
# PROCESS PHOTOS
# -----------------------
def process_photos():
    images = load_images(PHOTO_DIR)
    results = []

    for path, image in images:
        score = face_score(image)
        results.append((path.name, score))
        print(f"{path.name} -> {score:.2f}")

    results.sort(key=lambda x: x[1], reverse=True)

    print("\nTop face/expression photos:")
    for r in results[:10]:
        print(r)

# -----------------------
# RUN
# -----------------------
if __name__ == "__main__":
    process_photos()