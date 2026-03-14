
# Aesthetic models try to predict how visually pleasing an image is.

# They are trained on datasets where humans rated images 1–10 for beauty/quality.

# Typical things they learn:

# composition

# lighting

# symmetry

# color harmony

# depth of field

# subject separation

# professional look


import torch
import numpy as np
from PIL import Image
from pathlib import Path
from pillow_heif import register_heif_opener
from aesthetics_predictor import AestheticsPredictorV1
from transformers import CLIPProcessor

# -----------------------
# ENABLE HEIC SUPPORT
# -----------------------
register_heif_opener()

# -----------------------
# PATHS
# -----------------------
PHOTO_DIR = Path("data/photos")
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# -----------------------
# LOAD HUGGING FACE AESTHETIC MODEL
# -----------------------
MODEL_ID = "shunk031/aesthetics-predictor-v1-vit-large-patch14"

predictor = AestheticsPredictorV1.from_pretrained(MODEL_ID).to(device)
processor = CLIPProcessor.from_pretrained(MODEL_ID)

predictor.eval()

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
# AESTHETIC SCORE FUNCTION
# -----------------------
def aesthetic_score(image: Image.Image):
    # preprocess image for CLIP-based aesthetic model
    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = predictor(**inputs)
        score = outputs.logits.item()  # scalar score

    return score

# -----------------------
# PROCESS PHOTOS
# -----------------------
def process_photos():
    images = load_images(PHOTO_DIR)
    results = []

    for path, image in images:
        score = aesthetic_score(image)
        results.append((path.name, score))
        print(f"{path.name} -> {score:.2f}")

    # sort by score descending
    results.sort(key=lambda x: x[1], reverse=True)

    print("\nTop aesthetic photos:")
    for r in results[:10]:
        print(r)

# -----------------------
# RUN SCRIPT
# -----------------------
if __name__ == "__main__":
    process_photos()