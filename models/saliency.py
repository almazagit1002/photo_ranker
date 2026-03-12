import warnings
warnings.filterwarnings("ignore")

import os
import torch
import numpy as np
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms
from pillow_heif import register_heif_opener
from deepgaze_pytorch import DeepGazeIIE
import cv2
import matplotlib.pyplot as plt

# enable HEIC support
register_heif_opener()

PHOTO_DIR = Path("data/photos")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------
# LOAD MODEL
# -----------------------
model = DeepGazeIIE(pretrained=True).to(device)
model.eval()

# -----------------------
# IMAGE TRANSFORM
# -----------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# -----------------------
# SALIENCY FUNCTION
# -----------------------
def saliency_score(image):
    img_tensor = transform(image).unsqueeze(0).to(device)
    centerbias = torch.zeros((1, 224, 224)).to(device)

    with torch.no_grad():
        log_density = model(img_tensor, centerbias)

    saliency_map = torch.exp(log_density).cpu().numpy()[0]
    saliency_map = saliency_map / saliency_map.max()

    # use mean as default score
    score = saliency_map.mean()
    return score, saliency_map

# -----------------------
# SHOW HEATMAP FUNCTION
# -----------------------
def show_saliency(image_path, saliency_map):
    from PIL import Image
    import numpy as np
    import cv2
    import matplotlib.pyplot as plt

    # --- Load image with PIL (works for JPG & HEIC)
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))
    img = np.array(img)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # --- Ensure saliency_map is 2D
    if saliency_map.ndim > 2:
        saliency_map = saliency_map.squeeze()
    
    # --- Convert to 8-bit single channel
    saliency_uint8 = (saliency_map * 255).astype(np.uint8)

    # --- Apply heatmap
    heatmap = cv2.applyColorMap(saliency_uint8, cv2.COLORMAP_JET)

    # --- Overlay heatmap on original image
    overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

    # --- Display
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    output_dir = Path("data/saliency")
    output_dir.mkdir(parents=True, exist_ok=True)  # parents=True ensures all intermediate folders are created

    # Build output path
    output_path = output_dir / f"saliency_{image_path.stem}.png"

    # Save figure
    plt.savefig(output_path)
    plt.close()
# -----------------------
# LOAD IMAGES
# -----------------------
def load_images(directory: Path):
    images = []
    for file in directory.iterdir():
        if file.suffix.lower() in [".jpg", ".jpeg", ".heic"]:
            try:
                img = Image.open(file).convert("RGB")
                images.append((file, img))  # store Path object
            except Exception as e:
                print(f"Skipping {file.name}: {e}")
    return images

# -----------------------
# PROCESS PHOTOS
# -----------------------
def process_photos():
    images = load_images(PHOTO_DIR)
    results = []

    for file_path, image in images:
        score, saliency_map = saliency_score(image)
        results.append((file_path.name, score))
        print(f"{file_path.name} -> {score:.4f}")

        # show heatmap for each photo
        show_saliency(file_path, saliency_map)

    results.sort(key=lambda x: x[1], reverse=True)

    print("\nTop photos:")
    for r in results[:10]:
        print(r)

# -----------------------
# MAIN
# -----------------------
if __name__ == "__main__":
    process_photos()