import torch
import clip
import torch.nn as nn
from PIL import Image
from pathlib import Path
from insightface.app import FaceAnalysis
import numpy as np
from pillow_heif import register_heif_opener

register_heif_opener()

# --- CONFIG ---
PHOTO_DIR = Path("data/photos")
WEIGHTS_PATH = "models/aesthetic.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- LAION MLP ARCHITECTURE ---
class AestheticMLP(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 1024), nn.Dropout(0.2),
            nn.Linear(1024, 128), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.Dropout(0.1),
            nn.Linear(64, 16), nn.Linear(16, 1)
        )
    def forward(self, x): return self.layers(x)

# --- INITIALIZE MODELS ---
# 1. InsightFace (For Face Quality)
app = FaceAnalysis(name='buffalo_l', allowed_modules=['detection'])
app.prepare(ctx_id=0 if torch.cuda.is_available() else -1, det_size=(640, 640))

# 2. CLIP + Aesthetic (For Engagement/Vibe)
clip_model, clip_preprocess = clip.load("ViT-L/14", device=DEVICE)
aesthetic_net = AestheticMLP(768).to(DEVICE)
aesthetic_net.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
aesthetic_net.eval()

# --- SCORING LOGIC ---
def get_scores(path: Path):
    try:
        pil_img = Image.open(path).convert("RGB")
        
        # A. Aesthetic Score (1-10)
        img_input = clip_preprocess(pil_img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            image_features = clip_model.encode_image(img_input)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            vibe_score = aesthetic_net(image_features.float()).item()

        # B. Face Score (0-1)
        img_np = np.array(pil_img)
        faces = app.get(img_np)
        face_conf = max([f.det_score for f in faces]) if faces else 0.0

        # C. Combined Engagement Score
        # We weight the 'Vibe' heavily but reward photos with clear faces
        final_score = (vibe_score * 0.7) + (face_conf * 3.0) 
        
        return final_score, vibe_score, face_conf
    except Exception as e:
        print(f"Error processing {path.name}: {e}")
        return 0, 0, 0

def process():
    results = []
    for file in PHOTO_DIR.glob("*"):
        if file.suffix.lower() in [".jpg", ".jpeg", ".heic"]:
            score, vibe, face = get_scores(file)
            results.append((file.name, score, vibe, face))
            print(f"Processed {file.name}: {score:.2f}")

    # Sort by Final Engagement Score
    results.sort(key=lambda x: x[1], reverse=True)

    print("\n--- TOP ENGAGING PHOTOS ---")
    print(f"{'Filename':<20} | {'Total':<8} | {'Vibe':<8} | {'Face':<8}")
    for name, total, v, f in results[:10]:
        print(f"{name[:20]:<20} | {total:<8.2f} | {v:<8.2f} | {f:<8.2f}")

if __name__ == "__main__":
    process()