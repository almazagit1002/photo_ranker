# photo_ranker
python -m venv .venv
source .venv/bin/activate
pip install git+https://github.com/matthias-k/DeepGaze.git
pip install git+https://github.com/openai/CLIP.git


photo_pipeline/
│
├── pipeline/
│   ├── loader.py
│   ├── embedding.py
│   ├── clustering.py
│   ├── feature_extraction.py
│   ├── scoring.py
│   └── ranking.py
│
├── models/
│   ├── saliency.py
│   ├── aesthetics.py
│   └── confidence.py
│
├── utils/
│   ├── sharpness.py
│   └── normalization.py
│
└── main.py


load_photos()
      ↓
compute_embeddings()
      ↓
cluster_photos()
      ↓
for each cluster:
      extract_features()
      compute_score()
      rank_cluster()

for each singleton:
      extract_features()
      compute_score()
