"""
Specialist B (change-VQA) — REAL bi-temporal images, not synthetic.

Pulls from LEVIR-CC: real before/after satellite image pairs (Texas,
USA, 5-14 years apart) with real human-written captions describing what
changed. Fully automated, no manual download step.

Run on your own machine (needs internet):
    pip install datasets pillow huggingface_hub
    python get_specialist_b_real_images.py
"""
import os
import shutil
import json
from pathlib import Path
from PIL import Image
from huggingface_hub import hf_hub_download

OUT = Path("specialist_b_real_testset")
IMG_DIR = OUT / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

N = 10  # how many real before/after pairs to pull

print(f"Connecting to Hugging Face LEVIR-CC to pull {N} authentic bi-temporal satellite pairs...")

# 1. Download Captions JSON
captions_path = hf_hub_download(
    repo_id="DoryokuX/LEVIR-CC",
    filename="Levir-CC-dataset/LevirCCcaptions.json",
    repo_type="dataset",
)

with open(captions_path, "r", encoding="utf-8") as f:
    captions_data = json.load(f)

# Filter for pairs where actual real change occurred (changeflag == 1)
changed_entries = [img for img in captions_data.get("images", []) if img.get("changeflag") == 1]
selected_entries = changed_entries[:N]

print(f"Selected {len(selected_entries)} authentic changed bi-temporal pairs with human captions.")

records = []
for i, item in enumerate(selected_entries):
    fname = item.get("filename")  # e.g., "train_000010.png"
    split = item.get("split", "train")
    
    # Download A (T1 Pre-event) and B (T2 Post-event)
    repo_path_a = f"Levir-CC-dataset/images/{split}/A/{fname}"
    repo_path_b = f"Levir-CC-dataset/images/{split}/B/{fname}"
    
    local_a = hf_hub_download(repo_id="DoryokuX/LEVIR-CC", filename=repo_path_a, repo_type="dataset")
    local_b = hf_hub_download(repo_id="DoryokuX/LEVIR-CC", filename=repo_path_b, repo_type="dataset")
    
    target_a_name = f"pair_{i:02d}_image_t1_before.png"
    target_b_name = f"pair_{i:02d}_image_t2_after.png"
    
    target_a_path = IMG_DIR / target_a_name
    target_b_path = IMG_DIR / target_b_name
    
    shutil.copyfile(local_a, target_a_path)
    shutil.copyfile(local_b, target_b_path)
    
    sentences = [s.get("raw", "").strip() for s in item.get("sentences", []) if s.get("raw")]
    
    entry = {
        "index": i,
        "original_filename": fname,
        "image_t1_before": target_a_name,
        "image_t2_after": target_b_name,
        "human_change_captions": sentences,
        "primary_description": sentences[0] if sentences else "Surface change detected.",
        "dataset_split": split,
        "location": "Texas, USA (LEVIR-CC Authentic Satellite Acquisition)",
    }
    records.append(entry)
    print(f"  [Pair {i:02d}] Saved {target_a_name} & {target_b_name}")
    print(f"            Caption: \"{entry['primary_description']}\"")

with open(OUT / "questions_answers.json", "w", encoding="utf-8") as f:
    json.dump(records, f, indent=2, ensure_ascii=False)

print(f"\n================================================================================")
print(f"SUCCESS: Saved {len(records)} real bi-temporal pairs with human captions -> {OUT.resolve()}/")
print(f"Files available in: {IMG_DIR.resolve()}/")
print(f"Captions metadata: {OUT.resolve() / 'questions_answers.json'}")
print(f"================================================================================")
