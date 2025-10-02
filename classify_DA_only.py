import os
import re
import pandas as pd
from collections import defaultdict
from vertexai.preview.generative_models import GenerativeModel
from tqdm import tqdm

INPUT_DIR = "outputs"      # where your *_detections.csv files are
OUT_DIR = "outputs_DA"     # where DA classification will be saved
THRESHOLD = 0.87

def clean_label(label):
    return re.sub(r"[^\w\s-]", "", str(label)).strip().lower()

DA_PROMPT = """
I have a list of object detection labels extracted from Clarifai outputs across multiple image datasets.

Your task is to classify only those labels that refer to **physically visible, concrete objects or entities** that could clearly be seen in a photo — such as a person, bicycle, tree, spoon, mountain, or keyboard.

🛑 EXCLUDE any labels that:
- Refer to **moods, emotions, feelings** (e.g. joy, safety, loneliness, confidence)
- Refer to **concepts, ideas, genres or themes** (e.g. creativity, freedom, punk, indie, minimalism)
- Are **descriptive words or adjectives** (e.g. simple, beautiful, elegant, symmetrical)
- Refer to **styles, aesthetics or subcultures** (e.g. vaporwave, grunge, brutalist, steampunk)
- Refer to **verbs, actions or events** (e.g. running, singing, setting up, wedding)
- Refer to **identities or symbolic categories** (e.g. feminist, soldier, teacher, scientist, influencer)
- Refer to **clothing, fashion items or accessories** (e.g. fedora, hoodie, boots, glasses) — clothing does not count as an object; if a person is present, assume they are clothed
- Refer to **brands, media, art styles, or cultural tags** (e.g. Coca-Cola, Disney, Bauhaus, Catalan)
- Are **scene descriptions or compositional terms** (e.g. background, close-up, studio, landscape)
- Refer to **materials or textures** (e.g. plastic, wood, shiny, reflective)
- Refer to **symbols or scientific concepts** (e.g. electricity, pattern, logo, geometry)

✅ Only include labels that are clearly and literally **objects**, **entities**, or **anatomical parts** that can be visually confirmed in an image. If there is doubt, **leave it out**.

You must only use the following 10 valid physical categories:

1.  **Humans** – visible people or human body parts (e.g. face, hand, torso)
2.  **Animals & Non-Human Organisms** – mammals, birds, insects, microbes, etc.
3.  **Plants & Botanical Elements** – trees, flowers, leaves, roots, etc.
4.  **Natural Landscapes & Phenomena** – sky, sunset, sand, mountain, wave
5.  **Built Structures & Indoor/Urban Spaces** – buildings, roads, windows, walls
6.  **Vehicles & Transportation** – cars, planes, bicycles, boats, etc.
7.  **Food, Beverages & Tableware** – fruit, pizza, drinks, plate, cup
8.  **Manual Tools & Functional Objects** – scissors, broom, chair, hammer
9.  **Technology & Digital Media** – phones, laptops, screens, electronics
10. **Art, Sports & Recreational Objects** – books, instruments, toys, gym equipment

❌ Do NOT make up new categories.
❌ Do NOT try to "guess" the meaning of symbolic or abstract labels.
❌ If the label is ambiguous, skip it entirely.

Return your output in this strict format (one per line):

Classify the following labels:
[label] -> Category
"""

def ask_gemini(labels):
    model = GenerativeModel("gemini-2.5-pro")
    text = DA_PROMPT + "\n\nClassify the following:\n" + "\n".join(labels)
    resp = model.generate_content(text)
    mapping = {}
    for line in resp.text.strip().splitlines():
        if "->" in line:
            parts = line.split("->")
            if len(parts) == 2:
                label, category = parts
                mapping[clean_label(label)] = category.strip()
    return mapping

def classify_file(path):
    df = pd.read_csv(path)
    df = df[df["score"] >= THRESHOLD]
    labels = sorted({clean_label(l) for l in df["label"].dropna()})

    print(f"🔹 {os.path.basename(path)} — {len(labels)} unique labels")

    da_map = ask_gemini(labels)
    df["da_category"] = df["label"].apply(lambda x: da_map.get(clean_label(x), ""))

    return df

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    combined = []

    for file in tqdm(os.listdir(INPUT_DIR), desc="DA classifying"):
        if not file.endswith("_detections.csv"):
            continue
        pid = file.replace("_detections.csv", "")
        df = classify_file(os.path.join(INPUT_DIR, file))
        out_path = os.path.join(OUT_DIR, f"{pid}_DA.csv")
        df.to_csv(out_path, index=False)
        print(f"✅ Saved {out_path}")
        combined.append(df)

    if combined:
        master = pd.concat(combined, ignore_index=True)
        master.to_csv(os.path.join(OUT_DIR, "master_DA.csv"), index=False)
        print("📦 Master DA file saved")

if __name__ == "__main__":
    main()
