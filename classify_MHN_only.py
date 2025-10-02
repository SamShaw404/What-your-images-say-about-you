import os
import re
import pandas as pd
from collections import defaultdict
from vertexai.preview.generative_models import GenerativeModel
from tqdm import tqdm

INPUT_DIR = "outputs"       # folder with *_detections.csv
OUT_DIR = "outputs_MHN"     # folder to save MHN classification
THRESHOLD = 0.87

def clean_label(label):
    return re.sub(r"[^\w\s-]", "", str(label)).strip().lower()

MHN_PROMPT = """
## Classification Framework: Maslow’s Hierarchy of Needs (6 Levels)

You will assign Maslow levels to a list of visual labels, based on whether the label refers to a **concrete, clearly visible object or action** that supports one or more core human needs.

Use the six levels of Maslow’s hierarchy as defined below. Many labels will belong to **no level** — that’s expected. Only assign a level if the connection is **direct, visible, and grounded in lived human experience**. Do **not** speculate or infer.

---

🔒 **Strict Classification Criteria**

- Only classify if there is **clear visual evidence** of the need being met.
- Do **not** classify based on metaphor, emotion, implication, or symbolic association.
- Do **not** include abstract or simulated representations (e.g., icons, emojis, screen-based depictions).
- Do **not** assign levels to general objects (e.g., “technology,” “phone”) unless they show concrete, real-world fulfilment of a need.
- If uncertain or weak, **do not classify**. It is better to leave a label blank than to misassign.

---

### Maslow’s Six Levels (Only use if clearly supported):

**Level 1: Physiological Needs**  
→ Survival and physical health: food, sleep, shelter, the human body  
→ e.g., food, bed, house, sleep, water, clothing, body

**Level 2: Safety Needs**  
→ Physical safety and protection from harm  
→ e.g., helmet, fence, medicine, police, fire extinguisher, seatbelt

**Level 3: Love and Belonging**  
→ Genuine visible social connection: family, intimacy, teams, touch  
→ e.g., hug, couple, group, wedding, friends, family, people holding hands

**Level 4: Esteem Needs**  
→ Achievement, competence, recognition, performance  
→ e.g., graduation, award, desk, book, office, formal clothing, certificate

**Level 5: Self-Actualization**  
→ Creativity, learning, solitude, nature, exploration  
→ e.g., mountain, forest, hiking, painting, music, sunset, reading, travel

**Level 6: Self-Transcendence**  
→ Connection to something larger than the self: awe, spirituality, service, ecological unity, the sacred  
→ e.g., stars, temple, ritual, meditation, animals in nature, hands lifted, volunteering, sky, cosmos

---

### Output Format

Return only clearly supported classifications. Many labels will have **no match**, and should be left unclassified.

Use this format:

label -> 1, 2, 3     ← Use numbers only if clearly supported  
label ->             ← Leave blank if not confidently classifiable


"""

def ask_gemini(labels):
    model = GenerativeModel("gemini-2.5-pro")
    text = MHN_PROMPT + "\n\nClassify the following:\n" + "\n".join(labels)
    resp = model.generate_content(text)
    mapping = defaultdict(list)
    for line in resp.text.strip().splitlines():
        if "->" in line:
            left, right = line.split("->", 1)
            lvls = [x.strip() for x in right.split(",") if x.strip().isdigit()]
            for lvl in lvls:
                mapping[clean_label(left)].append(f"level_{lvl}")
    return mapping

def classify_file(path):
    df = pd.read_csv(path)
    df = df[df["score"] >= THRESHOLD]
    labels = sorted({clean_label(l) for l in df["label"].dropna()})

    print(f"🔹 {os.path.basename(path)} — {len(labels)} unique labels")
    mhn_map = ask_gemini(labels)

    # add empty columns for levels
    for i in range(1, 7):
        df[f"level_{i}"] = ""

    for idx, row in df.iterrows():
        lbl = clean_label(row["label"])
        if lbl in mhn_map:
            for level in mhn_map[lbl]:
                current = df.at[idx, level]
                vals = set(current.split(", ")) if current else set()
                vals.add(row["label"])
                df.at[idx, level] = ", ".join(sorted(vals))

    return df

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    combined = []

    for file in tqdm(os.listdir(INPUT_DIR), desc="MHN classifying"):
        if not file.endswith("_detections.csv"):
            continue
        pid = file.replace("_detections.csv", "")
        df = classify_file(os.path.join(INPUT_DIR, file))
        out_path = os.path.join(OUT_DIR, f"{pid}_MHN.csv")
        df.to_csv(out_path, index=False)
        print(f"✅ Saved {out_path}")
        combined.append(df)

    if combined:
        master = pd.concat(combined, ignore_index=True)
        master.to_csv(os.path.join(OUT_DIR, "master_MHN.csv"), index=False)
        print("📦 Master MHN file saved")

if __name__ == "__main__":
    main()
