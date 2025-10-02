import os
import pandas as pd
from PIL import Image, ExifTags
from google.cloud import vision

# === Settings ===
PARTICIPANTS_DIR = "participants"
OUT_DIR = "outputs"
THRESHOLD = 0.87

# --- Vision API ---
def get_vision_client():
    return vision.ImageAnnotatorClient()

def detect_objects(image_path, client):
    with open(image_path, "rb") as f:
        content = f.read()
    image = vision.Image(content=content)
    resp = client.object_localization(image=image)
    return [(obj.name, obj.score) for obj in resp.localized_object_annotations]

# --- EXIF date & GPS ---
EXIF_TAGS = {v: k for k, v in ExifTags.TAGS.items()}
GPSTAGS = {v: k for k, v in ExifTags.GPSTAGS.items()}

def exif_data(path):
    dt, lat, lng = None, None, None
    try:
        with Image.open(path) as img:
            exif = img._getexif()
            if exif:
                if 36867 in exif:  # DateTimeOriginal
                    dt = exif[36867].replace(":", "-", 2)
                gps = exif.get(34853)
                if gps:
                    gps = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps.items()}
                    if "GPSLatitude" in gps and "GPSLongitude" in gps:
                        def to_deg(val):
                            d, m, s = [float(a)/float(b) for a, b in val]
                            return d + (m/60) + (s/3600)
                        lat = to_deg(gps["GPSLatitude"])
                        if gps.get("GPSLatitudeRef") in ["S", "s"]: lat = -lat
                        lng = to_deg(gps["GPSLongitude"])
                        if gps.get("GPSLongitudeRef") in ["W", "w"]: lng = -lng
    except:
        pass
    return dt, lat, lng

# --- Metadata file ---
def read_metadata(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    df.columns = [c.lower().strip() for c in df.columns]
    return df

# --- Process one participant ---
def process_participant(pid, client):
    img_dir = os.path.join(PARTICIPANTS_DIR, pid, "images")
    meta_path = os.path.join(PARTICIPANTS_DIR, pid, "metadata.csv")
    if not os.path.isdir(img_dir):
        print(f"⚠️ {pid}: no images folder")
        return pd.DataFrame()

    meta = read_metadata(meta_path)
    rows = []

    for fname in sorted(os.listdir(img_dir)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        path = os.path.join(img_dir, fname)
        exif_dt, exif_lat, exif_lng = exif_data(path)
        detections = detect_objects(path, client)
        kept = [(l, s) for l, s in detections if s >= THRESHOLD]

        meta_row = meta.loc[meta["image"].str.lower() == fname.lower()] if not meta.empty else pd.DataFrame()
        activity = meta_row["activity"].iloc[0] if not meta_row.empty else None
        mood_v = meta_row["mood_valence"].iloc[0] if not meta_row.empty else None
        mood_e = meta_row["mood_energy"].iloc[0] if not meta_row.empty else None
        created = meta_row["created_at"].iloc[0] if not meta_row.empty else exif_dt
        lat = meta_row["location_lat"].iloc[0] if not meta_row.empty else exif_lat
        lng = meta_row["location_lng"].iloc[0] if not meta_row.empty else exif_lng

        if kept:
            for label, score in kept:
                rows.append([pid, fname, created, lat, lng, activity, mood_v, mood_e, label, round(score, 3)])
        else:
            rows.append([pid, fname, created, lat, lng, activity, mood_v, mood_e, None, None])

        print(f"{pid} – {fname}: {len(kept)} labels")

    df = pd.DataFrame(rows, columns=[
        "participant_id","image","created_at","lat","lng","activity","mood_valence","mood_energy","label","score"
    ])
    out_p = os.path.join(OUT_DIR, f"{pid}_detections.csv")
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(out_p, index=False)
    print(f"✅ Saved {out_p}")
    return df

# --- Main ---
def main():
    client = get_vision_client()
    parts = [p for p in os.listdir(PARTICIPANTS_DIR) if os.path.isdir(os.path.join(PARTICIPANTS_DIR,p))]
    all_df = []
    for pid in parts:
        dfp = process_participant(pid, client)
        if not dfp.empty:
            all_df.append(dfp)
    if all_df:
        master = pd.concat(all_df)
        master.to_csv(os.path.join(OUT_DIR, "master_detections.csv"), index=False)
        print("📦 Master detections saved")

if __name__ == "__main__":
    main()
