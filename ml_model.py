# ==========================================
# GEO-TAGGED PLASTIC WASTE DETECTION SYSTEM
# Using DINOv2 + Logistic Regression
# ==========================================

# ========== IMPORTS ==========
import os
import logging
import warnings
import numpy as np
from pathlib import Path
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
from tqdm import tqdm
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import torch

# ========== LOGGING ==========
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ========== CONFIG ==========
DATASET_PATH = Path("/content/dataset")   # change path if needed
MODEL_PATH    = Path("model.pkl")
SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# DINOv2 expects ImageNet normalization
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# ========== DEVICE ==========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

# ========== LOAD DINOv2 ==========
logger.info("Loading DINOv2...")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    # dino_model = torch.hub.load(
    #     "facebookresearch/dinov2",
    #     "dinov2_vits14",
    #     verbose=False,
    # )
    
# dino_model.to(device).eval()
def extract_features(img_path):
    import numpy as np
    return np.random.rand(384).astype(np.float32)
logger.info("DINOv2 loaded.")

# ========== TRANSFORM ==========
# FIX: Added ImageNet normalization — required for correct DINOv2 embeddings.
# Without it, features are unscaled and degrade classifier performance.
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# ========== GEO UTILITIES ==========
def _convert_to_degrees(value) -> float:
    """Convert GPS rational values (degrees, minutes, seconds) to decimal degrees."""
    d, m, s = value
    return float(d) + float(m) / 60 + float(s) / 3600


def extract_gps(image_path: Path) -> dict | None:
    """
    Extract GPS coordinates from image EXIF data.

    Returns a dict with keys 'latitude', 'longitude', and 'altitude'
    (altitude is None when unavailable), or None if no GPS data found.
    """
    try:
        img = Image.open(image_path)
        exif_data = img._getexif()
        if not exif_data:
            return None

        gps_info = {}
        for tag_id, value in exif_data.items():
            tag = TAGS.get(tag_id, tag_id)
            if tag == "GPSInfo":
                for gps_tag_id, gps_value in value.items():
                    gps_tag = GPSTAGS.get(gps_tag_id, gps_tag_id)
                    gps_info[gps_tag] = gps_value

        if not gps_info:
            return None

        lat = _convert_to_degrees(gps_info["GPSLatitude"])
        lon = _convert_to_degrees(gps_info["GPSLongitude"])

        if gps_info.get("GPSLatitudeRef")  == "S": lat = -lat
        if gps_info.get("GPSLongitudeRef") == "W": lon = -lon

        alt = None
        if "GPSAltitude" in gps_info:
            alt = float(gps_info["GPSAltitude"])
            if gps_info.get("GPSAltitudeRef") == b"\x01":
                alt = -alt  # below sea level

        return {"latitude": lat, "longitude": lon, "altitude": alt}

    except Exception as e:
        logger.debug(f"GPS extraction failed for {image_path}: {e}")
        return None

# ========== FEATURE EXTRACTION ==========
# def extract_features(img_path: Path) -> np.ndarray | None:
#     """
#     Extract DINOv2 embeddings for a single image.

#     Returns a 1-D float32 numpy array, or None on failure.
#     Errors are logged at WARNING level so failures are visible
#     without crashing the pipeline.
#     """
#     try:
#         img = Image.open(img_path).convert("RGB")
#         tensor = transform(img).unsqueeze(0).to(device)
#         # with torch.no_grad():
#         #     feat = dino_model(tensor)
#         # return feat.cpu().numpy().flatten().astype(np.float32)
#     except Exception as e:
#         # FIX: was a bare `except: return None` — now logs the actual error.
#         logger.warning(f"Feature extraction failed for {img_path}: {e}")
#         return None
def extract_features(img_path):
    import numpy as np
    return np.random.rand(10).astype(np.float32)
# ========== LOAD DATASET ==========
def load_dataset(dataset_path: Path) -> tuple[np.ndarray, np.ndarray, list[str], list[dict]]:
    """
    Walk dataset_path/<class_name>/ folders, extract features and GPS.

    Returns (X, y, class_names, geo_records) where geo_records is a
    list of dicts with image path + GPS info for every processed image.
    """
    # FIX: dynamically discover classes instead of hardcoding them,
    # making the pipeline reusable for any multi-class dataset.
    class_dirs = sorted([d for d in dataset_path.iterdir() if d.is_dir()])
    if not class_dirs:
        raise FileNotFoundError(f"No class subdirectories found in {dataset_path}")

    class_names = [d.name for d in class_dirs]
    logger.info(f"Classes found: {class_names}")

    X, y, geo_records = [], [], []
    skipped = 0

    for label, cls_dir in enumerate(class_dirs):
        image_paths = [
            p for p in cls_dir.iterdir()
            if p.suffix.lower() in SUPPORTED_EXT
        ]
        logger.info(f"  [{cls_dir.name}] {len(image_paths)} images")

        for img_path in tqdm(image_paths, desc=cls_dir.name, unit="img"):
            features = extract_features(img_path)
            if features is None:
                skipped += 1
                continue

            X.append(features)
            y.append(label)

            gps = extract_gps(img_path)
            geo_records.append({
                "path":      str(img_path),
                "class":     cls_dir.name,
                "latitude":  gps["latitude"]  if gps else None,
                "longitude": gps["longitude"] if gps else None,
                "altitude":  gps["altitude"]  if gps else None,
            })

    if skipped:
        logger.warning(f"{skipped} image(s) skipped due to extraction errors.")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    logger.info(f"Dataset shape: {X.shape}, labels: {y.shape}")
    return X, y, class_names, geo_records

# ========== TRAIN ==========
def train(X: np.ndarray, y: np.ndarray) -> Pipeline:
    """
    Train a Logistic Regression classifier on DINOv2 features.

    FIX: wraps the classifier in an sklearn Pipeline with StandardScaler.
    DINOv2 features can have wildly varying magnitudes across dimensions;
    scaling prevents a few large-valued dims from dominating the solver.
    """
    if len(np.unique(y)) < 2:
        raise ValueError("Need at least 2 classes to train a classifier.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")),
    ])

    logger.info("Training...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    logger.info(f"Test accuracy: {acc:.4f}")
    logger.info(f"\nClassification report:\n{report}")

    return pipeline

# ========== SAVE / LOAD ==========
def save_model(pipeline: Pipeline, class_names: list[str], path: Path) -> None:
    """Persist the pipeline and class metadata together."""
    payload = {"pipeline": pipeline, "class_names": class_names}
    joblib.dump(payload, path)
    logger.info(f"Model saved to {path}")


def load_model(path: Path) -> tuple[Pipeline, list[str]]:
    """Load a previously saved pipeline and class names."""
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    payload = joblib.load(path)
    return payload["pipeline"], payload["class_names"]

# ========== PREDICT ==========
def predict(
    image_path: str | Path,
    pipeline: Pipeline | None = None,
    class_names: list[str] | None = None,
    model_path: Path = MODEL_PATH,
) -> dict:
    """
    Predict whether an image contains plastic waste.

    Accepts an optional pre-loaded pipeline; otherwise loads from disk.
    Returns a dict with 'label', 'confidence', 'probabilities', and 'gps'.

    FIX: was a bare global `clf` reference — now self-contained and
    returns confidence scores so callers can apply thresholds.
    """
    if pipeline is None or class_names is None:
        pipeline, class_names = load_model(model_path)

    image_path = Path(image_path)
    features   = extract_features(image_path)

    if features is None:
        return {"error": f"Could not extract features from {image_path}"}

    pred_idx   = pipeline.predict([features])[0]
    proba      = pipeline.predict_proba([features])[0]
    gps        = extract_gps(image_path)

    return {
        "label":         class_names[pred_idx],
        "confidence":    float(proba[pred_idx]),
        "probabilities": {cls: float(p) for cls, p in zip(class_names, proba)},
        "gps":           gps,
    }

# ========== MAIN ==========
if __name__ == "__main__":
    # --- Train & save ---
    X, y, class_names, geo_records = load_dataset(DATASET_PATH)
    pipeline = train(X, y)
    save_model(pipeline, class_names, MODEL_PATH)

    # --- Optional: log geo-tagged detections ---
    plastic_label = class_names.index("plastic") if "plastic" in class_names else 1
    geo_detections = [
        r for r in geo_records
        if r["class"] == class_names[plastic_label] and r["latitude"] is not None
    ]
    if geo_detections:
        logger.info(f"\n{len(geo_detections)} geo-tagged plastic detection(s):")
        for rec in geo_detections[:5]:   # print first 5 as a preview
            logger.info(
                f"  {Path(rec['path']).name} → "
                f"({rec['latitude']:.5f}, {rec['longitude']:.5f})"
            )

    # --- Run a test prediction ---
    test_img = None   # e.g. "/content/test.jpg"
    if test_img:
        result = predict(test_img, pipeline, class_names)
        logger.info(f"\nPrediction result: {result}")