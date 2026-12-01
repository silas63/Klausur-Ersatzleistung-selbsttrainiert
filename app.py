import hashlib
import html
import re

import h5py
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2


# ============================================================
# PLANTSCAN - KONFIGURATION
# ============================================================

MODEL_PATH = "keras_model.h5"
LABELS_PATH = "labels.txt"
IMG_SIZE = (224, 224)

DEFAULT_CLASSES = [
    "Raps",
    "Rose",
    "Zweiblättriges Schattenblümchen",
    "Geflecktes Lungenkraut",
    "Unbekannt",
]

st.set_page_config(
    page_title="PlantScan | Dein Pflanzenhelfer",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULTS = {
    "view": None,
    "plant_results": None,
    "image_hash": None,
    "analysis_error": None,
    "weight_warning": None,
}

for key, value in DEFAULTS.items():
  if key not in st.session_state:
    st.session_state[key] = value


# ============================================================
# DESIGN & CSS
# ============================================================

st.markdown(
    """
<style>
    [data-testid="stSidebar"],
    [data-testid="collapsedControl"] {
        display: none !important;
    }

    .stApp {
        background: 
            radial-gradient(circle at center, rgba(235, 245, 230, 0.95) 30%, rgba(200, 225, 195, 0.8) 70%, rgba(160, 200, 150, 0.6) 100%),
            url('https://images.unsplash.com/photo-1518531933037-91b2f5f229cc?q=80&w=1600&auto=format&fit=crop') center center / cover no-repeat fixed;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 900px;
        padding-top: 2.5rem;
        padding-bottom: 4rem;
    }

    .top-header-row {
        display: flex;
        align-items: center;
        gap: 16px;
        margin-bottom: 4px;
    }

    .logo-svg {
        width: 54px;
        height: 54px;
        flex-shrink: 0;
    }

    .main-title {
        color: #163b22;
        font-size: 48px;
        font-weight: 800;
        letter-spacing: -1.5px;
        margin: 0;
        line-height: 1;
    }

    .subtitle {
        color: #3d5a42;
        font-size: 16px;
        margin-bottom: 24px;
        margin-top: 4px;
        font-weight: 500;
    }

    .hero {
        background: 
            linear-gradient(90deg, rgba(15, 48, 22, 0.95) 0%, rgba(20, 58, 28, 0.82) 55%, rgba(20, 58, 28, 0.3) 100%),
            url('https://images.unsplash.com/photo-1542273917363-3b1817f69a2d?q=80&w=1200&auto=format&fit=crop');
        background-size: cover;
        background-position: center;
        padding: 38px 42px;
        border-radius: 22px;
        color: white;
        margin: 10px 0 26px 0;
        box-shadow: 0 12px 32px rgba(20, 55, 30, 0.16);
    }

    .hero h2 {
        color: white !important;
        font-size: 27px;
        margin-top: 0;
        margin-bottom: 10px;
        font-weight: 700;
    }

    .hero p {
        color: #e6f2e8;
        font-size: 15px;
        line-height: 1.55;
        margin: 0;
        max-width: 480px;
    }

    .card-container {
        background: rgba(250, 252, 247, 0.94);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.9);
        border-radius: 22px;
        padding: 28px 32px;
        margin-bottom: 24px;
        box-shadow: 0 8px 28px rgba(25, 65, 35, 0.08);
    }

    .card-header {
        display: flex;
        align-items: center;
        gap: 14px;
        margin-bottom: 6px;
    }

    .card-icon-box {
        background: #e4ede0;
        width: 44px;
        height: 44px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 20px;
        color: #163b22;
    }

    .card-title {
        color: #163b22;
        font-size: 21px;
        font-weight: 700;
        margin: 0;
    }

    .card-desc {
        color: #4f6652;
        font-size: 15px;
        margin-bottom: 18px;
        margin-left: 58px;
    }

    .step-row {
        display: flex;
        align-items: center;
        gap: 14px;
        margin: 12px 0;
        color: #243f28;
        font-size: 15px;
        font-weight: 500;
    }

    .step-badge {
        background-color: #266b38;
        color: white;
        width: 24px;
        height: 24px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 13px;
        font-weight: 700;
        flex-shrink: 0;
    }

    div[data-testid="stFileUploader"] {
        background: rgba(243, 247, 239, 0.8);
        border: 1.5px dashed #9eb59a;
        border-radius: 16px;
        padding: 12px;
    }
    div[data-testid="stFileUploader"] section {
        padding: 14px;
    }

    .section-heading {
        color: #163b22;
        font-size: 24px;
        font-weight: 800;
        margin: 25px 0 15px 0;
    }

    .result-name {
        color: #163b22;
        font-size: 26px;
        font-weight: 800;
        margin-bottom: 6px;
    }

    .muted {
        color: #657a68;
        font-size: 13px;
    }

    .info-block-title {
        color: #163b22;
        font-size: 17px;
        font-weight: 700;
        margin: 16px 0 6px 0;
    }

    .info-block-text {
        color: #243f28;
        font-size: 15px;
        line-height: 1.6;
        white-space: pre-line;
    }

    .tox-badge-safe {
        display: inline-block;
        background: #dcfce7;
        color: #166534;
        border: 1px solid #86efac;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .tox-badge-warn {
        display: inline-block;
        background: #fef3c7;
        color: #92400e;
        border: 1px solid #fcd34d;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .stProgress > div > div > div > div {
        background-color: #266b38;
    }

    div.stButton > button {
        background: #266b38;
        color: white;
        border: none;
        border-radius: 12px;
        min-height: 46px;
        font-weight: 700;
        transition: all 0.2s ease;
    }

    div.stButton > button:hover {
        background: #163b22;
        color: white;
        transform: translateY(-2px);
        box-shadow: 0 6px 15px rgba(22, 59, 34, 0.2);
    }

    div[data-testid="stMetric"] {
        background: rgba(250, 252, 247, 0.94);
        border: 1px solid #dcebd8;
        border-radius: 14px;
        padding: 14px;
    }

    hr {
        border-color: #d2e0ce;
    }

    footer {
        visibility: hidden;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# EIGENES MODELL LADEN (TEACHABLE MACHINE KOMPATIBEL)
# ============================================================


def _collect_h5_datasets(obj, prefix="", out=None):
  if out is None:
    out = []
  if isinstance(obj, h5py.Dataset):
    out.append((prefix, obj[()]))
  elif isinstance(obj, h5py.Group):
    for key in obj.keys():
      new_prefix = f"{prefix}/{key}" if prefix else key
      _collect_h5_datasets(obj[key], new_prefix, out)
  return out


def get_num_classes_from_h5(model_path: str) -> int:
  try:
    with h5py.File(model_path, "r") as f:
      datasets = _collect_h5_datasets(f.get("model_weights", f))
      for _, arr in reversed(datasets):
        if arr.ndim == 2 and arr.shape[0] == 100 and 2 <= arr.shape[1] <= 100:
          return int(arr.shape[1])
      for _, arr in reversed(datasets):
        if arr.ndim == 2 and 2 <= arr.shape[1] <= 100:
          return int(arr.shape[1])
  except Exception:
    pass
  return len(DEFAULT_CLASSES)


def _find_matching_bias(
    biases_1d: list[tuple[str, np.ndarray]],
    kernel_name: str,
    units: int,
    dtype,
) -> np.ndarray:
  parent_path = kernel_name.rsplit("/", 1)[0] if "/" in kernel_name else ""
  if parent_path:
    for b_name, b_arr in biases_1d:
      if b_arr.shape == (units,) and b_name.startswith(parent_path):
        return b_arr.astype(dtype)
  matched = next(
      (b_arr for _, b_arr in reversed(biases_1d) if b_arr.shape == (units,)),
      None,
  )
  if matched is not None:
    return matched.astype(dtype)
  return np.zeros((units,), dtype=dtype)


def _apply_dense_weights(
    layer: tf.keras.layers.Dense,
    kernel: np.ndarray,
    bias: np.ndarray,
) -> None:
  if layer.use_bias:
    layer.set_weights([kernel, bias])
  else:
    layer.set_weights([kernel])


def _assign_weights_from_h5(model: tf.keras.Model, model_path: str) -> str | None:
  try:
    model.load_weights(model_path, by_name=True, skip_mismatch=True)
  except Exception:
    pass

  loaded_dense1 = False
  loaded_dense2 = False

  try:
    with h5py.File(model_path, "r") as f:
      datasets = _collect_h5_datasets(f.get("model_weights", f))

      kernels_2d = [(name, arr) for name, arr in datasets if arr.ndim == 2]
      biases_1d = [(name, arr) for name, arr in datasets if arr.ndim == 1]

      d1_layer = model.get_layer("dense_Dense1")
      d1_out = int(d1_layer.units)
      d1_match = next(
          (
              (name, arr)
              for name, arr in reversed(kernels_2d)
              if arr.shape == (1280, d1_out)
          ),
          None,
      )
      if d1_match is None:
        d1_match = next(
            (arr for arr in reversed(kernels_2d) if arr[1].shape[1] == d1_out),
            None,
        )
      if d1_match is not None:
        d1_name, d1_k = d1_match
        d1_b = _find_matching_bias(biases_1d, d1_name, d1_out, d1_k.dtype)
        _apply_dense_weights(d1_layer, d1_k, d1_b)
        loaded_dense1 = True

      d2_layer = model.get_layer("dense_Dense2")
      d2_out = int(d2_layer.units)
      d2_match = next(
          (
              (name, arr)
              for name, arr in reversed(kernels_2d)
              if arr.shape == (d1_out, d2_out)
          ),
          None,
      )
      if d2_match is None:
        d2_match = next(
            (
                (name, arr)
                for name, arr in reversed(kernels_2d)
                if arr.shape[1] == d2_out
            ),
            None,
        )
      if d2_match is not None:
        d2_name, d2_k = d2_match
        d2_b = _find_matching_bias(biases_1d, d2_name, d2_out, d2_k.dtype)
        _apply_dense_weights(d2_layer, d2_k, d2_b)
        loaded_dense2 = True

  except Exception as exc:
    return f"Hinweis beim Zuordnen der H5-Gewichte: {exc}"

  if not (loaded_dense1 and loaded_dense2):
    return (
        "Hinweis: Nicht alle Top-Schichtgewichte konnten eindeutig zugeordnet "
        f"werden (Dense1={loaded_dense1}, Dense2={loaded_dense2})."
    )
  return None


@st.cache_resource(show_spinner=False)
def load_model():
  num_classes = get_num_classes_from_h5(MODEL_PATH)
  base_model = MobileNetV2(
      input_shape=(224, 224, 3), include_top=False, weights="imagenet"
  )
  base_model.trainable = False

  inputs = layers.Input(shape=(224, 224, 3))
  x = base_model(inputs, training=False)
  x = layers.GlobalAveragePooling2D()(x)
  x = layers.Dense(100, activation="relu", name="dense_Dense1")(x)
  outputs = layers.Dense(num_classes, activation="softmax", name="dense_Dense2")(
      x
  )

  model = models.Model(inputs=inputs, outputs=outputs)
  warning_msg = _assign_weights_from_h5(model, MODEL_PATH)
  return model, warning_msg


@st.cache_data(show_spinner=False)
def load_labels(labels_path: str, num_classes: int) -> list[str]:
  try:
    with open(labels_path, "r", encoding="utf-8") as f:
      lines = [line.strip() for line in f if line.strip()]
    cleaned = [
        line.split(" ", 1)[1]
        if (len(line.split(" ", 1)) == 2 and line.split(" ", 1)[0].isdigit())
        else line
        for line in lines
    ]
    if len(cleaned) == num_classes:
      return cleaned
  except FileNotFoundError:
    pass
  if num_classes == len(DEFAULT_CLASSES):
    return DEFAULT_CLASSES
  return [f"Klasse {i}" for i in range(num_classes)]


# ============================================================
# PFLANZEN- & GIFTIGKEITS-DATENBANK FÜR DEIN MODELL
# ============================================================

PLANT_INFO = {
    "raps": {
        "name": "Raps (Brassica napus)",
        "description": (
            "Der Raps ist eine weit verbreitete Kultur- und Ölpflanze aus der Familie der "
            "Kreuzblütler. Er fällt im Frühjahr durch seine leuchtend gelben Blütenstände und "
            "seine blaugrünen, leicht wachsartig bereiften Blätter auf."
        ),
        "care": (
            "• Standort: Vollsonnig und offen.\n"
            "• Boden & Gießen: Nährstoffreicher, tiefgründiger und gleichmäßig frischer Boden.\n"
            "• Hinweis: Wird überwiegend landwirtschaftlich zur Öl- und Futtergewinnung kultiviert."
        ),
    },
    "rose": {
        "name": "Rose (Rosa)",
        "description": (
            "Rosen gehören zu den bekanntesten Zier- und Wildgehölzen mit meist bedornten Trieben, "
            "ungepaart gefiederten Blättern und oft intensiv duftenden Blüten in vielfältigen Farben."
        ),
        "care": (
            "• Standort: Sonnig und luftig, damit die Blätter nach Regen schnell abtrocknen.\n"
            "• Gießen: Tiefgründig direkt an den Wurzelbereich wässern, Staunässe vermeiden.\n"
            "• Schnitt: Im Frühjahr (zur Forsythienblüte) kräftig zurückschneiden und organisch düngen."
        ),
    },
    "zweiblättriges schattenblümchen": {
        "name": "Zweiblättriges Schattenblümchen (Maianthemum bifolium)",
        "description": (
            "Eine zarte, ausdauernde Waldpflanze aus der Familie der Spargelgewächse. Charakteristisch "
            "sind die meist zwei wechselständigen, herzförmigen Blätter und die kleinen, weißlichen, "
            "duftenden Blüten in endständigen Trauben im Mai und Juni."
        ),
        "care": (
            "• Standort: Schattig bis halbschattig (typischer Wald- und Schattenbeet-Bewohner).\n"
            "• Boden & Gießen: Lockerer, humoser, mäßig saurer und gleichmäßig frischer Boden.\n"
            "• Pflege: Pflegeleichter Bodendecker für naturnahe Schattenbereiche."
        ),
    },
    "geflecktes lungenkraut": {
        "name": "Geflecktes Lungenkraut (Pulmonaria officinalis)",
        "description": (
            "Eine mehrjährige heimische Waldpflanze aus der Familie der Raublattgewächse. Typisch "
            "sind die weißlich gefleckten, rauen Blätter sowie die Blüten, die während der Blütezeit "
            "ihre Farbe von Rosa zu Blauviolett wechseln."
        ),
        "care": (
            "• Standort: Halbschattig bis schattig unter Gehölzen oder im Naturgarten.\n"
            "• Boden & Gießen: Humoser, frischer bis leicht feuchter Boden; verträgt keine längere Trockenheit.\n"
            "• Pflege: Sehr winterhart und ein wertvoller früher Nektarlieferant für Hummeln und Bienen."
        ),
    },
    "unbekannt": {
        "name": "Unbekannt / Keine eindeutige Zuordnung",
        "description": (
            "Das hochgeladene Bild konnte keiner der vier trainierten Pflanzenarten (Raps, Rose, "
            "Zweiblättriges Schattenblümchen, Geflecktes Lungenkraut) sicher zugeordnet werden oder "
            "zeigt ein Motiv außerhalb dieser Klassen."
        ),
        "care": (
            "• Tipp 1: Fotografiere die Pflanze bei gutem Tageslicht möglichst scharf und nah.\n"
            "• Tipp 2: Achte darauf, dass Blätter und Blüten gut sichtbar im Bildzentrum liegen."
        ),
    },
}

TOXICITY_INFO = {
    "raps": {
        "toxic": False,
        "badge": "In der Regel unbedenklich",
        "details": "Kulturraps (00-Raps) ist für Menschen unbedenklich; nur rohe, ungekochte Grünmasse kann bei Tieren in großen Mengen zu Blähungen oder Reizungen führen.",
        "audience": "Menschen & Haustiere (bei üblichem Kontakt unkritisch)",
    },
    "rose": {
        "toxic": False,
        "badge": "Ungiftig",
        "details": "Echte Rosen sind für Menschen, Hunde und Katzen ungiftig. Lediglich die Stacheln können zu kleinen Hautverletzungen führen.",
        "audience": "Keine Giftwirkung bekannt",
    },
    "zweiblättriges schattenblümchen": {
        "toxic": True,
        "badge": "Leicht giftig",
        "details": "Enthält Saponine (insbesondere in den roten Beeren und unterirdischen Teilen). Beim Verzehr können Übelkeit, Erbrechen und Durchfall auftreten.",
        "audience": "Kinder und Haustiere",
    },
    "geflecktes lungenkraut": {
        "toxic": True,
        "badge": "Schwach giftig / Vorsicht beim Verzehr",
        "details": "Enthält in geringen Mengen leberschädliche Pyrrolizidinalkaloide sowie Gerbstoffe und Saponine. Vom unkontrollierten Verzehr wird abgeraten.",
        "audience": "Menschen und Haustiere",
    },
    "unbekannt": {
        "toxic": True,
        "badge": "Vorsicht bei unbekannten Pflanzen",
        "details": "Da die Pflanze nicht eindeutig bestimmt wurde, sollte sie sicherheitshalber nicht verzehrt und von Kindern sowie Haustieren ferngehalten werden.",
        "audience": "Menschen und Haustiere",
    },
}


# ============================================================
# HILFSFUNKTIONEN
# ============================================================


def normalize_name(name: str) -> str:
  name = str(name).lower().strip()
  name = name.replace("_", " ").replace("-", " ")
  name = re.sub(r"[^a-z0-9äöüß ]", " ", name)
  name = re.sub(r"\s+", " ", name)
  return name.strip()


def get_plant_information(label: str) -> dict:
  norm = normalize_name(label)
  if norm in PLANT_INFO:
    return PLANT_INFO[norm]
  for key, val in PLANT_INFO.items():
    if key in norm or norm in key:
      return val
  return {
      "name": label,
      "description": f"Erkannte Klasse: {label}.",
      "care": "• Standort: Heller bis halbschattiger Platz.\n• Gießen: Mäßig und bedarfsgerecht wässern.",
  }


def get_toxicity_information(label: str) -> dict:
  norm = normalize_name(label)
  if norm in TOXICITY_INFO:
    return TOXICITY_INFO[norm]
  for key, val in TOXICITY_INFO.items():
    if key in norm or norm in key:
      return val
  return TOXICITY_INFO["unbekannt"]


def preprocess_image(image: Image.Image) -> np.ndarray:
  fixed_img = ImageOps.exif_transpose(image).convert("RGB")
  fitted_img = ImageOps.fit(
      fixed_img, IMG_SIZE, method=Image.Resampling.LANCZOS
  )
  img_array = np.asarray(fitted_img, dtype=np.float32)
  normalized = (img_array / 127.5) - 1.0
  return np.expand_dims(normalized, axis=0)


def analyze_image(image: Image.Image, model, labels: list[str]) -> list[dict]:
  input_tensor = preprocess_image(image)
  predictions = model.predict(input_tensor, verbose=0)[0]

  if not np.isclose(np.sum(predictions), 1.0, atol=1e-2):
    exp_preds = np.exp(predictions - np.max(predictions))
    predictions = exp_preds / np.sum(exp_preds)

  sorted_indices = np.argsort(predictions)[::-1]
  results = []
  for idx in sorted_indices:
    prob = float(predictions[idx])
    results.append({
        "label": labels[int(idx)],
        "confidence": prob * 100.0,
        "prob": prob,
    })
  return results


# ============================================================
# HEADER & HERO-BEREICH (EXAKT WIE IM ORIGINAL)
# ============================================================

st.markdown(
    """
<div class="top-header-row">
    <svg class="logo-svg" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
        <rect width="64" height="64" rx="18" fill="#163b22"/>
        <path d="M44 18C30 18 20 27 20 42C20 44.5 20.5 46.5 21 48C23 43 27.5 36.5 36 31.5C30 37.5 26 43 24.5 48C26.5 48.5 28.5 48.5 30.5 48.5C42 48.5 48 39 48 25V18H44Z" fill="#7bd389"/>
        <circle cx="22" cy="22" r="4" fill="#d8f3dc"/>
    </svg>
    <h1 class="main-title">PlantScan</h1>
</div>
<div class="subtitle">Dein digitaler Pflanzenhelfer – Erkennung, Pflege &amp; Giftigkeits-Check</div>

<div class="hero">
    <h2>Pflanzen in Sekunden bestimmen</h2>
    <p>Lade ein Foto hoch oder nutze deine Kamera. Unser trainiertes KI-Modell erkennt deine Pflanze und liefert dir sofort passende Pflegehinweise sowie Sicherheitstipps.</p>
</div>
""",
    unsafe_allow_html=True,
)


# ============================================================
# MODELL INITIALISIEREN
# ============================================================

try:
  model, weight_warning = load_model()
  st.session_state.weight_warning = weight_warning
  num_classes = int(model.output_shape[-1])
  labels = load_labels(LABELS_PATH, num_classes)
except Exception as e:
  st.error(f"Fehler beim Laden des Modells ({MODEL_PATH}): {e}")
  st.stop()


# ============================================================
# AUSWAHL-KARTE (UPLOAD / KAMERA) & ANLEITUNG
# ============================================================

st.markdown(
    """
<div class="card-container">
    <div class="card-header">
        <div class="card-icon-box">🌿</div>
        <h3 class="card-title">Pflanze scannen</h3>
    </div>
    <div class="card-desc">Wähle aus, wie du dein Pflanzenbild erfassen möchtest.</div>
    <div class="step-row"><div class="step-badge">1</div><div>Foto hochladen oder direkt mit der Kamera aufnehmen</div></div>
    <div class="step-row"><div class="step-badge">2</div><div>Automatische Analyse durch dein trainiertes Modell</div></div>
    <div class="step-row"><div class="step-badge">3</div><div>Steckbrief, Pflegetipps &amp; Giftigkeits-Check erhalten</div></div>
</div>
""",
    unsafe_allow_html=True,
)

btn_col1, btn_col2 = st.columns(2)
with btn_col1:
  if st.button("📁 Foto hochladen", use_container_width=True):
    st.session_state.view = "upload"
with btn_col2:
  if st.button("📷 Kamera öffnen", use_container_width=True):
    st.session_state.view = "camera"

selected_file = None
if st.session_state.view == "camera":
  selected_file = st.camera_input("Foto mit Kamera aufnehmen")
else:
  selected_file = st.file_uploader(
      "Pflanzenbild hier ablegen oder auswählen (JPG, PNG, WEBP)",
      type=["jpg", "jpeg", "png", "webp"],
  )


# ============================================================
# ANALYSE & ERGEBNIS-DARSTELLUNG
# ============================================================

if selected_file is not None:
  file_bytes = selected_file.getvalue()
  current_hash = hashlib.md5(file_bytes).hexdigest()
  selected_file.seek(0)
  image = Image.open(selected_file)

  if st.session_state.image_hash != current_hash:
    with st.spinner("Analysiere Pflanzenbild..."):
      try:
        st.session_state.plant_results = analyze_image(image, model, labels)
        st.session_state.image_hash = current_hash
        st.session_state.analysis_error = None
      except Exception as err:
        st.session_state.analysis_error = str(err)
        st.session_state.plant_results = None

  if st.session_state.analysis_error:
    st.error(f"Analyse fehlgeschlagen: {st.session_state.analysis_error}")
  elif st.session_state.plant_results:
    results = st.session_state.plant_results
    top_res = results[0]
    second_res = results[1] if len(results) > 1 else top_res

    plant_data = get_plant_information(top_res["label"])
    tox_data = get_toxicity_information(top_res["label"])

    st.markdown(
        '<div class="section-heading">Analyse-Ergebnis</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.weight_warning:
      st.warning(st.session_state.weight_warning)

    col_img, col_metrics = st.columns([1.05, 1.15], gap="large")
    with col_img:
      st.image(
          ImageOps.exif_transpose(image),
          caption="Analysiertes Bild",
          use_container_width=True,
      )

    with col_metrics:
      st.metric(
          label="Top-Erkennung",
          value=plant_data["name"],
          delta=f"{top_res['confidence']:.1f} % Sicherheit",
      )
      st.metric(
          label="Zweitwahrscheinlichste Klasse",
          value=second_res["label"],
          delta=f"{second_res['confidence']:.1f} %",
      )

    badge_cls = "tox-badge-warn" if tox_data["toxic"] else "tox-badge-safe"
    safe_name = html.escape(plant_data["name"])
    safe_desc = html.escape(plant_data["description"])
    safe_care = html.escape(plant_data["care"])
    safe_badge = html.escape(tox_data["badge"])
    safe_tox_details = html.escape(tox_data["details"])
    safe_tox_aud = html.escape(tox_data["audience"])

    st.markdown(
        f"""
        <div class="card-container">
            <div class="result-name">{safe_name}</div>
            <div class="muted">Übereinstimmung: {top_res['confidence']:.2f} %</div>
            <hr/>
            <div class="info-block-title">🌱 Beschreibung</div>
            <div class="info-block-text">{safe_desc}</div>
            <div class="info-block-title">💧 Pflegehinweise</div>
            <div class="info-block-text">{safe_care}</div>
            <div class="info-block-title">⚠️ Giftigkeits-Check</div>
            <span class="{badge_cls}">{safe_badge}</span>
            <div class="info-block-text">{safe_tox_details}</div>
            <div class="muted" style="margin-top:6px;">Betroffene Gruppen: {safe_tox_aud}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-heading">Klassen-Verteilung</div>',
        unsafe_allow_html=True,
    )
    for item in results:
      st.markdown(f"**{item['label']}** — {item['confidence']:.2f} %")
      st.progress(min(max(item["prob"], 0.0), 1.0))
