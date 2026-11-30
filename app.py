import h5py
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

MODEL_PATH = "keras_model.h5"
LABELS_PATH = "labels.txt"
IMG_SIZE = (224, 224)

DEFAULT_CLASSES = [
    "Raps",
    "Rose",
    "Geflecktes Lungenkraut",
    "Zweiblättriges Schattenblümchen",
    "Unbekannt",
]

PLANT_INFO = {
    "Raps": {
        "beschreibung": "Gelb blühende Kulturpflanze (Brassica napus) mit typischen vierzähligen Kreuzblüten und wechselständigen Blättern.",
        "pflege": "Bevorzugt nährstoffreiche, tiefgründige Böden und volle Sonne; im Garten meist als ein- bzw. zweijährige Kultur genutzt.",
        "giftigkeit": "In großen Mengen roh ungünstig (Glucosinolate/Erucasäure bei Wild-/Futterformen), im Alltag aber keine klassische Hochgiftpflanze; Samen sind als Rapsöl bekannt.",
    },
    "Rose": {
        "beschreibung": "Verholzende Zier- und Wildpflanze (Rosa) mit meist bedornten Trieben, gefiederten Blättern und vielschichtigen Blüten.",
        "pflege": "Sonniger bis halbschattiger Standort, humoser und durchlässiger Boden, regelmäßiges Gießen bei Trockenheit sowie Rückschnitt im Frühjahr.",
        "giftigkeit": "Für Menschen und Haustiere weitgehend ungiftig; Stacheln können jedoch mechanische Verletzungen verursachen und Hagebuttenkerne bei Tieren Reizungen auslösen.",
    },
    "Geflecktes Lungenkraut": {
        "beschreibung": "Frühlingsblüher (Pulmonaria officinalis) mit weißlich gefleckten Grundblättern und Blüten, die von Rosa zu Blau wechseln.",
        "pflege": "Halbschattiger bis schattiger Standort mit gleichmäßig frischem, humosem Waldboden; breitet sich bodendeckend aus.",
        "giftigkeit": "Enthält Pyrrolizidinalkaloide in geringen Mengen – daher nicht zum unkontrollierten Verzehr oder als Eigenmedikation geeignet.",
    },
    "Zweiblättriges Schattenblümchen": {
        "beschreibung": "Zarte Waldpflanze (Maianthemum bifolium) mit meist zwei herzförmigen Blättern und weißen, duftenden Blütentrauben im Frühjahr.",
        "pflege": "Schattiger bis halbschattiger Standort auf humosem, frischem Boden; ideal für naturnahe Schattenbeete.",
        "giftigkeit": "Leicht giftig (besonders die roten Beeren und Pflanzenteile); bei Kindern und Haustieren kann Verzehr Magen-Darm-Beschwerden auslösen.",
    },
    "Unbekannt": {
        "beschreibung": "Das Bild passt keiner der vier trainierten Pflanzenarten zuverlässig genug oder zeigt ein unklare Motiv.",
        "pflege": "Keine Pflegeempfehlung möglich, da die Art nicht sicher bestimmt wurde.",
        "giftigkeit": "Vorsicht: Unbekannte Wild- oder Zierpflanzen niemals roh probieren oder an Tiere verfüttern.",
    },
}

st.set_page_config(
    page_title="PlantScan",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"] {
            display: none !important;
        }
        .stApp {
            background: linear-gradient(180deg, #eef8f1 0%, #f7fcf9 100%);
        }
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 760px;
        }
        .plant-hero {
            background: linear-gradient(135deg, #14532d 0%, #15803d 60%, #22c55e 100%);
            border-radius: 20px;
            padding: 1.6rem 1.8rem;
            color: #ffffff;
            margin-bottom: 1.4rem;
            box-shadow: 0 12px 28px rgba(20, 83, 45, 0.16);
        }
        .plant-hero h1 {
            margin: 0 0 0.3rem 0;
            font-size: 1.9rem;
            font-weight: 800;
            color: #ffffff;
        }
        .plant-hero p {
            margin: 0;
            font-size: 0.98rem;
            color: #dcfce7;
        }
        .result-box {
            background: #ffffff;
            border: 1px solid #bbf7d0;
            border-left: 6px solid #16a34a;
            border-radius: 16px;
            padding: 1.3rem 1.5rem;
            margin: 1rem 0 1.2rem 0;
            box-shadow: 0 6px 18px rgba(20, 83, 45, 0.06);
        }
        .result-tag {
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #15803d;
            margin-bottom: 0.25rem;
        }
        .result-name {
            font-size: 1.7rem;
            font-weight: 800;
            color: #052e16;
            margin: 0 0 0.25rem 0;
        }
        .result-prob {
            font-size: 1rem;
            font-weight: 600;
            color: #166534;
            margin: 0;
        }
        .info-card {
            background: #ffffff;
            border: 1px solid #dcfce7;
            border-radius: 14px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 3px 10px rgba(20, 83, 45, 0.04);
        }
        .info-card h4 {
            margin: 0 0 0.35rem 0;
            color: #14532d;
            font-size: 1rem;
        }
        .info-card p {
            margin: 0;
            color: #1f2937;
            font-size: 0.95rem;
            line-height: 1.5;
        }
        .stProgress > div > div > div > div {
            background-color: #16a34a;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="plant-hero">
        <h1>🌿 PlantScan</h1>
        <p>Pflanzenbild hochladen und Art, Pflege sowie Giftigkeit prüfen.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def get_num_classes_from_h5(model_path: str) -> int:
  try:
    with h5py.File(model_path, "r") as f:
      for name in f.get("model_weights", {}):
        if "Dense2" in name:
          grp = f["model_weights"][name]
          for k in grp.keys():
            sub = grp[k]
            if isinstance(sub, h5py.Dataset) and sub.ndim == 2:
              return int(sub.shape[1])
            if isinstance(sub, h5py.Group):
              for ds_name in sub.keys():
                ds = sub[ds_name]
                if isinstance(ds, h5py.Dataset) and ds.ndim == 2:
                  return int(ds.shape[1])
  except Exception:
    pass
  return len(DEFAULT_CLASSES)


def _assign_weights_from_h5(model: tf.keras.Model, model_path: str) -> None:
  model.load_weights(model_path, by_name=True, skip_mismatch=True)
  try:
    with h5py.File(model_path, "r") as f:
      mw = f.get("model_weights")
      if mw is None:
        return
      for target_name in ("dense_Dense1", "dense_Dense2"):
        target_layer = model.get_layer(target_name)
        for grp_name in mw.keys():
          if target_name in grp_name:
            grp = mw[grp_name]
            kernel, bias = None, None
            for sub_key in grp.keys():
              sub = grp[sub_key]
              if isinstance(sub, h5py.Group):
                for ds_name in sub.keys():
                  arr = sub[ds_name][()]
                  if arr.ndim == 2:
                    kernel = arr
                  elif arr.ndim == 1:
                    bias = arr
              elif isinstance(sub, h5py.Dataset):
                arr = sub[()]
                if arr.ndim == 2:
                  kernel = arr
                elif arr.ndim == 1:
                  bias = arr
            if kernel is not None and bias is not None:
              target_layer.set_weights([kernel, bias])
            elif kernel is not None:
              target_layer.set_weights([kernel])
  except Exception:
    pass


@st.cache_resource
def load_classifier_model(model_path: str):
  num_classes = get_num_classes_from_h5(model_path)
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
  _assign_weights_from_h5(model, model_path)
  return model


@st.cache_data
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


def preprocess_image(image: Image.Image) -> np.ndarray:
  rgb_image = image.convert("RGB").resize(IMG_SIZE)
  img_array = np.asarray(rgb_image, dtype=np.float32)
  normalized = (img_array / 127.5) - 1.0
  return np.expand_dims(normalized, axis=0)


try:
  model = load_classifier_model(MODEL_PATH)
  num_classes = int(model.output_shape[-1])
  labels = load_labels(LABELS_PATH, num_classes)
except Exception as e:
  st.error(f"Fehler beim Laden des Modells ({MODEL_PATH}): {e}")
  st.stop()

uploaded_file = st.file_uploader(
    "Pflanzenbild hochladen",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
  image = Image.open(uploaded_file)
  st.image(image, caption=uploaded_file.name, use_container_width=True)

  with st.spinner("Analysiere Pflanze..."):
    input_tensor = preprocess_image(image)
    predictions = model.predict(input_tensor, verbose=0)[0]

    if not np.isclose(np.sum(predictions), 1.0, atol=1e-2):
      exp_preds = np.exp(predictions - np.max(predictions))
      predictions = exp_preds / np.sum(exp_preds)

  sorted_indices = np.argsort(predictions)[::-1]
  top_idx = int(sorted_indices[0])
  top_label = labels[top_idx]
  top_prob = float(predictions[top_idx]) * 100.0

  st.markdown(
      f"""
      <div class="result-box">
          <div class="result-tag">Erkannte Pflanze</div>
          <div class="result-name">{top_label}</div>
          <div class="result-prob">Sicherheit: {top_prob:.2f} %</div>
      </div>
      """,
      unsafe_allow_html=True,
  )

  details = PLANT_INFO.get(top_label, PLANT_INFO["Unbekannt"])
  st.markdown(
      f"""
      <div class="info-card">
          <h4>🌱 Steckbrief</h4>
          <p>{details["beschreibung"]}</p>
      </div>
      <div class="info-card">
          <h4>💧 Pflege</h4>
          <p>{details["pflege"]}</p>
      </div>
      <div class="info-card">
          <h4>⚠️ Giftigkeit & Hinweis</h4>
          <p>{details["giftigkeit"]}</p>
      </div>
      """,
      unsafe_allow_html=True,
  )

  st.markdown("### Wahrscheinlichkeiten")
  for idx in sorted_indices:
    prob = float(predictions[idx])
    st.markdown(f"**{labels[idx]}** — {prob * 100:.2f} %")
    st.progress(min(max(prob, 0.0), 1.0))
