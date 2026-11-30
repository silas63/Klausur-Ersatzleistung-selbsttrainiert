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

st.set_page_config(
    page_title="KI-Bildklassifikation",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1120px;
        }
        .hero-box {
            background: linear-gradient(135deg, #111827 0%, #1f2937 60%, #0f766e 100%);
            padding: 1.6rem 2rem;
            border-radius: 16px;
            color: #ffffff;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.14);
        }
        .hero-box h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.9rem;
            font-weight: 700;
            color: #ffffff;
        }
        .hero-box p {
            margin: 0;
            font-size: 1rem;
            color: #d1fae5;
        }
        .result-card {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-left: 6px solid #0d9488;
            border-radius: 14px;
            padding: 1.3rem 1.5rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
            margin-bottom: 1rem;
        }
        .result-label {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #6b7280;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .result-class {
            font-size: 1.75rem;
            font-weight: 800;
            color: #111827;
            margin: 0 0 0.4rem 0;
        }
        .result-conf {
            font-size: 1.05rem;
            font-weight: 600;
            color: #0f766e;
        }
        .class-row {
            background: #f9fafb;
            border: 1px solid #eef2f6;
            border-radius: 10px;
            padding: 0.7rem 0.9rem;
            margin-bottom: 0.55rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-box">
        <h1>KI-Bildanalyse & Klassifikation</h1>
        <p>Lade ein Bild hoch, um es automatisch mit deinem trainierten Teachable-Machine-Modell auszuwerten.</p>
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
  return 5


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

with st.sidebar:
  st.header("Modell-Infos")
  st.metric("Anzahl Klassen", num_classes)
  st.metric("Eingabegröße", f"{IMG_SIZE[0]} × {IMG_SIZE[1]} px")
  st.markdown("**Erkannte Klassen:**")
  for lbl in labels:
    st.markdown(f"- {lbl}")
  st.divider()
  show_chart = st.toggle("Verteilungsdiagramm anzeigen", value=True)

col_left, col_right = st.columns([1.05, 1.15], gap="large")

with col_left:
  st.subheader("1. Bild auswählen")
  uploaded_file = st.file_uploader(
      "Datei hochladen (JPG, PNG, WEBP)",
      type=["jpg", "jpeg", "png", "webp"],
      label_visibility="collapsed",
  )

  if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(
        image,
        caption=f"Vorschau: {uploaded_file.name}",
        use_container_width=True,
    )
  else:
    st.info(
        "Wähle links oben ein Bild aus, um die Klassifikation zu starten."
    )

with col_right:
  st.subheader("2. Analyseergebnis")
  if uploaded_file is not None:
    with st.spinner("Analysiere Bild..."):
      input_tensor = preprocess_image(image)
      predictions = model.predict(input_tensor, verbose=0)[0]

      if not np.isclose(np.sum(predictions), 1.0, atol=1e-2):
        exp_preds = np.exp(predictions - np.max(predictions))
        predictions = exp_preds / np.sum(exp_preds)

    sorted_indices = np.argsort(predictions)[::-1]
    top_idx = int(sorted_indices[0])
    second_idx = int(sorted_indices[1]) if len(sorted_indices) > 1 else top_idx
    top_prob = float(predictions[top_idx]) * 100.0
    second_prob = float(predictions[second_idx]) * 100.0

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">Top-Vorhersage</div>
            <div class="result-class">{labels[top_idx]}</div>
            <div class="result-conf">Konfidenz: {top_prob:.2f} %</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2 = st.columns(2)
    m1.metric("Beste Klasse", f"{top_prob:.1f} %")
    m2.metric(
        "Zweite Klasse",
        labels[second_idx] if len(sorted_indices) > 1 else "-",
        delta=f"{second_prob:.1f} %",
    )

    st.markdown("#### Wahrscheinlichkeiten im Detail")
    for rank, idx in enumerate(sorted_indices, start=1):
      prob = float(predictions[idx])
      st.markdown(f"**{rank}. {labels[idx]}** — `{prob * 100:.2f} %`")
      st.progress(min(max(prob, 0.0), 1.0))

    if show_chart:
      st.markdown("#### Vergleich aller Klassen")
      chart_data = {
          labels[i]: round(float(predictions[i]) * 100.0, 2)
          for i in sorted_indices
      }
      st.bar_chart(chart_data, height=240)
  else:
    st.markdown(
        """
        <div class="result-card">
            <div class="result-label">Bereit</div>
            <div class="result-class">Kein Bild geladen</div>
            <div class="result-conf">Lade links ein Bild hoch, um Ergebnisse und Kennzahlen zu sehen.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
