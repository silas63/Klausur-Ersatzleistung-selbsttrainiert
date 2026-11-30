import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf
from tensorflow.keras.layers import DepthwiseConv2D as BaseDepthwiseConv2D

st.set_page_config(page_title="Modell-Analyse", layout="centered")
st.title("Bildklassifikation mit Teachable-Machine-Modell")

MODEL_PATH = "keras_model.h5"
LABELS_PATH = "labels.txt"
IMG_SIZE = (224, 224)


class DepthwiseConv2D(BaseDepthwiseConv2D):

  def __init__(self, **kwargs):
    kwargs.pop("groups", None)
    super().__init__(**kwargs)


@st.cache_resource
def load_classifier_model(model_path: str):
  return tf.keras.models.load_model(
      model_path,
      custom_objects={"DepthwiseConv2D": DepthwiseConv2D},
      compile=False,
  )


@st.cache_data
def load_labels(labels_path: str, num_classes: int) -> list[str]:
  try:
    with open(labels_path, "r", encoding="utf-8") as f:
      lines = [line.strip() for line in f if line.strip()]
    # Falls Teachable-Machine-Format "0 Klasse A" vorliegt, führende ID entfernen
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
  # Standard-Normalisierung für Teachable Machine (-1 bis 1)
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
    "Bild hochladen", type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
  image = Image.open(uploaded_file)
  st.image(image, caption="Hochgeladenes Bild", use_container_width=True)

  input_tensor = preprocess_image(image)
  predictions = model.predict(input_tensor, verbose=0)[0]

  # Falls Modell keine Softmax-Aktivierung am Ende hat, nachziehen
  if not np.isclose(np.sum(predictions), 1.0, atol=1e-2):
    exp_preds = np.exp(predictions - np.max(predictions))
    predictions = exp_preds / np.sum(exp_preds)

  top_idx = int(np.argmax(predictions))
  st.subheader(f"Ergebnis: {labels[top_idx]}")
  st.write(f"Wahrscheinlichkeit: **{predictions[top_idx] * 100:.2f} %**")

  st.markdown("### Alle Klassen")
  for idx in np.argsort(predictions)[::-1]:
    prob = float(predictions[idx])
    st.write(f"**{labels[idx]}** – {prob * 100:.2f} %")
    st.progress(min(max(prob, 0.0), 1.0))
