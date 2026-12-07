
import hashlib
import html
import re

import h5py
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import tensorflow as tf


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
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }
    .stApp {
        background:
            radial-gradient(circle at center, rgba(235,245,230,.95) 30%,
            rgba(200,225,195,.8) 70%, rgba(160,200,150,.6) 100%),
            url('https://images.unsplash.com/photo-1518531933037-91b2f5f229cc?q=80&w=1600&auto=format&fit=crop')
            center center / cover no-repeat fixed;
    }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container {
        max-width: 900px;
        padding-top: 2.5rem;
        padding-bottom: 4rem;
    }
    .top-header-row {
        display:flex; align-items:center; gap:16px; margin-bottom:4px;
    }
    .logo-svg { width:54px; height:54px; flex-shrink:0; }
    .main-title {
        color:#163b22; font-size:48px; font-weight:800;
        letter-spacing:-1.5px; margin:0; line-height:1;
    }
    .subtitle {
        color:#3d5a42; font-size:16px; margin:4px 0 24px;
        font-weight:500;
    }
    .hero {
        background:
            linear-gradient(90deg, rgba(15,48,22,.95) 0%,
            rgba(20,58,28,.82) 55%, rgba(20,58,28,.3) 100%),
            url('https://images.unsplash.com/photo-1542273917363-3b1817f69a2d?q=80&w=1200&auto=format&fit=crop');
        background-size:cover; background-position:center;
        padding:38px 42px; border-radius:22px; color:white;
        margin:10px 0 26px; box-shadow:0 12px 32px rgba(20,55,30,.16);
    }
    .hero h2 {
        color:white !important; font-size:27px; margin:0 0 10px;
        font-weight:700;
    }
    .hero p {
        color:#e6f2e8; font-size:15px; line-height:1.55;
        margin:0; max-width:480px;
    }
    .card-container {
        background:rgba(250,252,247,.94); backdrop-filter:blur(10px);
        border:1px solid rgba(255,255,255,.9); border-radius:22px;
        padding:28px 32px; margin-bottom:24px;
        box-shadow:0 8px 28px rgba(25,65,35,.08);
    }
    .card-header {
        display:flex; align-items:center; gap:14px; margin-bottom:6px;
    }
    .card-icon-box {
        background:#e4ede0; width:44px; height:44px; border-radius:50%;
        display:flex; align-items:center; justify-content:center;
        font-size:20px; color:#163b22;
    }
    .card-title { color:#163b22; font-size:21px; font-weight:700; margin:0; }
    .card-desc { color:#4f6652; font-size:15px; margin:0 0 18px 58px; }
    .step-row {
        display:flex; align-items:center; gap:14px; margin:12px 0;
        color:#243f28; font-size:15px; font-weight:500;
    }
    .step-badge {
        background:#266b38; color:white; width:24px; height:24px;
        border-radius:50%; display:flex; align-items:center;
        justify-content:center; font-size:13px; font-weight:700;
        flex-shrink:0;
    }
    div[data-testid="stFileUploader"] {
        background:rgba(243,247,239,.8); border:1.5px dashed #9eb59a;
        border-radius:16px; padding:12px;
    }
    div[data-testid="stFileUploader"] section { padding:14px; }
    .section-heading {
        color:#163b22; font-size:24px; font-weight:800;
        margin:25px 0 15px;
    }
    .result-name { color:#163b22; font-size:26px; font-weight:800; margin-bottom:6px; }
    .muted { color:#657a68; font-size:13px; }
    .info-block-title { color:#163b22; font-size:17px; font-weight:700; margin:16px 0 6px; }
    .info-block-text { color:#243f28; font-size:15px; line-height:1.6; white-space:pre-line; }
    .tox-badge-safe {
        display:inline-block; background:#dcfce7; color:#166534;
        border:1px solid #86efac; padding:4px 12px; border-radius:999px;
        font-size:13px; font-weight:700; margin-bottom:8px;
    }
    .tox-badge-warn {
        display:inline-block; background:#fef3c7; color:#92400e;
        border:1px solid #fcd34d; padding:4px 12px; border-radius:999px;
        font-size:13px; font-weight:700; margin-bottom:8px;
    }
    .stProgress > div > div > div > div { background-color:#266b38; }
    div.stButton > button {
        background:#266b38; color:white; border:none; border-radius:12px;
        min-height:46px; font-weight:700; transition:all .2s ease;
    }
    div.stButton > button:hover {
        background:#163b22; color:white; transform:translateY(-2px);
        box-shadow:0 6px 15px rgba(22,59,34,.2);
    }
    div[data-testid="stMetric"] {
        background:rgba(250,252,247,.94); border:1px solid #dcebd8;
        border-radius:14px; padding:14px;
    }
    hr { border-color:#d2e0ce; }
    footer { visibility:hidden; }
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# MODELL AUS DER TEACHABLE-MACHINE-H5-DATEI LADEN
# ============================================================

@st.cache_resource(show_spinner=False)
def load_model():
    """Lädt die gespeicherte Modellarchitektur und ihre Gewichte."""
    try:
        with h5py.File(MODEL_PATH, "r") as h5_file:
            model_config = h5_file.attrs.get("model_config")

        if model_config is None:
            raise ValueError(
                "In der H5-Datei wurde keine Modellarchitektur gefunden."
            )

        if isinstance(model_config, bytes):
            model_config = model_config.decode("utf-8")

        # Hilft älteren Teachable-Machine-Modellen beim
        # Zuordnen der gespeicherten Keras-Klassen.
        custom_objects = {
            "Sequential": tf.keras.Sequential,
            "Functional": tf.keras.Model,
        }

        model = tf.keras.models.model_from_json(
            model_config,
            custom_objects=custom_objects,
        )

        # Originalgewichte aus derselben H5-Datei laden.
        model.load_weights(MODEL_PATH)

        num_classes = int(model.output_shape[-1])

        if num_classes != len(DEFAULT_CLASSES):
            raise ValueError(
                f"Das Modell besitzt {num_classes} Ausgabeklassen. "
                f"Erwartet werden {len(DEFAULT_CLASSES)}."
            )

        return model

    except Exception as exc:
        raise RuntimeError(
            "Das originale Teachable-Machine-Modell konnte nicht geladen werden. "
            f"Details: {exc}"
        ) from exc


@st.cache_data(show_spinner=False)
def load_labels(labels_path: str, num_classes: int) -> list[str]:
    try:
        with open(labels_path, "r", encoding="utf-8") as file:
            lines = [line.strip() for line in file if line.strip()]
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Die Datei '{labels_path}' wurde nicht gefunden."
        ) from exc

    cleaned = []

    for line in lines:
        parts = line.split(" ", 1)

        if len(parts) == 2 and parts[0].isdigit():
            cleaned.append(parts[1].strip())
        else:
            cleaned.append(line)

    if len(cleaned) != num_classes:
        raise ValueError(
            f"labels.txt enthält {len(cleaned)} Labels, "
            f"das Modell erwartet aber {num_classes}."
        )

    return cleaned


# ============================================================
# PFLANZEN- & HINWEIS-DATENBANK
# ============================================================

PLANT_INFO = {
    "raps": {
        "name": "Raps (Brassica napus)",
        "description": (
            "Der Raps ist eine weit verbreitete Kultur- und Ölpflanze aus der Familie "
            "der Kreuzblütler. Er fällt im Frühjahr durch seine leuchtend gelben "
            "Blütenstände und seine blaugrünen, leicht wachsartigen Blätter auf."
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
            "Rosen gehören zu den bekanntesten Zier- und Wildgehölzen mit meist "
            "bedornten Trieben, gefiederten Blättern und oft duftenden Blüten."
        ),
        "care": (
            "• Standort: Sonnig und luftig.\n"
            "• Gießen: Tiefgründig direkt an den Wurzelbereich wässern, Staunässe vermeiden.\n"
            "• Schnitt: Im Frühjahr zurückschneiden und organisch düngen."
        ),
    },
    "zweiblättriges schattenblümchen": {
        "name": "Zweiblättriges Schattenblümchen (Maianthemum bifolium)",
        "description": (
            "Eine zarte, ausdauernde Waldpflanze. Charakteristisch sind meist zwei "
            "wechselständige, herzförmige Blätter und kleine weißliche Blüten."
        ),
        "care": (
            "• Standort: Schattig bis halbschattig.\n"
            "• Boden & Gießen: Lockerer, humoser und gleichmäßig frischer Boden.\n"
            "• Pflege: Pflegeleichter Bodendecker für naturnahe Schattenbereiche."
        ),
    },
    "geflecktes lungenkraut": {
        "name": "Geflecktes Lungenkraut (Pulmonaria officinalis)",
        "description": (
            "Eine mehrjährige heimische Waldpflanze. Typisch sind weißlich gefleckte, "
            "raue Blätter sowie Blüten, die ihre Farbe von Rosa zu Blauviolett wechseln."
        ),
        "care": (
            "• Standort: Halbschattig bis schattig.\n"
            "• Boden & Gießen: Humoser, frischer bis leicht feuchter Boden.\n"
            "• Pflege: Winterhart und ein früher Nektarlieferant für Insekten."
        ),
    },
    "unbekannt": {
        "name": "Unbekannt / Keine eindeutige Zuordnung",
        "description": (
            "Das Bild konnte keiner der vier trainierten Pflanzenarten sicher "
            "zugeordnet werden oder zeigt ein Motiv außerhalb dieser Klassen."
        ),
        "care": (
            "• Tipp 1: Fotografiere die Pflanze bei gutem Tageslicht möglichst scharf und nah.\n"
            "• Tipp 2: Achte darauf, dass Blätter und Blüten gut sichtbar sind."
        ),
    },
}


TOXICITY_INFO = {
    "raps": {
        "toxic": False,
        "badge": "Keine typische Giftwirkung bekannt",
        "details": (
            "Die Erkennung ist keine Sicherheitsprüfung. Pflanzenteile nicht "
            "allein aufgrund der App-Ausgabe verzehren."
        ),
        "audience": "Menschen & Haustiere",
    },
    "rose": {
        "toxic": False,
        "badge": "Keine typische Giftwirkung bekannt",
        "details": (
            "Die Erkennung ist keine Sicherheitsprüfung. Pflanzenteile nicht "
            "allein aufgrund der App-Ausgabe verzehren."
        ),
        "audience": "Menschen & Haustiere",
    },
    "zweiblättriges schattenblümchen": {
        "toxic": True,
        "badge": "Vorsicht – nicht verzehren",
        "details": (
            "Bei unbekannten Pflanzen grundsätzlich auf den Verzehr verzichten. "
            "Die App kann die Pflanzenart nicht sicher bestätigen."
        ),
        "audience": "Menschen und Haustiere",
    },
    "geflecktes lungenkraut": {
        "toxic": True,
        "badge": "Vorsicht – nicht verzehren",
        "details": (
            "Vom Verzehr wird vorsichtshalber abgeraten. Die App-Ausgabe ersetzt "
            "keine sichere botanische Bestimmung."
        ),
        "audience": "Menschen und Haustiere",
    },
    "unbekannt": {
        "toxic": True,
        "badge": "Vorsicht bei unbekannten Pflanzen",
        "details": (
            "Da die Pflanze nicht eindeutig bestimmt wurde, sollte sie nicht "
            "verzehrt werden."
        ),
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

    for key, value in PLANT_INFO.items():
        if key in norm or norm in key:
            return value

    return {
        "name": label,
        "description": f"Erkannte Klasse: {label}.",
        "care": (
            "• Standort: Heller bis halbschattiger Platz.\n"
            "• Gießen: Mäßig und bedarfsgerecht."
        ),
    }


def get_toxicity_information(label: str) -> dict:
    norm = normalize_name(label)

    if norm in TOXICITY_INFO:
        return TOXICITY_INFO[norm]

    for key, value in TOXICITY_INFO.items():
        if key in norm or norm in key:
            return value

    return TOXICITY_INFO["unbekannt"]


def preprocess_image(image: Image.Image) -> np.ndarray:
    fixed_img = ImageOps.exif_transpose(image).convert("RGB")

    # Teachable Machine: 224x224 Pixel, Wertebereich -1 bis +1.
    resized_img = fixed_img.resize(
        IMG_SIZE,
        Image.Resampling.BILINEAR,
    )

    img_array = np.asarray(resized_img, dtype=np.float32)
    normalized = (img_array / 127.5) - 1.0

    return np.expand_dims(normalized, axis=0)


def analyze_image(
    image: Image.Image,
    model,
    labels: list[str],
) -> list[dict]:

    input_tensor = preprocess_image(image)
    predictions = np.asarray(
        model.predict(input_tensor, verbose=0)[0]
    )

    if predictions.ndim != 1 or len(predictions) != len(labels):
        raise ValueError(
            "Die Anzahl der Modell-Ausgaben stimmt nicht mit labels.txt überein."
        )

    if not np.all(np.isfinite(predictions)):
        raise ValueError(
            "Das Modell hat ungültige Vorhersagewerte geliefert."
        )

    sorted_indices = np.argsort(predictions)[::-1]

    results = []

    for idx in sorted_indices:
        prob = float(predictions[int(idx)])

        results.append({
            "label": labels[int(idx)],
            "confidence": prob * 100.0,
            "prob": prob,
        })

    return results


# ============================================================
# HEADER & HERO-BEREICH
# ============================================================

st.markdown(
    """
<div class="top-header-row">
    <svg class="logo-svg" viewBox="0 0 64 64" fill="none"
         xmlns="http://www.w3.org/2000/svg">
        <rect width="64" height="64" rx="18" fill="#163b22"/>
        <path d="M44 18C30 18 20 27 20 42C20 44.5 20.5 46.5 21 48
                 C23 43 27.5 36.5 36 31.5C30 37.5 26 43 24.5 48
                 C26.5 48.5 28.5 48.5 30.5 48.5C42 48.5 48 39 48 25V18H44Z"
              fill="#7bd389"/>
        <circle cx="22" cy="22" r="4" fill="#d8f3dc"/>
    </svg>
    <h1 class="main-title">PlantScan</h1>
</div>
<div class="subtitle">
    Dein digitaler Pflanzenhelfer – Erkennung, Pflege &amp; Giftigkeits-Check
</div>
<div class="hero">
    <h2>Pflanzen in Sekunden bestimmen</h2>
    <p>
        Lade ein Foto hoch oder nutze deine Kamera. Unser trainiertes KI-Modell
        erkennt deine Pflanze und liefert dir passende Pflegehinweise sowie
        Sicherheitstipps.
    </p>
</div>
""",
    unsafe_allow_html=True,
)


# ============================================================
# MODELL INITIALISIEREN
# ============================================================

try:
    model = load_model()
    num_classes = int(model.output_shape[-1])
    labels = load_labels(LABELS_PATH, num_classes)

except Exception as exc:
    st.error(
        f"Fehler beim Laden des Modells ({MODEL_PATH}): {exc}"
    )
    st.stop()


# ============================================================
# AUSWAHL-KARTE (UPLOAD / KAMERA)
# ============================================================

st.markdown(
    """
<div class="card-container">
    <div class="card-header">
        <div class="card-icon-box">🌿</div>
        <h3 class="card-title">Pflanze scannen</h3>
    </div>
    <div class="card-desc">
        Wähle aus, wie du dein Pflanzenbild erfassen möchtest.
    </div>
    <div class="step-row">
        <div class="step-badge">1</div>
        <div>Foto hochladen oder direkt mit der Kamera aufnehmen</div>
    </div>
    <div class="step-row">
        <div class="step-badge">2</div>
        <div>Automatische Analyse durch dein trainiertes Modell</div>
    </div>
    <div class="step-row">
        <div class="step-badge">3</div>
        <div>Steckbrief, Pflegetipps &amp; Sicherheitshinweise erhalten</div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)


# ============================================================
# AUSWAHL: UPLOAD ODER KAMERA
# ============================================================

btn_col1, btn_col2 = st.columns(2)

with btn_col1:
    if st.button("📁 Foto hochladen", use_container_width=True):
        st.session_state.view = "upload"

with btn_col2:
    if st.button("📷 Kamera öffnen", use_container_width=True):
        st.session_state.view = "camera"

selected_file = None

if st.session_state.view == "camera":
    selected_file = st.camera_input(
        "Foto mit Kamera aufnehmen"
    )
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
    image = Image.open(selected_file)

    if st.session_state.image_hash != current_hash:

        with st.spinner("Analysiere Pflanzenbild..."):
            try:
                st.session_state.plant_results = analyze_image(
                    image,
                    model,
                    labels,
                )

                st.session_state.image_hash = current_hash
                st.session_state.analysis_error = None

            except Exception as err:
                st.session_state.analysis_error = str(err)
                st.session_state.plant_results = None

    if st.session_state.analysis_error:

        st.error(
            f"Analyse fehlgeschlagen: "
            f"{st.session_state.analysis_error}"
        )

    elif st.session_state.plant_results:

        results = st.session_state.plant_results
        top_res = results[0]

        second_res = (
            results[1] if len(results) > 1 else top_res
        )

        plant_data = get_plant_information(
            top_res["label"]
        )

        tox_data = get_toxicity_information(
            top_res["label"]
        )

        st.markdown(
            '<div class="section-heading">Analyse-Ergebnis</div>',
            unsafe_allow_html=True,
        )

        col_img, col_metrics = st.columns(
            [1.05, 1.15],
            gap="large",
        )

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
                delta=(
                    f"{top_res['confidence']:.1f} % "
                    "Modell-Konfidenz"
                ),
            )

            st.metric(
                label="Zweitwahrscheinlichste Klasse",
                value=second_res["label"],
                delta=f"{second_res['confidence']:.1f} %",
            )

        badge_cls = (
            "tox-badge-warn"
            if tox_data["toxic"]
            else "tox-badge-safe"
        )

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
    <div class="muted">
        Modell-Konfidenz: {top_res['confidence']:.2f} %
    </div>
    <hr/>
    <div class="info-block-title">🌱 Beschreibung</div>
    <div class="info-block-text">{safe_desc}</div>
    <div class="info-block-title">💧 Pflegehinweise</div>
    <div class="info-block-text">{safe_care}</div>
    <div class="info-block-title">⚠️ Sicherheitshinweis</div>
    <span class="{badge_cls}">{safe_badge}</span>
    <div class="info-block-text">{safe_tox_details}</div>
    <div class="muted" style="margin-top:6px;">
        Betroffene Gruppen: {safe_tox_aud}
    </div>
</div>
""",
            unsafe_allow_html=True,
        )

        st.warning(
            "Wichtig: Die KI-Bestimmung kann falsch sein. "
            "Verlasse dich bei Giftigkeit oder Essbarkeit niemals allein "
            "auf diese App und verzehre keine Pflanze aufgrund der Erkennung."
        )

        st.markdown(
            '<div class="section-heading">Klassen-Verteilung</div>',
            unsafe_allow_html=True,
        )

        for item in results:

            st.markdown(
                f"**{html.escape(item['label'])}** — "
                f"{item['confidence']:.2f} %"
            )

            st.progress(
                min(max(item["prob"], 0.0), 1.0)
            )
