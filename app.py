import hashlib
import html
import os
import re

import keras
import numpy as np
import streamlit as st
from PIL import Image, ImageOps


# ============================================================
# PLANTSCAN - KONFIGURATION (TEACHABLE MACHINE)
# ============================================================

MODEL_PATH = "keras_model.h5"
LABELS_PATH = "labels.txt"

EXPECTED_CLASSES = [
    "Raps",
    "Rose",
    "Geflecktes Lungenkraut",
    "Zweiblättriges Schattenblümchen",
    "Unbekannt",
]

st.set_page_config(
    page_title="PlantScan | Dein Pflanzenhelfer",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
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

st.markdown("""
<style>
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
    }

    .muted {
        color: #657a68;
        font-size: 13px;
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

    hr {
        border-color: #d2e0ce;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# PFLANZEN-DATENBANK (1. RAPS, 2. ROSE, 3. GEFL. LUNGENKRAUT,
# 4. ZWEIBL. SCHATTENBLÜMCHEN, 5. UNBEKANNT)
# ============================================================

PLANT_INFO = {
    "raps": {
        "name": "1. Raps (Brassica napus)",
        "description": "Raps gehört zu den Kreuzblütlern und ist im Frühjahr an seinen leuchtend gelben Blütenfeldern sofort erkennbar. Er wird landwirtschaftlich vor allem zur Gewinnung von Rapsöl und als Eiweißpflanze angebaut und bietet Bienen sowie anderen Bestäubern eine wichtige Trachtquelle.",
        "care": "• Standort: Vollsonnig und windoffen auf tiefgründigen, nährstoffreichen Böden.\n• Wasser & Boden: Bevorzugt gut durchlässige, humose Böden ohne dauerhafte Staunässe; im Gartenanbau auf ausreichenden Fruchtfolgeabstand zu anderen Kreuzblütlern achten.\n• Pflege: Im Anbau auf gleichmäßige Nährstoffversorgung und Schädlingskontrolle achten.",
    },
    "rose": {
        "name": "2. Rose (Rosa)",
        "description": "Rosen gehören zu den beliebtesten Zier- und Gartenpflanzen und zeichnen sich durch vielgestaltige Blüten in zahlreichen Farben, meist gefiederte Blätter und häufig bestachelte Triebe aus. Je nach Sorte wachsen sie als Beet-, Strauch-, Kletter- oder Bodendeckerrose.",
        "care": "• Standort: Möglichst sonnig und luftig, damit Laub nach Regen oder Tau schnell abtrocknet und Pilzkrankheiten seltener auftreten.\n• Gießen: Tiefgründig und eher selten statt häufig oberflächlich gießen; Staunässe vermeiden und möglichst nicht über die Blätter wässern.\n• Schnitt & Düngung: Im Frühjahr nach dem Frost zurückschneiden, Verblühtes regelmäßig entfernen und im Frühjahr sowie nach der ersten Blüte mit Rosendünger versorgen.",
    },
    "geflecktes lungenkraut": {
        "name": "3. Geflecktes Lungenkraut (Pulmonaria officinalis)",
        "description": "Das Gefleckte Lungenkraut ist eine frühblühende Wald- und Schattenstaude aus der Familie der Raublattgewächse. Typisch sind seine herzförmigen, meist hellgrün bis weißlich gefleckten Blätter sowie Blüten, die sich von Rosa über Violett bis Blau verfärben.",
        "care": "• Standort: Halbschattig bis schattig unter Laubbäumen oder Gehölzen ohne pralle Mittagssonne.\n• Gießen: Humosen, frischen Boden gleichmäßig leicht feucht halten; im Hochsommer auf ausreichende Bodenfeuchte achten.\n• Pflege: Vermehrt sich zuverlässig durch Selbstaussaat und Horstteilung im Frühjahr oder Herbst.",
    },
    "zweiblaettriges schattenbluemchen": {
        "name": "4. Zweiblättriges Schattenblümchen (Maianthemum bifolium)",
        "description": "Das Zweiblättrige Schattenblümchen ist eine zierliche, bodendeckende Waldpflanze mit meist zwei herzförmig-ovalen Blättern an blühenden Sprossen und feinen, weißen Blütenrispen im Mai und Juni. Im Spätsommer reifen rote Beeren heran.",
        "care": "• Standort: Halbschattig bis schattig auf humosen, leicht sauren bis frischen Waldböden.\n• Gießen: Boden gleichmäßig frisch halten und vor vollständigem Austrocknen schützen.\n• Pflege: Ideal für naturnahe Schattenbeete und unter Gehölzen; bildet mit der Zeit lockere Teppiche.",
    },
    "unbekannt": {
        "name": "5. Unbekannt / Kein eindeutiger Treffer",
        "description": "Das Modell hat das Bild der Klasse 'Unbekannt' zugeordnet oder es handelt sich um ein Motiv, das nicht zu den trainierten Arten (Raps, Rose, Geflecktes Lungenkraut, Zweiblättriges Schattenblümchen) gehört.",
        "care": "• Tipp für bessere Erkennung: Fotografiere das Motiv möglichst scharf, bei gutem Licht und mit klarem Fokus auf Blüte oder Blatt.\n• Hinweis: Falls du weitere Arten aufnehmen möchtest, trainiere sie in Teachable Machine als eigene Klasse und ergänze sie in der Datenbank.",
    },
}


# ============================================================
# GIFTIGKEITS-DATENBANK (1–5)
# ============================================================

TOXICITY_INFO = {
    "raps": {
        "known": False,
        "details": "Raps gilt für Menschen als unbedenklich (Speiseöl und junge Triebe werden kulinarisch genutzt). In großen Mengen roh verfüttert kann er bei Weidetieren (z. B. Rindern oder Pferden) jedoch zu Verdauungsstörungen führen.",
        "audience": "Für Menschen unbedenklich; bei Weidetieren nur in Maßen",
    },
    "rose": {
        "known": False,
        "details": "Garten- und Wildrosen sind im Allgemeinen nicht giftig. Vorsicht besteht vor allem mechanisch durch Stacheln (Verletzungs- und Entzündungsgefahr) sowie bei behandelten Schnitt- oder Gartenrosen mit Pflanzenschutzmitteln.",
        "audience": "Grundsätzlich ungiftig (Vorsicht vor Stacheln und Spritzmitteln)",
    },
    "geflecktes lungenkraut": {
        "known": True,
        "details": "Enthält geringe Mengen an Pyrrolizidinalkaloiden. Eine normale Berührung im Garten ist unkritisch, vom Verzehr roher Pflanzenteile oder unkontrollierten Tees wird jedoch abgeraten.",
        "audience": "Vorsicht bei Verzehr für Menschen und Haustiere",
    },
    "zweiblaettriges schattenbluemchen": {
        "known": True,
        "details": "Enthält Saponine. Besonders die roten Beeren und grünen Pflanzenteile können bei Verschlucken zu Magen-Darm-Beschwerden wie Übelkeit, Erbrechen und Durchfall führen.",
        "audience": "Menschen (besonders Kinder) und Haustiere",
    },
    "unbekannt": {
        "known": False,
        "details": "Keine bekannte Pflanzenart zugeordnet. Unbekannte Wild- oder Gartenpflanzen niemals roh essen oder an Haustiere verfüttern.",
        "audience": "Nicht bestimmt / Vorsicht geboten",
    },
}


# ============================================================
# SYNONYME & ZUORDNUNG
# ============================================================

PLANT_ALIASES = {
    "raps": "raps",
    "brassica napus": "raps",
    "rapeseed": "raps",
    "rose": "rose",
    "rosen": "rose",
    "rosa": "rose",
    "geflecktes lungenkraut": "geflecktes lungenkraut",
    "rotgeflecktes lungenkraut": "geflecktes lungenkraut",
    "lungenkraut": "geflecktes lungenkraut",
    "pulmonaria officinalis": "geflecktes lungenkraut",
    "pulmonaria": "geflecktes lungenkraut",
    "zweiblaettriges schattenbluemchen": "zweiblaettriges schattenbluemchen",
    "zweiblättriges schattenblümchen": "zweiblaettriges schattenbluemchen",
    "schattenbluemchen": "zweiblaettriges schattenbluemchen",
    "schattenblümchen": "zweiblaettriges schattenbluemchen",
    "maianthemum bifolium": "zweiblaettriges schattenbluemchen",
    "maianthemum": "zweiblaettriges schattenbluemchen",
    "unbekannt": "unbekannt",
    "unknown": "unbekannt",
}


# ============================================================
# HILFSFUNKTIONEN
# ============================================================

def normalize_name(name):
    name = str(name).lower().strip()
    name = name.replace("_", " ").replace("-", " ")
    name = name.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    name = re.sub(r"[^a-z0-9 ]", " ", name)
    name = re.sub(r"\s+", " ", name)
    return name.strip()


def find_database_entry(label, database):
    normalized = normalize_name(label)

    if normalized in database:
        return database[normalized]

    for alias in sorted(PLANT_ALIASES, key=len, reverse=True):
        norm_alias = normalize_name(alias)
        if norm_alias in normalized:
            canonical_name = PLANT_ALIASES[alias]
            if canonical_name in database:
                return database[canonical_name]

    for key in sorted(database, key=len, reverse=True):
        norm_key = normalize_name(key)
        if norm_key in normalized:
            return database[key]

    return None


def get_plant_information(label):
    result = find_database_entry(label, PLANT_INFO)
    if result:
        return result

    clean_name = label.replace("_", " ").strip().capitalize()
    return {
        "name": clean_name,
        "description": f"Die Klasse '{clean_name}' wurde aus deinem Teachable-Machine-Modell geladen, hat aber noch keinen eigenen Eintrag in PLANT_INFO.",
        "care": "• Standort: Passende Licht- und Bodenbedingungen für diese Art prüfen.\n• Gießen: Bedarfsgerecht wässern und Staunässe vermeiden.",
    }


def get_toxicity_information(label):
    result = find_database_entry(label, TOXICITY_INFO)
    if result:
        return result

    return {
        "known": False,
        "details": f"Für '{label.replace('_', ' ').strip().capitalize()}' ist kein spezieller Eintrag in TOXICITY_INFO hinterlegt. Im Zweifel niemals verzehren.",
        "audience": "Nicht überprüft / Vorsicht geboten",
    }


@st.cache_resource(show_spinner=False)
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Modell-Datei '{MODEL_PATH}' nicht gefunden. Lege sie in denselben Ordner wie app.py.")

    model = keras.models.load_model(MODEL_PATH, compile=False)

    labels = list(EXPECTED_CLASSES)
    if os.path.exists(LABELS_PATH):
        parsed_labels = []
        with open(LABELS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                cleaned = line.strip()
                if not cleaned:
                    continue
                parts = cleaned.split(" ", 1)
                parsed_labels.append(parts[1] if len(parts) == 2 and parts[0].isdigit() else parts[0])
        if len(parsed_labels) == len(EXPECTED_CLASSES):
            labels = parsed_labels

    return model, labels


def classify_image(image, model_bundle):
    model, labels = model_bundle
    resized = image.resize((224, 224))
    arr = np.asarray(resized, dtype=np.float32)
    normalized = (arr / 127.5) - 1.0
    batch = np.expand_dims(normalized, axis=0)

    predictions = model.predict(batch, verbose=0)[0]
    top_count = min(len(labels), len(predictions))
    top_indices = np.argsort(predictions)[::-1][:top_count]

    results = []
    for idx in top_indices:
        raw_label = labels[idx]
        score = float(predictions[idx])
        db_entry = find_database_entry(raw_label, PLANT_INFO)
        display_name = db_entry["name"] if db_entry else raw_label.replace("_", " ").capitalize()

        results.append({
            "name": display_name,
            "raw": str(raw_label),
            "score": score,
        })
    return results


# ============================================================
# HEADER BEREICH
# ============================================================

st.markdown("""
<div class="top-header-row">
    <svg class="logo-svg" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M12 52C20 40 34 26 52 12" stroke="#2d7a36" stroke-width="4" stroke-linecap="round"/>
        <path d="M28 36C18 34 10 24 12 12C24 10 34 18 36 28" fill="#469649"/>
        <path d="M36 28C46 26 54 16 52 4C40 2 30 10 28 20" fill="#2d7a36"/>
        <path d="M22 42C24 52 34 58 46 56C48 44 40 36 30 34" fill="#5aa856"/>
        <path d="M38 26C48 28 56 38 54 50C42 52 32 44 30 34" fill="#35853d"/>
    </svg>
    <h1 class="main-title">PlantScan</h1>
</div>
<div class="subtitle">Dein intelligenter Begleiter für gesunde Pflanzen.</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h2>Entdecke die Welt deiner Pflanzen.</h2>
    <p>Lade ein Foto hoch und prüfe mit deinem Teachable-Machine-Modell Pflegehinweise und Giftigkeit.</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# UPLOAD BEREICH
# ============================================================

st.markdown("""
<div class="card-container" style="margin-bottom: 18px;">
    <div class="card-header">
        <div class="card-icon-box">📷</div>
        <h3 class="card-title">Deine Pflanze entdecken</h3>
    </div>
    <div class="card-desc">Lade ein Foto deiner Pflanze hoch.</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload",
    type=["jpg", "jpeg", "png", "webp"],
    key="plant_upload",
    label_visibility="collapsed"
)

st.markdown("</div>", unsafe_allow_html=True)


if uploaded_file is None:
    st.markdown("""
    <div class="card-container">
        <div class="card-header">
            <div class="card-icon-box" style="background: transparent; font-size: 26px;">🌱</div>
            <h3 class="card-title">So funktioniert PlantScan</h3>
        </div>
        <div style="margin-top: 12px; margin-left: 14px;">
            <div class="step-row">
                <div class="step-badge">1</div>
                <div>Lade ein Foto hoch (1. Raps, 2. Rose, 3. Geflecktes Lungenkraut, 4. Zweiblättriges Schattenblümchen, 5. Unbekannt).</div>
            </div>
            <div class="step-row">
                <div class="step-badge">2</div>
                <div>Wähle zwischen Pflanzenpflege und Giftigkeitscheck.</div>
            </div>
            <div class="step-row">
                <div class="step-badge">3</div>
                <div>Sieh dir die passenden Informationen und Sicherheitshinweise an.</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

else:
    try:
        image_bytes = uploaded_file.getvalue()
        current_hash = hashlib.sha256(image_bytes).hexdigest()

        if current_hash != st.session_state.image_hash:
            st.session_state.image_hash = current_hash
            st.session_state.view = None
            st.session_state.plant_results = None
            st.session_state.analysis_error = None

        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")

        st.image(image, caption="Dein hochgeladenes Pflanzenfoto", width=400)

        if st.session_state.plant_results is None:
            try:
                with st.spinner("🌿 Dein Teachable-Machine-Modell untersucht das Bild..."):
                    model_bundle = load_model()
                    results = classify_image(image, model_bundle)
                    st.session_state.plant_results = results
                    st.session_state.analysis_error = None
            except Exception as error:
                st.session_state.analysis_error = str(error)

        if st.session_state.analysis_error:
            st.error("Die Analyse mit dem Teachable-Machine-Modell konnte nicht durchgeführt werden.")
            st.code(st.session_state.analysis_error)

        elif st.session_state.plant_results:
            results = st.session_state.plant_results
            best_result = results[0]
            label = best_result["raw"]

            plant = get_plant_information(label)
            toxicity = get_toxicity_information(label)

            st.divider()

            st.markdown("### 📌 Was möchtest du erfahren?")
            st.markdown("Bitte wähle eine Option aus, um die entsprechenden Informationen anzuzeigen:")

            col_b1, col_b2 = st.columns(2)
            with col_b1:
                if st.button("🌱 Pflanzenpflege anzeigen", use_container_width=True):
                    st.session_state.view = "care"
            with col_b2:
                if st.button("⚠️ Giftigkeitscheck anzeigen", use_container_width=True):
                    st.session_state.view = "toxicity"

            st.markdown("<br>", unsafe_allow_html=True)

            if st.session_state.view == "care":
                st.markdown('<div class="section-heading">🌱 Pflanzenpflege & Informationen</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <div class="card-container">
                    <p class="muted">Erkannte Klasse</p>
                    <div class="result-name">{html.escape(plant["name"])}</div>
                    <p style="margin-top: 15px; line-height: 1.6;"><b>Beschreibung:</b><br>{html.escape(plant["description"])}</p>
                    <hr>
                    <h3 style="color: #163b22; margin-bottom: 8px;">💧 Pflegehinweise</h3>
                    <p style="line-height: 1.6; white-space: pre-line;">{html.escape(plant["care"])}</p>
                </div>
                """, unsafe_allow_html=True)

            elif st.session_state.view == "toxicity":
                st.markdown('<div class="section-heading">⚠️ Giftigkeitscheck & Risiken</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <div class="card-container">
                    <p class="muted">Erkannte Klasse</p>
                    <div class="result-name">{html.escape(plant["name"])}</div>
                </div>
                """, unsafe_allow_html=True)

                if toxicity["known"]:
                    st.error("⚠️ Vorsicht / Giftigkeitshinweis:")
                    st.write(toxicity["details"])
                else:
                    st.info("ℹ️ Sicherheitshinweis:")
                    st.write(toxicity["details"])

                st.caption("Betroffene Gruppe: " + toxicity["audience"])

    except Exception as error:
        st.error("Das Bild konnte nicht verarbeitet werden.")
        st.exception(error)


# ============================================================
# FOOTER
# ============================================================

st.divider()
st.markdown("""
<div style="text-align:center; padding:20px; color:#3d5a42;">
    <h3 style="color:#163b22; margin-bottom:5px;">🌿 PlantScan</h3>
    Dein digitaler Pflanzenhelfer<br>
    <small>Ein KI-Schulprojekt mit Teachable Machine</small>
</div>
""", unsafe_allow_html=True)
