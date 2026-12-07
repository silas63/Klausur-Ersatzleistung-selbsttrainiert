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
    image = Image.open(selected_file)

    if st.session_state.image_hash != current_hash:
        with st.spinner("Analysiere Pflanzenbild..."):
            try:
                st.session_state.plant_results = analyze_image(
                    image, model, labels
                )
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
                delta=f"{top_res['confidence']:.1f} % Modell-Konfidenz",
            )
            st.metric(
                label="Zweitwahrscheinlichste Klasse",
                value=second_res["label"],
                delta=f"{second_res['confidence']:.1f} %",
            )

        badge_cls = (
            "tox-badge-warn" if tox_data["toxic"] else "tox-badge-safe"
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
            st.progress(min(max(item["prob"], 0.0), 1.0))

