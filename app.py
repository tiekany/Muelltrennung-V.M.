
import streamlit as st
import numpy as np
import onnxruntime as ort

from huggingface_hub import hf_hub_download
from PIL import Image, ImageFilter
from pathlib import Path
from datetime import datetime
import json
import uuid
import html


# ============================================================
# 1. GRUNDEINSTELLUNGEN
# ============================================================

st.set_page_config(
    page_title="FOR OUR FUTURE",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).parent
ASSET_DIR = BASE_DIR / "assets"
IMAGE_DIR = BASE_DIR / "history_images"

LOGO_PATH = ASSET_DIR / "tu_es_logo.jpeg"
BIN_IMAGE_PATH = ASSET_DIR / "muelltonne.jpeg"
HISTORY_FILE = BASE_DIR / "history.json"

IMAGE_DIR.mkdir(exist_ok=True)
ASSET_DIR.mkdir(exist_ok=True)

# Hugging-Face-Modell
MODEL_REPO = "SriramRokkam/wastewise-garbage-cls"
MODEL_FILENAME = "wastewise-yolo.onnx"

# Originale Klassen des WasteWise-Modells
MODEL_CLASSES = [
    "battery",
    "biological",
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

# Zuordnung auf die fünf Kategorien deiner App
CATEGORY_MAPPING = {
    "battery": "Restmüll",
    "biological": "Biomüll",
    "cardboard": "Papiermüll",
    "glass": "Dosen+Glas",
    "metal": "Dosen+Glas",
    "paper": "Papiermüll",
    "plastic": "Plastikmüll",
    "trash": "Restmüll"
}


# ============================================================
# 2. DESIGN
# ============================================================

BACKGROUND = "#FFFBF1"
RED = "#9B2421"
LIGHT_RED = "#F5E9E3"
GREEN = "#6F8F68"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Patrick+Hand&display=swap');

    html, body, [class*="css"] {
        background-color: #FFFBF1;
        color: #9B2421;
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background-color: #FFFBF1;
    }

    #MainMenu, footer, header {
        visibility: hidden;
    }

    .block-container {
        max-width: 1050px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3, h4 {
        font-family: 'Patrick Hand', cursive !important;
        color: #9B2421 !important;
        font-weight: 400 !important;
    }

    p, label, span, div {
        color: #9B2421;
    }

    .main-title {
        font-family: 'Patrick Hand', cursive;
        color: #9B2421;
        font-size: clamp(2.5rem, 6vw, 4.5rem);
        text-align: center;
        letter-spacing: 2px;
        margin-top: 0;
        margin-bottom: 1.5rem;
    }

    .section-title {
        font-family: 'Patrick Hand', cursive;
        color: #9B2421;
        font-size: 2rem;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }

    .stButton > button {
        background-color: transparent !important;
        color: #9B2421 !important;
        border: 2px solid #9B2421 !important;
        border-radius: 0;
        padding: 0.65rem 1.5rem;
        font-family: 'Patrick Hand', cursive;
        font-size: 1.35rem;
        width: 100%;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        background-color: #F5E9E3 !important;
        color: #9B2421 !important;
        border: 2px solid #9B2421 !important;
    }

    .stTextInput input,
    .stTextArea textarea {
        background-color: #FFFFFF;
        border: 1.5px solid #9B2421;
        border-radius: 0;
        color: #9B2421;
    }

    [data-testid="stFileUploader"] {
        background-color: #FFFFFF;
        border: 1.5px dashed #9B2421;
        border-radius: 0;
        padding: 1rem;
    }

    [data-testid="stCameraInput"] {
        border: 1.5px solid #9B2421;
        border-radius: 0;
    }

    [data-testid="stImage"] img {
        border: none !important;
        box-shadow: none !important;
    }

    .info-box {
        background-color: #F5E9E3;
        padding: 1rem;
        border-left: 4px solid #9B2421;
        margin: 0.5rem 0 1rem 0;
    }

    .detail-row {
        background-color: #F5E9E3;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #9B2421;
    }

    .detail-label {
        font-family: 'Patrick Hand', cursive;
        font-size: 1.25rem;
        font-weight: 400;
        color: #9B2421;
    }

    .detail-value {
        font-family: 'DM Sans', sans-serif;
        font-size: 1rem;
        color: #9B2421;
        margin-top: 0.25rem;
    }

    .success-row {
        background-color: #E7EFE3;
        padding: 1rem;
        margin-top: 0.75rem;
        border-left: 4px solid #6F8F68;
    }

    .delete-warning {
        background-color: #F5E9E3;
        padding: 0.8rem;
        border-left: 4px solid #9B2421;
        margin: 0.5rem 0;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. SESSION STATE
# ============================================================

if "page" not in st.session_state:
    st.session_state.page = "home"

if "selected_id" not in st.session_state:
    st.session_state.selected_id = None

if "history" not in st.session_state:
    st.session_state.history = None

if "pending_delete_id" not in st.session_state:
    st.session_state.pending_delete_id = None

if "upload_results" not in st.session_state:
    st.session_state.upload_results = None


# ============================================================
# 4. WASTEWISE-MODELL LADEN
# ============================================================

@st.cache_resource
def load_model():

    try:
        model_path = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=MODEL_FILENAME
        )

        session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )

        return session

    except Exception as error:
        raise RuntimeError(
            "Das WasteWise-Modell konnte nicht geladen werden. "
            "Bitte überprüfe die Internetverbindung und die "
            "Verfügbarkeit des Hugging-Face-Modells. "
            f"Ursprünglicher Fehler: {error}"
        ) from error


# ============================================================
# 5. ENTSORGUNGSHINWEISE
# ============================================================

DISPOSAL_HINTS = {

    "Plastikmüll": (
        "Verpackungen aus Kunststoff gehören in der Regel "
        "in die Gelbe Tonne oder den Gelben Sack. "
        "Verpackungen sollten möglichst restentleert sein."
    ),

    "Papiermüll": (
        "Papier und Karton gehören in die Papiertonne. "
        "Stark verschmutztes oder beschichtetes Papier "
        "gehört je nach Art in den Restmüll."
    ),

    "Restmüll": (
        "Nicht verwertbare Abfälle gehören in die "
        "Restmülltonne. Achte darauf, dass Wertstoffe "
        "vorher getrennt werden."
    ),

    "Biomüll": (
        "Bioabfälle gehören in die Biotonne. Dazu zählen "
        "zum Beispiel Obst- und Gemüsereste sowie Kaffeesatz. "
        "Plastiktüten gehören nicht hinein."
    ),

    "Dosen+Glas": (
        "Leere Glasverpackungen gehören nach Farben sortiert "
        "in den Altglascontainer. Getränkedosen und andere "
        "Verpackungsmetalle gehören in die Gelbe Tonne "
        "oder den Gelben Sack."
    )
}

BATTERY_HINT = (
    "ACHTUNG: Das Modell hat eine Batterie erkannt. "
    "Batterien und Akkus dürfen NICHT in den Restmüll. "
    "Bitte bringe sie zu einer Batteriesammelstelle, "
    "beispielsweise im Supermarkt oder Wertstoffhof."
)


def get_disposal_hint(category, model_class=None):

    if model_class == "battery":
        return BATTERY_HINT

    return DISPOSAL_HINTS.get(
        category,
        "Bitte informiere dich über die örtlichen Entsorgungsregeln."
    )


# ============================================================
# 6. BILDER VORBEREITEN UND ERKENNEN
# ============================================================

def prepare_image(image):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # WasteWise erwartet Werte zwischen 0 und 1
    image_array = image_array / 255.0

    # Format von NHWC nach NCHW ändern
    image_array = image_array.transpose(2, 0, 1)

    # Batch-Dimension hinzufügen
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array.astype(np.float32)


def predict_image(image):

    model = load_model()

    prepared_image = prepare_image(image)

    input_name = model.get_inputs()[0].name

    outputs = model.run(
        None,
        {input_name: prepared_image}
    )

    scores = outputs[0][0]

    predicted_index = int(np.argmax(scores))

    confidence = float(scores[predicted_index])

    if predicted_index >= len(MODEL_CLASSES):
        raise ValueError(
            "Die Anzahl der Modellklassen stimmt nicht "
            "mit der erwarteten Anzahl überein."
        )

    model_class = MODEL_CLASSES[predicted_index]

    category = CATEGORY_MAPPING[model_class]

    return category, confidence, model_class


# ============================================================
# 7. VERLAUF SPEICHERN UND LADEN
# ============================================================

def load_history():

    if not HISTORY_FILE.exists():
        return []

    try:
        with open(
            HISTORY_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if isinstance(data, list):
            return data

        return []

    except (json.JSONDecodeError, OSError):
        return []


def save_history(history):

    with open(
        HISTORY_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            ensure_ascii=False,
            indent=4
        )


def get_history():

    if st.session_state.history is None:
        st.session_state.history = load_history()

    return st.session_state.history


def save_recognition(
    image,
    category,
    confidence,
    model_class
):

    history = get_history()

    recognition_id = str(uuid.uuid4())

    timestamp = datetime.now()

    image_filename = f"{recognition_id}.jpg"

    image_path = IMAGE_DIR / image_filename

    image.convert("RGB").save(
        image_path,
        format="JPEG",
        quality=90
    )

    entry = {
        "id": recognition_id,
        "image": image_filename,
        "category": category,
        "model_class": model_class,
        "confidence": confidence,
        "date": timestamp.strftime("%d.%m.%Y"),
        "time": timestamp.strftime("%H:%M"),
        "datetime": timestamp.isoformat(),
        "notes": "",
        "disposal": get_disposal_hint(
            category,
            model_class
        )
    }

    history.insert(0, entry)

    save_history(history)

    st.session_state.history = history

    return recognition_id


def get_image_path(filename):

    return IMAGE_DIR / Path(filename).name


def get_entry_by_id(entry_id):

    for entry in get_history():

        if entry.get("id") == entry_id:
            return entry

    return None


# ============================================================
# 8. ERKENNUNGEN LÖSCHEN
# ============================================================

def delete_recognition(entry_id):

    history = get_history()

    updated_history = []

    deleted_entry = None

    for entry in history:

        if entry.get("id") == entry_id:
            deleted_entry = entry

        else:
            updated_history.append(entry)

    if deleted_entry is None:
        return False

    filename = deleted_entry.get("image")

    if filename:

        image_path = get_image_path(filename)

        try:
            if image_path.exists():
                image_path.unlink()

        except OSError:
            st.warning(
                "Der Verlaufseintrag wurde gelöscht, "
                "aber die Bilddatei konnte nicht entfernt werden."
            )

    save_history(updated_history)

    st.session_state.history = updated_history

    if st.session_state.selected_id == entry_id:
        st.session_state.selected_id = None

    st.session_state.pending_delete_id = None

    return True


def show_delete_option(entry_id, key_prefix):

    if st.session_state.pending_delete_id == entry_id:

        st.markdown(
            '<div class="delete-warning">'
            'Möchtest du diese Erkennung wirklich löschen?'
            '</div>',
            unsafe_allow_html=True
        )

        confirm_col, cancel_col = st.columns(2)

        with confirm_col:

            if st.button(
                "JA, LÖSCHEN",
                key=f"{key_prefix}_confirm_{entry_id}",
                use_container_width=True
            ):

                if delete_recognition(entry_id):
                    st.success("Die Erkennung wurde gelöscht.")

                st.rerun()

        with cancel_col:

            if st.button(
                "ABBRECHEN",
                key=f"{key_prefix}_cancel_{entry_id}",
                use_container_width=True
            ):

                st.session_state.pending_delete_id = None

                st.rerun()

    else:

        if st.button(
            "LÖSCHEN",
            key=f"{key_prefix}_delete_{entry_id}",
            use_container_width=True
        ):

            st.session_state.pending_delete_id = entry_id

            st.rerun()


# ============================================================
# 9. NAVIGATION
# ============================================================

def go_to(page):

    st.session_state.page = page

    st.rerun()


def open_detail(entry_id):

    st.session_state.selected_id = entry_id

    st.session_state.page = "detail"

    st.rerun()


# ============================================================
# 10. KOPFBEREICH
# ============================================================

def show_header():

    st.markdown(
        '<div class="main-title">FOR OUR FUTURE</div>',
        unsafe_allow_html=True
    )


# ============================================================
# 11. FOOTER MIT LOGO
# ============================================================

def show_footer():

    st.markdown("---")

    if LOGO_PATH.exists():

        try:

            logo = Image.open(
                LOGO_PATH
            ).convert("RGB")

            logo = logo.resize(
                (
                    logo.width * 3,
                    logo.height * 3
                ),
                Image.Resampling.LANCZOS
            )

            logo = logo.filter(
                ImageFilter.UnsharpMask(
                    radius=2,
                    percent=180,
                    threshold=3
                )
            )

            left, middle, right = st.columns([3, 2, 3])

            with middle:

                st.image(
                    logo,
                    width=180
                )

        except Exception as error:

            st.caption(
                f"Das Logo konnte nicht geladen werden: {error}"
            )

    else:

        st.caption(
            "Logo nicht gefunden. Bitte tu_es_logo.jpeg "
            "im Ordner assets ablegen."
        )


# ============================================================
# 12. STARTSEITE
# ============================================================

def show_home():

    show_header()

    st.write("")

    if BIN_IMAGE_PATH.exists():

        image_col_left, image_col_middle, image_col_right = (
            st.columns([1, 2, 1])
        )

        with image_col_middle:

            try:

                bin_image = Image.open(
                    BIN_IMAGE_PATH
                ).convert("RGB")

                st.image(
                    bin_image,
                    use_container_width=True
                )

            except Exception as error:

                st.warning(
                    f"Das Startseitenbild konnte nicht geladen werden: {error}"
                )

    else:

        st.warning(
            "Das Bild muelltonne.jpeg wurde im Ordner assets "
            "nicht gefunden."
        )

    st.write("")

    button_left, button_middle, button_right = (
        st.columns([1, 2, 1])
    )

    with button_middle:

        if st.button(
            "FOTO HOCHLADEN",
            use_container_width=True
        ):

            st.session_state.upload_results = None

            go_to("upload")

    st.markdown(
        '<div class="section-title">LETZTE ERKENNUNGEN</div>',
        unsafe_allow_html=True
    )

    history = get_history()

    if not history:

        st.info(
            "Hier erscheinen deine letzten Müll-Erkennungen."
        )

    else:

        recent_entries = history[:3]

        columns = st.columns(3)

        for index, entry in enumerate(recent_entries):

            with columns[index]:

                image_path = get_image_path(entry["image"])

                if image_path.exists():

                    st.image(
                        str(image_path),
                        use_container_width=True
                    )

                st.markdown(
                    f"**{html.escape(entry['category'])}**"
                )

                st.caption(
                    f"{entry['date']} · {entry['time']}"
                )

                if st.button(
                    "DETAILS ANSEHEN",
                    key=f"home_detail_{entry['id']}",
                    use_container_width=True
                ):

                    open_detail(entry["id"])

                show_delete_option(
                    entry["id"],
                    "home"
                )

        st.write("")

        if st.button(
            "ALLE ERKENNUNGEN ANSEHEN",
            use_container_width=True
        ):

            go_to("search")

    show_footer()


# ============================================================
# 13. FOTO-UPLOAD UND KAMERA
# ============================================================

def show_upload():

    show_header()

    if st.button(
        "← ZURÜCK",
        key="upload_back"
    ):

        go_to("home")

    st.markdown(
        '<div class="section-title">'
        'FOTO AUFNEHMEN ODER HOCHLADEN'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Du kannst ein Foto mit deiner Kamera aufnehmen oder "
        "mehrere Bilder gleichzeitig hochladen."
    )

    st.markdown("**Foto mit der Kamera aufnehmen**")

    camera_image = st.camera_input(
        "Kamera öffnen",
        key="camera_upload"
    )

    st.markdown("**Oder Bilder hochladen**")

    uploaded_images = st.file_uploader(
        "Wähle ein oder mehrere Bilder aus",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="multiple_upload"
    )

    images_to_process = []

    if camera_image is not None:

        try:

            camera_pil = Image.open(
                camera_image
            ).convert("RGB")

            images_to_process.append(
                ("Kamerafoto", camera_pil)
            )

        except Exception:

            st.error(
                "Das Kamerafoto konnte nicht geöffnet werden."
            )

    if uploaded_images:

        for uploaded_file in uploaded_images:

            try:

                pil_image = Image.open(
                    uploaded_file
                ).convert("RGB")

                images_to_process.append(
                    (uploaded_file.name, pil_image)
                )

            except Exception:

                st.warning(
                    f"Die Datei {uploaded_file.name} konnte "
                    "nicht geöffnet werden."
                )

    if images_to_process:

        st.markdown(
            '<div class="section-title">AUSGEWÄHLTE BILDER</div>',
            unsafe_allow_html=True
        )

        preview_columns = st.columns(3)

        for index, (filename, image) in enumerate(
            images_to_process
        ):

            with preview_columns[index % 3]:

                st.image(
                    image,
                    caption=filename,
                    use_container_width=True
                )

        st.write("")

        if st.button(
            "BILDER ERKENNEN",
            use_container_width=True
        ):

            try:

                results = []

                with st.spinner(
                    "Die Bilder werden analysiert ..."
                ):

                    progress = st.progress(0)

                    total = len(images_to_process)

                    for index, (filename, image) in enumerate(
                        images_to_process
                    ):

                        category, confidence, model_class = (
                            predict_image(image)
                        )

                        save_recognition(
                            image,
                            category,
                            confidence,
                            model_class
                        )

                        results.append({
                            "filename": filename,
                            "category": category,
                            "confidence": confidence,
                            "model_class": model_class
                        })

                        progress.progress(
                            (index + 1) / total
                        )

                st.session_state.upload_results = results

                st.success(
                    f"{len(results)} Bild(er) wurden "
                    "erfolgreich analysiert."
                )

            except Exception as error:

                st.session_state.upload_results = None

                st.error(
                    "Bei der Bilderkennung ist ein Fehler aufgetreten."
                )

                st.exception(error)

    # ========================================================
    # 14. ERGEBNISSE
    # ========================================================

    results = st.session_state.upload_results

    if results:

        st.markdown(
            '<div class="section-title">ERGEBNISSE</div>',
            unsafe_allow_html=True
        )

        for result in results:

            battery_warning = ""

            if result["model_class"] == "battery":

                battery_warning = (
                    "<br><strong>ACHTUNG: Batterie erkannt! "
                    "Bitte zu einer Batteriesammelstelle bringen.</strong>"
                )

            st.markdown(
                f"""
                <div class="info-box">
                    <strong>{html.escape(result['filename'])}</strong><br>
                    Erkannte Kategorie:
                    <strong>{html.escape(result['category'])}</strong><br>
                    Sicherheit:
                    {result['confidence'] * 100:.1f} %
                    {battery_warning}
                </div>
                """,
                unsafe_allow_html=True
            )

        st.write("")

        if st.button(
            "ZUR STARTSEITE",
            key="upload_results_home",
            use_container_width=True
        ):

            st.session_state.page = "home"

            st.session_state.upload_results = None

            st.session_state.pop("camera_upload", None)

            st.session_state.pop("multiple_upload", None)

            st.rerun()

    show_footer()


# ============================================================
# 15. SUCHSEITE / ERKENNUNGSVERLAUF
# ============================================================

def show_search():

    show_header()

    if st.button(
        "← ZURÜCK",
        key="search_back"
    ):

        go_to("home")

    st.markdown(
        '<div class="section-title">ERKENNUNGEN DURCHSUCHEN</div>',
        unsafe_allow_html=True
    )

    search_query = st.text_input(
        "Suche",
        placeholder="(z.B.:) Plastik",
        key="history_search_input"
    )

    history = get_history()

    query = search_query.strip().lower()

    filtered_history = []

    for entry in history:

        category = entry.get("category", "").lower()

        date = entry.get("date", "").lower()

        notes = entry.get("notes", "").lower()

        if (
            not query
            or query in category
            or query in date
            or query in notes
        ):

            filtered_history.append(entry)

    search_label = (
        search_query.upper()
        if search_query
        else "ALLE"
    )

    st.markdown(
        f'<div class="section-title">ERGEBNISSE FÜR '
        f'{html.escape(search_label)}</div>',
        unsafe_allow_html=True
    )

    if not filtered_history:

        st.info("Keine passenden Erkennungen gefunden.")

    else:

        columns_per_row = 3

        for start in range(
            0,
            len(filtered_history),
            columns_per_row
        ):

            row_entries = filtered_history[
                start:start + columns_per_row
            ]

            columns = st.columns(columns_per_row)

            for index, entry in enumerate(row_entries):

                with columns[index]:

                    image_path = get_image_path(entry["image"])

                    if image_path.exists():

                        st.image(
                            str(image_path),
                            use_container_width=True
                        )

                    st.markdown(
                        f"**{html.escape(entry['category'])}**"
                    )

                    st.caption(
                        f"{entry['date']} · {entry['time']}"
                    )

                    if st.button(
                        "DETAILS",
                        key=f"search_detail_{entry['id']}",
                        use_container_width=True
                    ):

                        open_detail(entry["id"])

                    show_delete_option(
                        entry["id"],
                        "search"
                    )

    show_footer()


# ============================================================
# 16. DETAILSEITE
# ============================================================

def show_detail():

    show_header()

    if st.button(
        "← ZURÜCK",
        key="detail_back"
    ):

        go_to("search")

    entry = get_entry_by_id(
        st.session_state.selected_id
    )

    if entry is None:

        st.error(
            "Diese Erkennung wurde nicht gefunden."
        )

        if st.button("ZUR STARTSEITE"):

            go_to("home")

        return

    image_path = get_image_path(entry["image"])

    if image_path.exists():

        image_col_left, image_col_middle, image_col_right = (
            st.columns([1, 2, 1])
        )

        with image_col_middle:

            st.image(
                str(image_path),
                use_container_width=True
            )

    st.markdown(
        '<div class="section-title">DETAILS DER ERKENNUNG</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div class="detail-row">
            <div class="detail-label">ERKANNT AM</div>
            <div class="detail-value">
                {html.escape(entry.get('date', ''))}
                ·
                {html.escape(entry.get('time', ''))}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div class="detail-row">
            <div class="detail-label">MÜLLKATEGORIE</div>
            <div class="detail-value">
                {html.escape(entry.get('category', 'Unbekannt'))}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div class="detail-row">
            <div class="detail-label">ERKENNUNGSSICHERHEIT</div>
            <div class="detail-value">
                {entry.get('confidence', 0) * 100:.1f} %
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="detail-row">'
        '<div class="detail-label">NOTIZEN</div>'
        '</div>',
        unsafe_allow_html=True
    )

    notes = st.text_area(
        "Eigene Notiz hinzufügen",
        value=entry.get("notes", ""),
        placeholder="Hier kannst du eine Notiz eintragen ...",
        key=f"notes_{entry['id']}"
    )

    if st.button(
        "NOTIZ SPEICHERN",
        use_container_width=True
    ):

        history = get_history()

        for history_entry in history:

            if history_entry["id"] == entry["id"]:

                history_entry["notes"] = notes

                break

        save_history(history)

        st.session_state.history = history

        st.success(
            "Deine Notiz wurde gespeichert."
        )

    disposal = entry.get(
        "disposal",
        get_disposal_hint(
            entry.get("category", ""),
            entry.get("model_class")
        )
    )

    st.markdown(
        f"""
        <div class="detail-row">
            <div class="detail-label">ENTSORGUNGSHINWEIS</div>
            <div class="detail-value">
                {html.escape(disposal)}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="success-row">
            <div class="detail-label">
                ✓ MÜLLKATEGORIE ZUGEORDNET
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    show_delete_option(
        entry["id"],
        "detail"
    )

    if st.button(
        "WEITERE BILDER ERKENNEN",
        use_container_width=True
    ):

        st.session_state.upload_results = None

        go_to("upload")

    if st.button(
        "ZUR STARTSEITE",
        use_container_width=True
    ):

        go_to("home")

    show_footer()


# ============================================================
# 17. APP STARTEN
# ============================================================

def main():

    page = st.session_state.page

    if page == "home":

        show_home()

    elif page == "upload":

        show_upload()

    elif page == "search":

        show_search()

    elif page == "detail":

        show_detail()

    else:

        st.session_state.page = "home"

        st.rerun()


if __name__ == "__main__":

    main()
