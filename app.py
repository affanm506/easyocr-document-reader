import cv2
import numpy as np
import streamlit as st
from PIL import Image

from src.ocr_pipeline import run_pipeline


# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="EasyOCR Document Reader",
    layout="wide"
)

st.title("Multilingual Printed Document OCR — EasyOCR")

st.write(
    "Upload a printed document image and choose the preset that best matches the image type. "
    "This system is designed for printed English and Turkish text. It is not optimized for handwriting."
)


# -----------------------------
# Presets
# -----------------------------
PRESETS = {
    "Clean screenshot / PDF text": {
        "lang": "eng+tur",
        "correction": "skip_warp",
        "preprocess": "original",
        "description": "Best for screenshots, PDF exports, or very clean digital text images.",
        "tip": "Use this for Word, PDF, or screenshot tests. It should usually give the cleanest result."
    },
    "Flat phone photo of printed paper": {
        "lang": "eng+tur",
        "correction": "skip_warp",
        "preprocess": "sharpened",
        "description": "Best for a printed A4 page photographed from above.",
        "tip": "Use bright lighting, crop close to the page, and keep the phone parallel to the paper."
    },
    "Slightly tilted document photo": {
        "lang": "eng+tur",
        "correction": "auto",
        "preprocess": "sharpened",
        "description": "Tries to detect the document boundary and correct perspective.",
        "tip": "Works best when the whole page border is visible and the page is flat."
    },
    "Low contrast / gray paper": {
        "lang": "eng+tur",
        "correction": "skip_warp",
        "preprocess": "clahe_contrast",
        "description": "Best when the text looks faded or the image has weak contrast.",
        "tip": "Good for gray backgrounds, dim lighting, or faded printed text."
    },
    "Scanned black-white document": {
        "lang": "eng+tur",
        "correction": "skip_warp",
        "preprocess": "otsu_threshold",
        "description": "Best for clean scanned pages with black text on white paper.",
        "tip": "Avoid this for normal phone photos because thresholding can destroy small letters."
    },
    "Difficult phone photo experiment": {
        "lang": "eng+tur",
        "correction": "skip_warp",
        "preprocess": "auto_best",
        "description": "Tries several preprocessing methods and keeps the best OCR result.",
        "tip": "This can be slow. Use only when other presets fail."
    },
}


LANG_OPTIONS = ["eng", "tur", "eng+tur"]

CORRECTION_OPTIONS = [
    "skip_warp",
    "auto",
    "warp",
]

PREPROCESS_OPTIONS = [
    "original",
    "sharpened",
    "clahe_contrast",
    "upscaled_gray",
    "otsu_threshold",
    "adaptive_threshold",
    "auto_best",
]


# -----------------------------
# Sidebar controls
# -----------------------------
with st.sidebar:
    st.header("Recommended Presets")

    preset_name = st.selectbox(
        "Choose image type",
        list(PRESETS.keys()),
        index=1
    )

    preset = PRESETS[preset_name]

    st.info(preset["description"])
    st.caption("Tip: " + preset["tip"])

    st.divider()

    st.header("Settings")

    use_preset = st.checkbox(
        "Use recommended settings for this preset",
        value=True
    )

    if use_preset:
        lang_choice = preset["lang"]
        correction = preset["correction"]
        preprocess_mode = preset["preprocess"]

        st.write("Using:")
        st.code(
            f"Language: {lang_choice}\n"
            f"Document correction: {correction}\n"
            f"Preprocessing: {preprocess_mode}"
        )

    else:
        lang_choice = st.selectbox(
            "Language",
            LANG_OPTIONS,
            index=LANG_OPTIONS.index(preset["lang"])
        )

        correction = st.selectbox(
            "Document correction",
            CORRECTION_OPTIONS,
            index=CORRECTION_OPTIONS.index(preset["correction"])
        )

        preprocess_mode = st.selectbox(
            "Preprocessing mode",
            PREPROCESS_OPTIONS,
            index=PREPROCESS_OPTIONS.index(preset["preprocess"])
        )

    st.divider()

    st.header("Quick Guide")

    st.markdown(
        """
        **Language**
        - `eng`: English only
        - `tur`: Turkish only
        - `eng+tur`: mixed English/Turkish

        **Document correction**
        - `skip_warp`: safest for most phone photos
        - `auto`: tries original and perspective correction
        - `warp`: forces perspective correction

        **Preprocessing**
        - `original`: best for clean screenshots
        - `sharpened`: best first choice for phone photos
        - `clahe_contrast`: faded or low-contrast text
        - `upscaled_gray`: small printed text
        - `otsu_threshold`: clean scanned pages
        - `adaptive_threshold`: uneven lighting, experimental
        - `auto_best`: slower, tries multiple modes
        """
    )


# -----------------------------
# Main instructions
# -----------------------------
st.subheader("Before uploading")

st.markdown(
    """
    For best results, use **printed text**. Phone photos work best when the page is flat, well-lit, and cropped close.

    **Works well with:** screenshots, scanned documents, PDF page images, and flat printed A4 paper photos.  
    **Usually works poorly with:** handwriting, curved book pages, shadows, blur, and very small text.
    """
)


uploaded = st.file_uploader(
    "Upload a printed document image",
    type=["png", "jpg", "jpeg", "bmp", "webp"]
)


if uploaded is None:
    st.info("Upload an image to start OCR.")
    st.stop()


# -----------------------------
# Load image
# -----------------------------
pil_img = Image.open(uploaded).convert("RGB")
rgb = np.array(pil_img)
bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# Warn about huge phone images
height, width = rgb.shape[:2]

if max(height, width) > 2500:
    st.warning(
        "This is a large phone image. Processing may be slower. "
        "For better results, crop closer to the document or text before uploading."
    )


# -----------------------------
# Show selected configuration
# -----------------------------
st.subheader("Selected OCR Configuration")

config_col1, config_col2, config_col3, config_col4 = st.columns(4)

config_col1.metric("Preset", preset_name)
config_col2.metric("Language", lang_choice)
config_col3.metric("Correction", correction)
config_col4.metric("Preprocessing", preprocess_mode)


# -----------------------------
# Run OCR
# -----------------------------
run_button = st.button("Run OCR", type="primary")

if not run_button:
    st.image(rgb, caption="Uploaded image preview", use_container_width=True)
    st.stop()


with st.spinner("Processing image. The first EasyOCR run may take longer while models load..."):
    result = run_pipeline(
        bgr,
        lang=lang_choice,
        correction=correction,
        preprocess_mode=preprocess_mode,
    )


# -----------------------------
# Results
# -----------------------------
st.subheader("OCR Result")

r1, r2, r3 = st.columns(3)

r1.metric("Average confidence", f"{result.confidence:.1f}%")
r2.metric("Preprocessing used", result.mode_used)
r3.metric("Correction used", result.corrected_used)


if result.confidence < 30:
    st.error(
        "Low confidence result. Try a cleaner or more closely cropped image. "
        "For phone photos, try the 'Flat phone photo of printed paper' preset."
    )
elif result.confidence < 55:
    st.warning(
        "Medium or low confidence. The result may contain mistakes. "
        "Try another preset or crop the image closer to the text."
    )
else:
    st.success("OCR confidence looks reasonable. Review the text for small errors.")


st.text_area(
    "Recognized text",
    result.text,
    height=300
)


# -----------------------------
# Image previews
# -----------------------------
st.subheader("Image Processing Preview")

col1, col2 = st.columns(2)

with col1:
    st.caption("Original uploaded image")
    st.image(rgb, use_container_width=True)

with col2:
    st.caption("Image sent to OCR after preprocessing")
    processed = result.images.get("processed_for_ocr")

    if processed is not None:
        if processed.ndim == 2:
            st.image(processed, use_container_width=True, clamp=True)
        else:
            st.image(
                cv2.cvtColor(processed, cv2.COLOR_BGR2RGB),
                use_container_width=True
            )
    else:
        st.write("No processed image available.")


# -----------------------------
# Debug section
# -----------------------------
with st.expander("Document boundary / perspective correction debug"):
    st.write(
        "This preview only changes when document correction is set to `auto` or `warp` "
        "and a clear page boundary is detected. If `skip_warp` is selected, or if the page "
        "edges are unclear, this may look similar to the original image."
    )

    boundary = result.images.get("document_boundary")

    if boundary is not None:
        st.image(
            cv2.cvtColor(boundary, cv2.COLOR_BGR2RGB),
            use_container_width=True
        )
    else:
        st.write("No boundary debug image available.")