from pathlib import Path
from io import BytesIO
import math

import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import tensorflow as tf

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="AnemiaVisionAI",
    layout="wide"
)

st.title("AnemiaVisionAI")
st.caption("Conjunctiva Segmentation and Experimental Hb Estimation")

st.warning(
    "Research use only. This prototype is not clinically validated "
    "and cannot diagnose anemia or replace a laboratory Hb test."
)


@st.cache_resource
def load_models():
    unet = tf.keras.models.load_model(
        BASE / "models/conjunctiva_unet.keras",
        compile=False
    )

    hb_model = tf.keras.models.load_model(
        BASE / "models/hb_segmented.keras",
        compile=False
    )

    full_model = tf.keras.models.load_model(
        BASE / "models/hb_full_image.keras",
        compile=False
    )

    return unet, hb_model, full_model


st.header("Upload Photograph")

upload = st.file_uploader(
    "Choose an inner-eyelid photograph",
    type=["jpg", "jpeg", "png", "webp"]
)

confirmed = st.checkbox(
    "I confirm this photograph shows the exposed inner eyelid"
)

if upload is not None:
    try:
        if upload.size > 10 * 1024 * 1024:
            raise ValueError("Image must be under 10 MB.")

        with Image.open(BytesIO(upload.getvalue())) as im:
            if im.width * im.height > 25_000_000:
                raise ValueError("Image dimensions are too large.")

            image = ImageOps.exif_transpose(im).convert("RGB")
            image = image.resize(
                (192, 256),
                Image.Resampling.BILINEAR
            )

        st.image(
            image,
            caption="Uploaded photograph",
            width=320
        )

    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        st.error(f"Unable to open image: {exc}")
        st.stop()

    if st.button(
        "Run Segmentation Analysis",
        disabled=not confirmed
    ):
        try:
            with st.spinner("Loading models and analysing image..."):
                unet, hb_model, full_model = load_models()

                rgb = np.asarray(image, dtype=np.float32)

                probabilities = unet(
                    rgb[None] / 255.0,
                    training=False
                ).numpy()[0, :, :, 0]

                if not np.isfinite(probabilities).all():
                    raise ValueError("Invalid segmentation output.")

                mask = probabilities >= 0.5

                if not mask.any():
                    st.warning(
                        "No conjunctiva region detected. "
                        "Hb estimate unavailable."
                    )

                else:
                    segmented = (
                        rgb * mask[:, :, None]
                    ).astype(np.uint8)

                    overlay = rgb.copy()
                    overlay[mask] = (
                        0.55 * rgb[mask]
                        + 0.45 * np.array([255, 40, 60])
                    )

                    seg_input = tf.image.resize(
                        segmented[None].astype(np.float32),
                        (224, 224)
                    )

                    full_input = tf.image.resize(
                        rgb[None],
                        (224, 224)
                    )

                    hb = float(
                        hb_model(seg_input, training=False)[0, 0]
                    )

                    full_hb = float(
                        full_model(full_input, training=False)[0, 0]
                    )

                    if not all(map(math.isfinite, (hb, full_hb))):
                        raise ValueError("Invalid Hb model output.")

                    st.header("Visual Analysis")

                    col1, col2, col3 = st.columns(3)

                    col1.image(
                        mask.astype(np.uint8) * 255,
                        caption="Predicted Mask"
                    )

                    col2.image(
                        overlay.astype(np.uint8),
                        caption="Segmentation Overlay"
                    )

                    col3.image(
                        segmented,
                        caption="Segmented Image"
                    )

                    st.header("Experimental Results")

                    a, b, c = st.columns(3)

                    a.metric("Segmented Hb", f"{hb:.2f}")
                    b.metric("Full-image Hb", f"{full_hb:.2f}")
                    c.metric(
                        "Predicted Mask Area",
                        f"{mask.mean() * 100:.1f}%"
                    )

                    st.caption(
                        "Estimates use dataset Hb units. "
                        "A nonempty mask does not establish accuracy."
                    )

        except Exception as exc:
            st.error(f"Analysis could not finish: {exc}")


with st.expander("Research Models and Results"):
    st.markdown("""
### Research Models

- **U-Net** — Conjunctiva segmentation
- **MobileNetV2** — Experimental Hb estimation

### Saved Validation Results

| Model | Validation MAE |
|---|---:|
| Full image | 1.554 |
| Segmented | 1.296 |
""")

    st.caption(
        "These are saved validation results from the supplied project."
    )
