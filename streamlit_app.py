from pathlib import Path
from io import BytesIO
import math

import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import tensorflow as tf

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="AnemiaVisionAI", layout="wide")
st.title("AnemiaVisionAI")
st.caption("Research prototype · Conjunctiva segmentation and experimental Hb estimation")
st.warning("Research use only. This prototype is not clinically validated and cannot diagnose anemia or replace a laboratory haemoglobin test.")

@st.cache_resource
def load_models():
    return tuple(tf.keras.models.load_model(BASE / "models" / name, compile=False)
                 for name in ("conjunctiva_unet.keras", "hb_segmented.keras", "hb_full_image.keras"))

upload = st.file_uploader("Select an inner-eyelid photograph", type=["jpg", "jpeg", "png", "webp"])
confirmed = st.checkbox("I confirm this photo shows the exposed inner eyelid")
if upload is not None:
    try:
        if upload.size > 10 * 1024 * 1024:
            raise ValueError("Image must be under 10 MB.")
        with Image.open(BytesIO(upload.getvalue())) as im:
            if im.width * im.height > 25_000_000:
                raise ValueError("Image dimensions are too large.")
            image = ImageOps.exif_transpose(im).convert("RGB").resize((192, 256), Image.Resampling.BILINEAR)
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        st.error(f"Unable to open image. {exc}")
    else:
        st.image(image, caption="Uploaded photograph", width=320)
        if st.button("Run segmentation analysis", disabled=not confirmed):
            try:
                with st.spinner("Loading models and analysing image…"):
                    unet, hb_model, full_model = load_models()
                    rgb = np.asarray(image, dtype=np.float32)
                    probabilities = unet(rgb[None] / 255.0, training=False).numpy()[0, :, :, 0]
                    if not np.isfinite(probabilities).all():
                        raise ValueError("Invalid segmentation output")
                    mask = probabilities >= 0.5
                    if not mask.any():
                        st.warning("No conjunctiva region detected. Hb estimate unavailable.")
                    else:
                        segmented = (rgb * mask[:, :, None]).astype(np.uint8)
                        overlay = rgb.copy()
                        overlay[mask] = .55 * rgb[mask] + .45 * np.array([255, 40, 60])
                        seg_input = tf.image.resize(segmented[None].astype(np.float32), (224, 224))
                        full_input = tf.image.resize(rgb[None], (224, 224))
                        hb = float(hb_model(seg_input, training=False)[0, 0])
                        full = float(full_model(full_input, training=False)[0, 0])
                        if not all(map(math.isfinite, (hb, full))):
                            raise ValueError("Invalid Hb model output")
                        cols = st.columns(3)
                        for col, arr, label in zip(cols, [mask.astype(np.uint8)*255, overlay.astype(np.uint8), segmented],
                                                   ["Predicted mask", "Overlay", "Segmented image"]):
                            col.image(arr, caption=label)
                        a, b, c = st.columns(3)
                        a.metric("Experimental segmented Hb", f"{hb:.2f}")
                        b.metric("Full-image estimate", f"{full:.2f}")
                        c.metric("Predicted mask area", f"{mask.mean()*100:.1f}%")
                        st.caption("Estimates use dataset Hb units. A nonempty mask does not confirm a valid eye region or an accurate estimate.")
            except Exception as exc:
                st.error("Analysis could not finish. Check the app logs and model files.")
                st.exception(exc)

with st.expander("Research models and results"):
    st.write("U-Net for segmentation and MobileNetV2-based regression for Hb estimation.")
    st.write("Saved validation comparison MAE (dataset units)")
    st.table({"Model": ["Full image", "Segmented"], "Validation MAE": [1.554, 1.296]})
    st.caption("From the supplied comparison_results.csv. Validation results are not clinical validation.")
