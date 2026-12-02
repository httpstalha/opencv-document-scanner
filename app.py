"""Streamlit dashboard for the document scanner.

Upload a photo of a document — a CNIC, a utility bill, a certificate, an
admission form — and get back a flat, clean scan you can download.
"""

import base64

import cv2
import numpy as np
import streamlit as st

from docscan.enhance import MODES
from docscan.pipeline import encode_png, scan_image

st.set_page_config(page_title="Document Scanner", page_icon="📄")
st.title("📄 OpenCV Document Scanner")
st.write(
    "Photograph a document and get back a flat, clean scan — no app install, "
    "no upload to a server, everything runs locally. Handy for CNICs, bills, "
    "certificates and forms."
)

uploaded = st.file_uploader("Photo of a document", type=["png", "jpg", "jpeg", "webp"])
mode = st.selectbox(
    "Scan style",
    options=list(MODES),
    index=list(MODES).index("bw"),
    format_func=lambda m: {
        "bw": "Black & white (best for printed text)",
        "gray": "Grayscale",
        "color": "Colour",
    }[m],
)

if uploaded is not None:
    data = np.frombuffer(uploaded.read(), dtype=np.uint8)
    photo = cv2.imdecode(data, cv2.IMREAD_COLOR)
    result = scan_image(photo, mode=mode)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original photo")
        st.image(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB), use_container_width=True)
    with col2:
        st.subheader("Scanned")
        scanned = result.image
        if scanned.ndim == 2:
            st.image(scanned, use_container_width=True)
        else:
            st.image(cv2.cvtColor(scanned, cv2.COLOR_BGR2RGB), use_container_width=True)

    if result.detected:
        st.success(f"Document found — confidence {result.confidence:.0%}")
    else:
        st.warning("No document edges found — the whole photo was enhanced as-is.")
    for warning in result.warnings:
        st.warning(warning)

    st.subheader("Quality")
    st.json(result.quality)

    png_bytes = encode_png(result.image)
    st.download_button(
        "Download scan (PNG)",
        data=png_bytes,
        file_name="scan.png",
        mime="image/png",
    )
    st.caption("Tip: plain background, even light, and fill the frame with the page.")
else:
    st.info("Upload a photo to start. Or run `python -m src.cli demo` to generate a sample.")
