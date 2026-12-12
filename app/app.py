import streamlit as st
from PIL import Image

st.set_page_config(page_title="Dental Radiograph Analysis")
st.title("Dental Radiograph Analysis")
st.caption("Educational and research prototype. Not a diagnostic system.")
st.warning("Development scaffold: model integration is pending. No predictions are generated.")
task = st.selectbox("Task", ["Classification", "Object detection", "Segmentation"])
st.caption("Classification requires a compatible lesion/tooth crop; detection and segmentation require a full radiograph.")
upload = st.file_uploader("Upload image", type=["png", "jpg", "jpeg"])
if upload is not None:
    if upload.size > 10 * 1024 * 1024:
        st.error("Image exceeds 10 MB.")
    else:
        try:
            with Image.open(upload) as im:
                if im.width * im.height > 20_000_000 or im.format not in ("PNG", "JPEG"):
                    raise ValueError("Unsupported image")
                st.image(im.copy(), caption="Uploaded image")
        except Exception:
            st.error("Invalid or unsupported image.")
