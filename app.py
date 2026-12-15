import streamlit as st

st.set_page_config(
    page_title="Currency Authentication System",
    page_icon="💵"
)

st.title("Indian Currency Note Authentication System")

st.write("Image-Based Currency Visual Screening")

st.warning(
    "This system performs visual reference matching only. "
    "It cannot confirm genuine or fake currency."
)

uploaded_file = st.file_uploader(
    "Upload Currency Note Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    st.image(uploaded_file, caption="Uploaded Currency Image")

    st.info("Image uploaded successfully.")
