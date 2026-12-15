import streamlit as st
import cv2
import numpy as np
import pandas as pd
import os
import zipfile

from pathlib import Path

st.set_page_config(
    page_title="Currency Authentication System",
    page_icon="💵",
    layout="wide"
)

st.title("Indian Currency Note Authentication System")
st.write("Image-Based Currency Visual Screening")

st.warning(
    "This system performs visual reference matching only. "
    "It cannot confirm genuine or fake currency."
)

# ------------------------------------------
# STEP 1: Extract Reference ZIP
# ------------------------------------------

BASE_DIR = Path(__file__).parent
ZIP_PATH = BASE_DIR / "Reference_Optimized.zip"
REFERENCE_ROOT = BASE_DIR / "Reference_Optimized"

if not REFERENCE_ROOT.exists():

    if ZIP_PATH.exists():

        with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
            zip_ref.extractall(REFERENCE_ROOT)

    else:
        st.error("Reference_Optimized.zip not found in repository.")
        st.stop()

# ------------------------------------------
# STEP 2: Upload Image
# ------------------------------------------

uploaded_file = st.file_uploader(
    "Upload Currency Note Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image is None:
        st.error("Unable to read uploaded image.")
        st.stop()

    st.image(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        caption="Uploaded Currency Image",
        use_container_width=True
    )

    if st.button("Analyze Currency Note"):

        with st.spinner("Analyzing currency image..."):

            orb = cv2.ORB_create(nfeatures=2000)
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

            gray = cv2.cvtColor(
                image, cv2.COLOR_BGR2GRAY
            )

            input_kp, input_des = orb.detectAndCompute(
                gray, None
            )

            results = []

            if input_des is not None:

                for denomination in [
                    "10", "20", "50",
                    "100", "200", "500"
                ]:

                    for side in ["Front", "Back"]:

                        ref_file = (
                            REFERENCE_ROOT
                            / denomination
                            / side
                            / f"reference_{denomination}_{side.lower()}.jpg"
                        )

                        if not ref_file.exists():
                            continue

                        ref_image = cv2.imread(str(ref_file))

                        if ref_image is None:
                            continue

                        ref_gray = cv2.cvtColor(
                            ref_image, cv2.COLOR_BGR2GRAY
                        )

                        ref_kp, ref_des = orb.detectAndCompute(
                            ref_gray, None
                        )

                        if ref_des is None:
                            continue

                        matches = matcher.knnMatch(
                            ref_des, input_des, k=2
                        )

                        good = [
                            m for pair in matches
                            if len(pair) == 2
                            for m, n in [pair]
                            if m.distance < 0.75 * n.distance
                        ]

                        inliers = 0

                        if len(good) >= 4:

                            src = np.float32([
                                ref_kp[m.queryIdx].pt
                                for m in good
                            ]).reshape(-1, 1, 2)

                            dst = np.float32([
                                input_kp[m.trainIdx].pt
                                for m in good
                            ]).reshape(-1, 1, 2)

                            H, mask = cv2.findHomography(
                                src,
                                dst,
                                cv2.RANSAC,
                                5.0
                            )

                            if mask is not None:
                                inliers = int(mask.sum())

                        results.append({
                            "Denomination": denomination,
                            "Side": side,
                            "Good Matches": len(good),
                            "RANSAC Inliers": inliers
                        })

            # ----------------------------------
            # STEP 3: Display Results
            # ----------------------------------

            if results:

                df = pd.DataFrame(results)

                df = df.sort_values(
                    by=["RANSAC Inliers", "Good Matches"],
                    ascending=False
                )

                best = df.iloc[0]

                st.subheader("Analysis Results")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Best Visual Match",
                    "₹" + str(best["Denomination"])
                )

                col2.metric(
                    "Matching Side",
                    str(best["Side"])
                )

                col3.metric(
                    "RANSAC Inliers",
                    int(best["RANSAC Inliers"])
                )

                st.subheader("Reference Matching Report")

                st.dataframe(
                    df.head(6),
                    use_container_width=True
                )
# ==========================================
# CODE 71: Download Analysis Report
# ==========================================

                csv_data = df.to_csv(index=False).encode("utf-8")

                st.download_button(
                label="Download Analysis Report (CSV)",
                data=csv_data,
                file_name="Currency_Analysis_Report.csv",
                mime="text/csv"
                )
# ==========================================
# CODE 73: Visual Matching Status
# ==========================================

                if int(best["RANSAC Inliers"]) >= 10:
                    st.success("VISUAL REFERENCE MATCH FOUND")
                else:
                    st.warning("WEAK VISUAL MATCH")
                    
                st.error("AUTHENTICITY: INCONCLUSIVE")

                st.info(
                    "Visual feature matching cannot independently "
                    "verify whether a currency note is genuine or fake."
                )

            else:
                st.warning(
                    "No reference features could be matched."
                )

        st.success("Image analysis completed.")
        st.divider()

st.header("About the Project")

st.write("""
This project presents an image-based currency visual
screening system using computer vision techniques.

The system compares an uploaded currency note image
with stored reference images to identify the closest
visual denomination and note side.
""")

st.subheader("Techniques Used")

st.markdown("""
- Image Preprocessing
- Grayscale Conversion
- ORB Feature Extraction
- Brute Force Feature Matching
- RANSAC Homography Estimation
- Visual Reference Comparison
""")

st.subheader("System Limitation")

st.info("""
This system is an experimental visual screening tool.
It cannot independently confirm genuine or counterfeit
currency from an ordinary image.
""")
