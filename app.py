import streamlit as st
import tensorflow as tf
import numpy as np
import json
import textwrap
import html
import re
import urllib.request

from pathlib import Path
from PIL import Image
from io import BytesIO
from datetime import datetime

from utils.preprocessing import preprocess_image
from utils.recommendations import get_recommendation_details

# PDF REPORT LIBRARIES
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as PDFImage,
    Table,
    TableStyle
)


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AgroVision-AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_model.keras"
MODEL_URL = (
    "https://github.com/kodurisrujana1706/AgroVision-AI/"
    "releases/download/v1.0.0/best_model.keras"
)
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"

MODEL_ACCURACY = 87.97


# =========================================================
# 2. CUSTOM CSS
# =========================================================

def load_css():

    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #061f16, #0b2e20, #103d29);
        color: #f0fdf4;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"] {
        background: #071b14;
        border-right: 1px solid #276749;
    }

    [data-testid="stSidebar"] * {
        color: #ecfdf5;
    }

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1250px;
    }

    h1, h2, h3, h4 {
        color: #dcfce7 !important;
    }

    p {
        color: #d1fae5;
    }

    .project-title {
        text-align: center;
        font-size: 42px;
        font-weight: 800;
        color: #86efac;
        margin-bottom: 5px;
    }

    .project-subtitle {
        text-align: center;
        font-size: 19px;
        color: #d1fae5;
    }

    .project-tagline {
        text-align: center;
        color: #a7f3d0;
        margin-bottom: 35px;
    }

    .hero-card {
        background: linear-gradient(135deg, #14532d, #166534);
        border: 1px solid #22c55e;
        border-radius: 20px;
        padding: 35px;
        margin: 20px 0 30px 0;
        text-align: center;
    }

    .hero-card h2 {
        color: #dcfce7 !important;
    }

    .feature-card, .info-card, .result-card {
        background: #103b29;
        border: 1px solid #276749;
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 15px;
    }

    .feature-card {
        min-height: 180px;
    }

    .feature-card h3, .info-card h3, .result-card h3 {
        color: #86efac !important;
    }

    .section-heading {
        color: #86efac;
        font-size: 25px;
        font-weight: 700;
        margin: 25px 0 18px 0;
    }

    .stButton > button {
        background: linear-gradient(90deg, #16a34a, #22c55e);
        color: white !important;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        padding: 10px 20px;
    }

    .stButton > button:hover {
        border: 1px solid #86efac;
    }

    [data-testid="stMetric"] {
        background: #103b29;
        border: 1px solid #276749;
        padding: 15px;
        border-radius: 12px;
    }

    [data-testid="stMetricValue"] {
        color: #86efac !important;
    }

    .footer {
        text-align: center;
        color: #86a995;
        font-size: 13px;
        border-top: 1px solid #276749;
        padding-top: 20px;
        margin-top: 50px;
    }
    </style>
    """

    st.markdown(css, unsafe_allow_html=True)


load_css()


# =========================================================
# 3. HTML RENDERING HELPER
# =========================================================

def render_html(content):

    clean_html = "\n".join(
        line.strip()
        for line in content.splitlines()
        if line.strip()
    )

    st.markdown(clean_html, unsafe_allow_html=True)


def format_disease_name(disease_name):

    return str(disease_name).replace("_", " ").replace(".", " ").strip().title()


# =========================================================
# 4. PDF REPORT GENERATION
# =========================================================

def generate_pdf_report(
    disease,
    confidence,
    results,
    description,
    precautions,
    image_bytes,
    image_filename
):

    pdf_buffer = BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    story = []

    story.append(Paragraph(
        "AgroVision-AI",
        styles["Title"]
    ))

    story.append(Paragraph(
        "Smart Crop Intelligence and Disease Prediction System",
        styles["Heading2"]
    ))

    story.append(Spacer(1, 15))

    story.append(Paragraph(
        "DISEASE DETECTION REPORT",
        styles["Heading1"]
    ))

    story.append(Paragraph(
        f"Report Date: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
        styles["Normal"]
    ))

    story.append(Paragraph(
        f"Uploaded File: {html.escape(str(image_filename))}",
        styles["Normal"]
    ))

    story.append(Spacer(1, 20))

    story.append(Paragraph(
        "Uploaded Crop Leaf Image",
        styles["Heading2"]
    ))

    image_buffer = BytesIO(image_bytes)

    story.append(PDFImage(
        image_buffer,
        width=3 * inch,
        height=2.5 * inch,
        kind="proportional"
    ))

    story.append(Spacer(1, 20))

    story.append(Paragraph(
        "Prediction Result",
        styles["Heading2"]
    ))

    story.append(Paragraph(
        f"<b>Detected Condition:</b> {html.escape(str(disease))}",
        styles["Normal"]
    ))

    story.append(Paragraph(
        f"<b>Prediction Confidence:</b> {float(confidence):.2f}%",
        styles["Normal"]
    ))

    story.append(Spacer(1, 15))

    story.append(Paragraph(
        "Top 3 Predictions",
        styles["Heading2"]
    ))

    prediction_data = [
        ["Disease Name", "Confidence"]
    ]

    for result in results:

        prediction_data.append([
            format_disease_name(result["disease"]),
            f'{result["confidence"]:.2f}%'
        ])

    prediction_table = Table(
        prediction_data,
        colWidths=[280, 150]
    )

    prediction_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkgreen),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    story.append(prediction_table)

    story.append(Spacer(1, 20))

    story.append(Paragraph(
        "Disease Description",
        styles["Heading2"]
    ))

    story.append(Paragraph(
        html.escape(str(description)),
        styles["Normal"]
    ))

    story.append(Spacer(1, 15))

    story.append(Paragraph(
        "Recommended Precautions",
        styles["Heading2"]
    ))

    for precaution in precautions:

        story.append(Paragraph(
            f"&bull; {html.escape(str(precaution))}",
            styles["Normal"]
        ))

        story.append(Spacer(1, 5))

    story.append(Spacer(1, 20))

    story.append(Paragraph(
        "Note: AI predictions are estimates. Confirm important "
        "crop-health decisions with an agricultural expert.",
        styles["Italic"]
    ))

    document.build(story)

    pdf_buffer.seek(0)

    return pdf_buffer.getvalue()


# =========================================================
# 5. LOAD CNN MODEL
# =========================================================

@st.cache_resource
def load_model():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        tmp_path = MODEL_PATH.with_suffix(".keras.part")
        try:
            with st.spinner("Downloading model weights (128 MB)..."):
                urllib.request.urlretrieve(MODEL_URL, tmp_path)
            tmp_path.replace(MODEL_PATH)
        except Exception as error:
            tmp_path.unlink(missing_ok=True)
            st.error(f"Unable to download model: {error}")
            return None

    try:
        return tf.keras.models.load_model(MODEL_PATH)

    except Exception as error:
        st.error(f"Unable to load model: {error}")
        return None


# =========================================================
# 6. LOAD CLASS NAMES
# =========================================================

@st.cache_data
def load_class_names():

    if not CLASS_NAMES_PATH.exists():
        return []

    try:

        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
            class_data = json.load(file)

        if isinstance(class_data, list):
            return class_data

        if isinstance(class_data, dict):

            try:
                sorted_items = sorted(
                    class_data.items(),
                    key=lambda item: int(item[0])
                )

                return [item[1] for item in sorted_items]

            except (ValueError, TypeError):
                return list(class_data.values())

        return []

    except Exception as error:
        st.error(f"Unable to load class names: {error}")
        return []


model = load_model()
class_names = load_class_names()


# =========================================================
# 7. DISEASE INFORMATION
# =========================================================

def get_disease_details(disease_name):

    disease = disease_name.lower().replace("_", " ").replace(".", " ")

    disease_info = {

        "healthy": {
            "description": "The leaf appears healthy with no clear signs of disease.",
            "precautions": [
                "Continue regular crop monitoring.",
                "Maintain proper irrigation.",
                "Keep the field clean.",
                "Use balanced fertilizers."
            ]
        },

        "early blight": {
            "description": "Early blight is a fungal disease that can affect leaves and reduce plant health.",
            "precautions": [
                "Remove severely affected leaves.",
                "Avoid unnecessary overhead watering.",
                "Maintain proper plant spacing.",
                "Monitor plants regularly."
            ]
        },

        "late blight": {
            "description": "Late blight is a plant disease that can spread quickly in favorable conditions.",
            "precautions": [
                "Monitor leaves for new symptoms.",
                "Remove affected plant material safely.",
                "Avoid excessive leaf moisture.",
                "Seek local agricultural guidance."
            ]
        },

        "bacterial spot": {
            "description": "Bacterial spot can cause visible spots on leaves and affect plant growth.",
            "precautions": [
                "Avoid working with wet plants.",
                "Remove heavily affected leaves.",
                "Use clean gardening tools.",
                "Follow recommended crop management practices."
            ]
        },

        "leaf mold": {
            "description": "Leaf mold is commonly associated with humid conditions.",
            "precautions": [
                "Improve air circulation.",
                "Avoid excess moisture on leaves.",
                "Remove affected leaves.",
                "Monitor humidity around plants."
            ]
        },

        "septoria leaf spot": {
            "description": "Septoria leaf spot is a fungal disease that causes spots on leaves.",
            "precautions": [
                "Remove affected leaves.",
                "Keep the area around plants clean.",
                "Avoid overhead irrigation.",
                "Maintain suitable plant spacing."
            ]
        },

        "spider mites": {
            "description": "Spider mites are small pests that can damage leaves.",
            "precautions": [
                "Inspect the underside of leaves.",
                "Monitor plants regularly.",
                "Remove heavily affected leaves.",
                "Seek suitable pest management advice."
            ]
        },

        "target spot": {
            "description": "Target spot is a fungal disease that can cause circular lesions.",
            "precautions": [
                "Remove affected plant material.",
                "Improve air circulation.",
                "Avoid excess leaf moisture.",
                "Monitor nearby plants."
            ]
        },

        "yellow leaf curl virus": {
            "description": "Yellow leaf curl can cause leaf curling and yellowing.",
            "precautions": [
                "Monitor plants for symptoms.",
                "Check for insect vectors.",
                "Follow local agricultural recommendations."
            ]
        },

        "mosaic virus": {
            "description": "Mosaic virus can cause uneven leaf coloring.",
            "precautions": [
                "Monitor plants regularly.",
                "Control insect vectors using recommended practices.",
                "Clean tools between plants.",
                "Follow local agricultural guidance."
            ]
        }
    }

    for key, value in disease_info.items():

        if key in disease:
            return value

    return {
        "description": "The model has identified a possible crop condition. Confirm the result with an agricultural expert.",
        "precautions": [
            "Monitor the plant regularly.",
            "Check nearby plants for similar symptoms.",
            "Maintain proper irrigation.",
            "Seek local agricultural advice."
        ]
    }


# =========================================================
# 8. DISEASE PREDICTION FUNCTION
# =========================================================

def predict_disease(image):

    if model is None:
        st.error("Model not found. Check models/best_model.keras.")
        return None

    if not class_names:
        st.error("Class names not found. Check models/class_names.json.")
        return None

    try:

        processed_image = preprocess_image(image)
        processed_image = np.asarray(processed_image)

        if processed_image.ndim == 3:
            processed_image = np.expand_dims(processed_image, axis=0)

        predictions = model.predict(processed_image, verbose=0)

        probabilities = np.asarray(predictions[0]).flatten()

        if len(probabilities) != len(class_names):
            st.error(
                "Model outputs and class names do not match. "
                "Check class_names.json."
            )
            return None

        top_indices = np.argsort(probabilities)[::-1][:3]

        results = []

        for index in top_indices:

            results.append({
                "disease": class_names[index],
                "confidence": float(probabilities[index]) * 100
            })

        return results

    except Exception as error:
        st.error(f"Prediction error: {error}")
        return None


# =========================================================
# 9. HOME PAGE
# =========================================================

def show_home():

    render_html("""
        <div class="project-title">🌱 AgroVision-AI</div>
        <div class="project-subtitle">
            Smart Crop Intelligence and Disease Prediction System
        </div>
        <div class="project-tagline">
            Empowering Agriculture Through Artificial Intelligence
        </div>
    """)

    render_html("""
        <div class="hero-card">
            <h2>Welcome to AgroVision-AI</h2>
            <p style="color:#e2e8f0; font-size:17px; line-height:1.8;">
                An AI-powered agricultural assistance platform
                designed to support farmers through crop disease
                detection and intelligent crop recommendations.
            </p>
            <p style="color:#bbf7d0; font-size:16px; line-height:1.8;">
                Use Artificial Intelligence to understand crop
                health and make informed agricultural decisions.
            </p>
        </div>
    """)

    render_html("""
        <div class="section-heading">🚀 Our Core Features</div>
    """)

    col1, col2 = st.columns(2)

    with col1:
        render_html("""
            <div class="feature-card">
                <h3>🌿 AI Disease Detection</h3>
                <p>
                    Upload a crop leaf image and analyze its health
                    using a trained Convolutional Neural Network.
                    The system predicts the possible disease and
                    displays confidence scores.
                </p>
            </div>
        """)

    with col2:
        render_html("""
            <div class="feature-card">
                <h3>🌾 Smart Crop Recommendation</h3>
                <p>
                    Enter soil nutrient values, soil pH and rainfall
                    information to receive a suitable crop suggestion.
                </p>
            </div>
        """)

    render_html("""
        <div class="section-heading">💡 Why Choose AgroVision AI?</div>
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        render_html("""
            <div class="info-card">
                <h3>🤖 AI Powered</h3>
                <p>
                    Uses a trained deep learning model
                    for crop leaf classification.
                </p>
            </div>
        """)

    with col2:
        render_html("""
            <div class="info-card">
                <h3>⚡ Easy to Use</h3>
                <p>
                    Simple interface designed to make
                    agricultural analysis easier.
                </p>
            </div>
        """)

    with col3:
        render_html("""
            <div class="info-card">
                <h3>🌱 Agriculture Focused</h3>
                <p>
                    Supports crop health awareness and
                    informed farming decisions.
                </p>
            </div>
        """)

    render_html("""
        <div class="info-card" style="text-align:center; border-color:#22c55e;">
            <p style="margin:0; color:#86efac;">
                👈 Select <strong>Disease Detection</strong> or
                <strong>Crop Recommendation</strong> from the sidebar
                to explore the features.
            </p>
        </div>
    """)


# =========================================================
# 10. DISEASE DETECTION PAGE WITH PDF DOWNLOAD
# =========================================================

def show_disease_detection():

    st.title("🌿 AI Crop Disease Detection")

    st.write(
        "Upload a crop leaf image and analyze its health "
        "using our trained Convolutional Neural Network."
    )

    st.divider()

    st.subheader("📸 Upload Crop Leaf Image")

    uploaded_file = st.file_uploader(
        "Choose a crop leaf image",
        type=["jpg", "jpeg", "png"],
        key="disease_leaf_upload"
    )

    if uploaded_file is None:

        st.info("Please upload a JPG, JPEG or PNG crop leaf image.")

        return

    image_bytes = uploaded_file.getvalue()

    image = Image.open(BytesIO(image_bytes)).convert("RGB")

    if st.session_state.get("disease_source_image") != image_bytes:

        st.session_state.pop("disease_report_data", None)

        st.session_state["disease_source_image"] = image_bytes

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🖼️ Uploaded Leaf")

        st.image(
            image,
            caption="Your uploaded crop leaf",
            use_container_width=True
        )

    with col2:

        st.subheader("📋 Image Information")

        st.metric("Image Width", f"{image.width} px")

        st.metric("Image Height", f"{image.height} px")

        st.write(f"**Image Format:** {uploaded_file.type}")

        st.write(f"**File Name:** {uploaded_file.name}")

    st.divider()

    if st.button("🔍 Analyze Crop Image", use_container_width=True):

        with st.spinner("Analyzing crop leaf image..."):

            results = predict_disease(image)

        if not results:

            st.warning("No prediction results returned.")

            st.session_state.pop("disease_report_data", None)

        else:

            best_result = results[0]

            raw_disease = best_result["disease"]

            confidence = best_result["confidence"]

            details = get_disease_details(raw_disease)

            st.session_state["disease_report_data"] = {
                "results": results,
                "disease": raw_disease,
                "confidence": confidence,
                "details": details,
                "image_bytes": image_bytes,
                "image_filename": uploaded_file.name
            }

    report_data = st.session_state.get("disease_report_data")

    if report_data is None:
        return

    results = report_data["results"]

    raw_disease = report_data["disease"]

    clean_disease = format_disease_name(raw_disease)

    confidence = report_data["confidence"]

    details = report_data["details"]

    safe_disease = html.escape(clean_disease)

    st.success("Image analysis completed!")

    render_html(f"""
        <div style="
            background:linear-gradient(135deg,#14532d,#166534);
            border:1px solid #4ade80;
            border-radius:18px;
            padding:28px;
            margin:20px 0;
            text-align:center;
        ">
            <h3 style="color:#bbf7d0 !important;">
                🌱 DISEASE DETECTION RESULT
            </h3>

            <h2 style="color:white !important;font-size:30px;">
                {safe_disease}
            </h2>

            <p style="color:#dcfce7;">
                Prediction Confidence
            </p>

            <h1 style="color:#86efac !important;font-size:38px;">
                {confidence:.2f}%
            </h1>
        </div>
    """)

    st.progress(min(max(confidence / 100, 0.0), 1.0))

    # NEW: PREDICTION CONFIDENCE EXPLANATION

    st.info(
        "Prediction confidence represents the model's estimated "
        "confidence in its prediction. It is not the same as "
        "overall test accuracy and does not guarantee that "
        "the prediction is correct."
    )

    st.subheader("📖 About the Detected Condition")

    st.write(details["description"])

    st.subheader("🛡️ Recommended Precautions")

    for precaution in details["precautions"]:

        st.write(f"✅ {precaution}")

    st.divider()

    st.subheader("📊 Top 3 Predictions")

    for result in results:

        clean_name = format_disease_name(result["disease"])

        st.write(
            f"**{clean_name}** — "
            f'{result["confidence"]:.2f}%'
        )

        st.progress(
            min(max(result["confidence"] / 100, 0.0), 1.0)
        )

    st.caption(
        "AI predictions are estimates. Confirm important "
        "crop-health decisions with an agricultural expert."
    )

    st.divider()

    st.subheader("📄 Download Disease Detection Report")

    st.write(
        "Download a PDF report containing the uploaded leaf image, "
        "prediction results, confidence scores and precautions."
    )

    try:

        pdf_report = generate_pdf_report(
            disease=clean_disease,
            confidence=confidence,
            results=results,
            description=details["description"],
            precautions=details["precautions"],
            image_bytes=report_data["image_bytes"],
            image_filename=report_data["image_filename"]
        )

        st.download_button(
            label="📥 Download Disease Report (PDF)",
            data=pdf_report,
            file_name="AgroVision_Disease_Report.pdf",
            mime="application/pdf",
            use_container_width=True,
            key="download_disease_report"
        )

    except Exception as error:

        st.error(f"Unable to generate PDF report: {error}")

# =========================================================
# 11. CROP RECOMMENDATION PAGE
# =========================================================


def show_crop_recommendation():

    st.title("🌾 AI Crop Recommendation")

    st.write(
        "Discover suitable crop suggestions using soil nutrient "
        "and rainfall information."
    )

    st.divider()

    st.subheader("🌱 Soil Nutrient Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        nitrogen = st.number_input(
            "Nitrogen (N)",
            min_value=0.0,
            max_value=200.0,
            value=50.0,
            step=1.0
        )

    with col2:
        phosphorus = st.number_input(
            "Phosphorus (P)",
            min_value=0.0,
            max_value=200.0,
            value=50.0,
            step=1.0
        )

    with col3:
        potassium = st.number_input(
            "Potassium (K)",
            min_value=0.0,
            max_value=200.0,
            value=50.0,
            step=1.0
        )

    st.subheader("🌍 Soil and Climate Information")

    col1, col2 = st.columns(2)

    with col1:
        ph = st.number_input(
            "Soil pH",
            min_value=0.0,
            max_value=14.0,
            value=6.5,
            step=0.1
        )

    with col2:
        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            max_value=5000.0,
            value=100.0,
            step=10.0
        )

    st.divider()

    st.subheader("🔍 Input Validation")

    st.caption(
        "Check whether the entered soil and climate values "
        "are within the supported input ranges."
    )

    validation_errors = []

    if not 0 <= nitrogen <= 200:
        validation_errors.append("Nitrogen must be between 0 and 200.")

    if not 0 <= phosphorus <= 200:
        validation_errors.append("Phosphorus must be between 0 and 200.")

    if not 0 <= potassium <= 200:
        validation_errors.append("Potassium must be between 0 and 200.")

    if not 0 <= ph <= 14:
        validation_errors.append("Soil pH must be between 0 and 14.")

    if not 0 <= rainfall <= 5000:
        validation_errors.append("Rainfall must be between 0 and 5000 mm.")

    if validation_errors:
        for error in validation_errors:
            st.error("❌ " + error)
    else:
        st.success("✅ All input values are within the supported ranges.")

    st.divider()

    if st.button("🌾 Recommend Suitable Crop", use_container_width=True):

        try:

            if validation_errors:
                st.error("Please correct the invalid input values.")
                return

            with st.spinner("Analyzing soil and climate information..."):

                recommendation = get_recommendation_details(
                    nitrogen,
                    phosphorus,
                    potassium,
                    ph,
                    rainfall
                )

            if recommendation:

                crop_result = str(recommendation.get("crop", ""))

                if crop_result.startswith("Invalid"):
                    st.error(crop_result)
                    return

                if crop_result == "Consult an agricultural expert":
                    st.warning(crop_result)
                    return

                crop = html.escape(str(recommendation.get("crop", "Not available")))
                description = html.escape(str(recommendation.get("description", "No description available.")))
                season = html.escape(str(recommendation.get("season", "Not available")))
                water = html.escape(str(recommendation.get("water", "Not available")))
                soil = html.escape(str(recommendation.get("soil", "Not available")))

                render_html(f"""
                    <div class="result-card">
                        <h3>🌱 Recommended Crop</h3>
                        <h2>{crop}</h2>
                        <p>{description}</p>
                    </div>
                """)

                col1, col2, col3 = st.columns(3)

                with col1:
                    render_html(f"""
                        <div class="info-card">
                            <h3>🌤️ Season</h3>
                            <p>{season}</p>
                        </div>
                    """)

                with col2:
                    render_html(f"""
                        <div class="info-card">
                            <h3>💧 Water Requirement</h3>
                            <p>{water}</p>
                        </div>
                    """)

                with col3:
                    render_html(f"""
                        <div class="info-card">
                            <h3>🌍 Soil Type</h3>
                            <p>{soil}</p>
                        </div>
                    """)

                st.success("Crop recommendation generated successfully!")

                # NEW: WHY THIS CROP WAS RECOMMENDED

                st.subheader("💡 Why This Crop Was Recommended?")

                st.write(
                    "The recommendation is generated using the "
                    "soil nutrient and climate conditions entered above."
                )

                col1, col2 = st.columns(2)

                with col1:
                    st.write(f"🌱 **Nitrogen:** {nitrogen}")
                    st.write(f"🌱 **Phosphorus:** {phosphorus}")
                    st.write(f"🌱 **Potassium:** {potassium}")

                with col2:
                    st.write(f"🌍 **Soil pH:** {ph}")
                    st.write(f"🌧️ **Rainfall:** {rainfall} mm")

                st.info(
                    "The system uses predefined rule-based conditions "
                    "to select a suitable crop from the entered values. "
                    "This is a basic recommendation and not a guarantee "
                    "of crop suitability."
                )

                st.caption(
                    "Actual crop suitability also depends on local climate, "
                    "soil testing and farming practices."
                )

            else:
                st.warning("No crop recommendation was returned.")

        except Exception as error:
            st.error(f"Unable to generate crop recommendation: {error}")

    # VALID AND INVALID TESTING SECTION

    st.divider()

    st.subheader("🧪 Recommendation Testing")

    st.write(
        "Test the recommendation system using sample valid "
        "and invalid input values."
    )

    if st.button("▶️ Run Validation Test", use_container_width=True):

        st.markdown("### ✅ Valid Input Test")

        valid_result = get_recommendation_details(
            50, 50, 50, 6.5, 100
        )

        st.write("Sample Inputs: N=50, P=50, K=50, pH=6.5, Rainfall=100")

        st.success(
            f"Valid Test Result: {valid_result['crop']}"
        )

        st.markdown("### ❌ Invalid Input Test")

        invalid_result = get_recommendation_details(
            -10, 50, 50, 6.5, 100
        )

        st.write("Sample Inputs: N=-10, P=50, K=50, pH=6.5, Rainfall=100")

        if invalid_result["crop"] == "Invalid input values":
            st.error(
                "Invalid Test Passed: Negative nutrient value detected."
            )
        else:
            st.warning(
                "Invalid Test Failed: Expected invalid input message."
            )

# =========================================================
# 12. MODEL PERFORMANCE PAGE
# =========================================================

def show_model_performance():

    st.title("📊 Model Performance")

    st.write(
        "View the evaluation results, classification metrics "
        "and training performance of the AgroVision-AI CNN model."
    )

    st.divider()

    OUTPUT_DIR = BASE_DIR / "outputs"

    # MODEL EVALUATION METRICS

    st.subheader("🎯 Model Evaluation Metrics")

    accuracy = 87.97
    precision = 88.06
    recall = 87.97
    weighted_f1 = 87.82
    macro_f1 = 85.00
    test_images = 3109

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Test Accuracy", f"{accuracy:.2f}%")

    with col2:
        st.metric("Weighted Precision", f"{precision:.2f}%")

    with col3:
        st.metric("Weighted Recall", f"{recall:.2f}%")

    col1, col3 = st.columns(2)

    with col1:
        st.metric("Weighted F1-score", f"{weighted_f1:.2f}%")

    with col3:
        st.metric("Macro F1-score", f"{macro_f1:.2f}%")

    st.metric("Test Images", f"{test_images:,}")

    st.divider()

    # CONFUSION MATRIX

    st.subheader("🔍 Confusion Matrix")

    confusion_path = OUTPUT_DIR / "confusion_matrix.png"

    if confusion_path.exists():
        st.image(
            str(confusion_path),
            caption="CNN Model Confusion Matrix",
            use_container_width=True
        )
    else:
        st.warning("Confusion matrix image not found in outputs folder.")

    st.divider()

    # TRAINING ACCURACY

    st.subheader("📈 Training Accuracy")

    accuracy_path = OUTPUT_DIR / "training_accuracy.png"

    if accuracy_path.exists():
        st.image(
            str(accuracy_path),
            caption="Training and Validation Accuracy",
            use_container_width=True
        )
    else:
        st.warning("Training accuracy graph not found.")

    st.divider()

    # TRAINING LOSS

    st.subheader("📉 Training Loss")

    loss_path = OUTPUT_DIR / "training_loss.png"

    if loss_path.exists():
        st.image(
            str(loss_path),
            caption="Training and Validation Loss",
            use_container_width=True
        )
    else:
        st.warning("Training loss graph not found.")

    st.divider()

    # CLASSIFICATION REPORT

    st.subheader("📋 Classification Report")

    report_path = OUTPUT_DIR / "classification_report.txt"

    if report_path.exists():

        with open(report_path, "r", encoding="utf-8") as file:
            report_text = file.read()

        st.code(report_text, language="text")

    else:
        st.warning("Classification report not found.")

    st.divider()

    # TRAINING HISTORY

    st.subheader("🧠 Training History")

    history_path = OUTPUT_DIR / "training_history.json"

    if history_path.exists():

        try:

            with open(history_path, "r", encoding="utf-8") as file:
                history = json.load(file)

            st.success("Training history loaded successfully.")

            st.write(
                f"**Number of Epochs:** "
                f"{len(history.get('accuracy', []))}"
            )

        except Exception as error:

            st.error(f"Unable to read training history: {error}")

    else:
        st.warning("Training history file not found.")

    st.divider()

    st.info(
        "The disease classification system uses a Convolutional "
        "Neural Network (CNN). The crop recommendation module "
        "uses predefined rule-based conditions."
    )

# =========================================================
# 13. ABOUT PROJECT PAGE
# =========================================================

def show_about():

    st.title("📘 About AgroVision-AI")

    st.write(
        "AgroVision-AI is a smart agricultural assistance system "
        "that combines artificial intelligence and crop-related "
        "information to support farming decisions."
    )

    st.divider()

    # PROJECT OBJECTIVE

    render_html("""
        <div class="info-card">
            <h3>🎯 Project Objective</h3>
            <p>
                The main objective of AgroVision-AI is to provide
                an easy-to-use platform for crop leaf disease
                classification and crop recommendation.
            </p>
        </div>
    """)

    # TECHNOLOGIES USED

    st.subheader("🧠 Technologies Used")

    technologies = [
        ("🐍 Python", "Main programming language"),
        ("🔢 NumPy", "Numerical data processing"),
        ("🌐 Streamlit", "Web application framework"),
        ("🖼️ Pillow", "Image processing"),
        ("🧠 TensorFlow", "Deep learning framework"),
        ("📄 JSON", "Class label storage"),
        ("🔍 CNN", "Crop leaf image classification model"),
        ("📑 ReportLab", "PDF disease report generation")
    ]

    tech_columns = st.columns(4)

    for index, (technology, purpose) in enumerate(technologies):
        with tech_columns[index % 4]:
            render_html(f"""
                <div class="info-card">
                    <h3>{technology}</h3>
                    <p>{purpose}</p>
                </div>
            """)

    # MAIN MODULES

    st.subheader("⚙️ Main Modules")

    render_html("""
        <div class="feature-card">
            <h3>1. Disease Detection Module</h3>
            <p>
                Accepts a crop leaf image, preprocesses it,
                and uses a trained CNN model to predict
                the possible disease class.
            </p>
        </div>

        <div class="feature-card">
            <h3>2. Crop Recommendation Module</h3>
            <p>
                Uses soil nutrient values, soil pH and rainfall
                information to generate a suitable crop suggestion.
            </p>
        </div>

        <div class="feature-card">
            <h3>3. User Interface Module</h3>
            <p>
                Provides a simple Streamlit interface for users
                to access the project features.
            </p>
        </div>
    """)

    st.divider()

    # PROJECT ARCHITECTURE - NEW SECTION

    st.subheader("🏗️ Project Architecture")

    render_html("""
        <div class="info-card" style="text-align:center;">

            <h3>👤 USER</h3>
            <p>Uploads crop leaf image or enters soil details</p>

            <h2>⬇️</h2>

            <div class="feature-card">
                <h3>🌐 Streamlit User Interface</h3>
                <p>
                    Home | Disease Detection | Crop Recommendation
                </p>
            </div>

            <h2>⬇️</h2>

            <div style="
                display:grid;
                grid-template-columns:repeat(auto-fit,minmax(220px,1fr));
                gap:15px;
                text-align:center;
            ">

                <div class="feature-card">
                    <h3>🌿 Disease Detection</h3>
                    <p>Image Upload</p>
                    <p>⬇️</p>
                    <p>Image Preprocessing</p>
                    <p>⬇️</p>
                    <p>Trained CNN Model</p>
                    <p>⬇️</p>
                    <p>Disease Prediction</p>
                </div>

                <div class="feature-card">
                    <h3>🌾 Crop Recommendation</h3>
                    <p>Soil Nutrient Inputs</p>
                    <p>⬇️</p>
                    <p>Input Validation</p>
                    <p>⬇️</p>
                    <p>Recommendation Logic</p>
                    <p>⬇️</p>
                    <p>Crop Suggestion</p>
                </div>

            </div>

            <h2>⬇️</h2>

            <div class="feature-card">
                <h3>📊 Prediction Results</h3>
                <p>
                    Disease Details | Confidence Scores |
                    Crop Information
                </p>
            </div>

            <h2>⬇️</h2>

            <div class="feature-card">
                <h3>📄 PDF Report Generation</h3>
                <p>
                    Downloadable Disease Detection Report
                </p>
            </div>

        </div>
    """)

    st.divider()

    # MODEL INFORMATION

    st.subheader("📊 Model Information")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Model Type",
            "CNN"
        )

    with col2:
        st.metric(
            "Test Accuracy",
            f"{MODEL_ACCURACY:.2f}%"
        )

    st.caption(
        "The model achieved 89.51% test accuracy "
        "on 3,109 test images across 15 disease classes, "
        "as evaluated using test_model.py."
    )

    st.divider()

    # PROJECT TAGLINE

    render_html("""
        <div class="hero-card">
            <h2>🌱 AgroVision-AI</h2>
            <p>
                Smart Crop Intelligence and Disease Prediction System
            </p>
            <p style="color:#bbf7d0;">
                Empowering Agriculture Through Artificial Intelligence
            </p>
        </div>
    """)

# =========================================================
# 14. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div style="text-align:center; padding:15px 0;">
            <h1 style="color:#86efac; font-size:28px;">
                🌱 AgroVision-AI
            </h1>
            <p style="color:#a7f3d0; font-size:12px;">
                Smart Agricultural Intelligence
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("📌 Navigation")

    
    page = st.radio(
    "Select a Page",
    [
        "Home",
        "Disease Detection",
        "Crop Recommendation",
        "Model Performance",
        "About Project"
    ],
    label_visibility="collapsed"
)
  

    st.divider()

    st.caption("AI-Powered Agricultural Assistance")


# =========================================================
# 15. PAGE ROUTING
# =========================================================

if page == "Home":
    show_home()

elif page == "Disease Detection":
    show_disease_detection()

elif page == "Crop Recommendation":
    show_crop_recommendation()

elif page == "Model Performance":
    show_model_performance()

elif page == "About Project":
    show_about()

# =========================================================
# 16. FOOTER
# =========================================================

render_html("""
    <div class="footer">
        <p>
            🌱 AgroVision-AI |
            Smart Crop Intelligence and Disease Prediction System
        </p>
        <p>
            Empowering Agriculture Through Artificial Intelligence
        </p>
    </div>
""")

    

   
   
                
