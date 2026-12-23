import io
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import streamlit as st

from oncovision.model_utils import load_artifacts, artifacts_exist
from oncovision.pdf_parser import extract_blood_markers
from oncovision.config import CANCER_TYPES


# -----------------------------
#   SYMPTOM DATA
# -----------------------------
CANCER_SYMPTOMS = {
    "Colorectal cancer": [
        "Changes in bowel habits",
        "Blood in stool",
        "Abdominal discomfort",
        "Unexplained weight loss"
    ],
    "Liver cancer": [
        "Weight loss",
        "Upper abdominal pain",
        "Nausea",
        "Jaundice"
    ],
    "Lung cancer": [
        "Persistent cough",
        "Coughing blood",
        "Shortness of breath",
        "Chest pain"
    ],
    "Breast cancer": [
        "Lump in breast",
        "Breast shape changes",
        "Skin dimpling",
        "Nipple discharge"
    ],
    "Leukemia": [
        "Frequent infections",
        "Easy bruising",
        "Fatigue",
        "Swollen lymph nodes"
    ]
}


# -----------------------------
#   DARK MODE
# -----------------------------
def apply_dark_mode(enabled: bool):
    if enabled:
        st.markdown(
            """
            <style>
            body { background-color: #0e1117; color: #e0e0e0; }
            .stApp { background-color: #0e1117; }
            </style>
            """,
            unsafe_allow_html=True
        )


# -----------------------------
#   TITLE
# -----------------------------
def render_title():
    st.markdown(
        """
        <h1 style='text-align:center; color:#2c3e50;'>OncoVision – AI Blood Pattern Screening</h1>
        <p style='text-align:center; color:#7f8c8d;'>Research-only prototype. Not medical advice.</p>
        """,
        unsafe_allow_html=True
    )


# -----------------------------
#   GAUGE CHART
# -----------------------------
def build_gauge(risk: float, label: str):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk * 100,
            title={"text": f"{label} (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#e74c3c" if risk >= 0.5 else "#f1c40f"},
                "steps": [
                    {"range": [0, 30], "color": "#2ecc71"},
                    {"range": [30, 60], "color": "#f1c40f"},
                    {"range": [60, 100], "color": "#e74c3c"},
                ],
            },
        )
    )
    fig.update_layout(height=300)
    return fig


# -----------------------------
#   PDF REPORT GENERATION
# -----------------------------
def generate_pdf(extracted, class_names, probs, top_cancer, top_risk):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter

    y = height - 50
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, "OncoVision – Blood Pattern Report")
    y -= 30

    c.setFont("Helvetica", 10)
    c.drawString(50, y, f"Generated: {datetime.utcnow().isoformat()} UTC")
    y -= 30

    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, f"Top pattern: {top_cancer} ({top_risk*100:.1f}%)")
    y -= 30

    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Risk distribution:")
    y -= 20

    c.setFont("Helvetica", 10)
    for cls, p in zip(class_names, probs):
        c.drawString(70, y, f"{cls}: {p*100:.1f}%")
        y -= 15

    y -= 20
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Extracted markers:")
    y -= 20

    c.setFont("Helvetica", 10)
    for name, val in extracted.items():
        c.drawString(70, y, f"{name}: {val}")
        y -= 15

    c.save()
    buffer.seek(0)
    return buffer


# -----------------------------
#   MAIN APP
# -----------------------------
def main():
    st.set_page_config(page_title="OncoVision", layout="centered")

    st.sidebar.title("OncoVision")
    page = st.sidebar.radio("Navigate", ["Analyze PDF", "Model Status", "Symptoms", "History"])
    dark = st.sidebar.toggle("Dark mode", value=False)

    apply_dark_mode(dark)
    render_title()

    if "history" not in st.session_state:
        st.session_state["history"] = []

    # -------------------------
    #   MODEL STATUS
    # -------------------------
    if page == "Model Status":
        if artifacts_exist():
            model, scaler_pipeline, meta = load_artifacts()
            st.success("Model loaded successfully.")
            st.write("Features:", len(meta["feature_names"]))
            st.write("Classes:", meta["class_names"])
        else:
            st.error("Model not found. Run training first.")
        return

    # -------------------------
    #   SYMPTOMS
    # -------------------------
    if page == "Symptoms":
        for cancer in CANCER_TYPES:
            with st.expander(cancer):
                for s in CANCER_SYMPTOMS[cancer]:
                    st.write("- " + s)
        return

    # -------------------------
    #   HISTORY
    # -------------------------
    if page == "History":
        if not st.session_state["history"]:
            st.info("No analyses yet.")
        else:
            st.dataframe(pd.DataFrame(st.session_state["history"]))
        return

    # -------------------------
    #   ANALYZE PDF
    # -------------------------
    uploaded = st.file_uploader("Upload blood report PDF", type=["pdf"])
    analyze = st.button("Analyze")

    if not artifacts_exist():
        st.error("Model not found. Train it first.")
        return

    model, scaler_pipeline, meta = load_artifacts()

    if uploaded and analyze:
        try:
            extracted = extract_blood_markers(uploaded)
            st.write("Extracted markers:")
            st.dataframe(extracted.to_frame("Value"))

            feature_names = meta["feature_names"]
            class_names = meta["class_names"]

            # Align features
            X = pd.DataFrame([[extracted.get(f, np.nan) for f in feature_names]], columns=feature_names)

            imputer, scaler = scaler_pipeline
            X_scaled = scaler.transform(imputer.transform(X))

            # Predict
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_scaled)[0]
            else:
                pred = model.predict(X_scaled)[0]
                probs = np.zeros(len(class_names))
                probs[int(pred)] = 1.0

            top_idx = int(np.argmax(probs))
            top_cancer = class_names[top_idx]
            top_risk = float(probs[top_idx])

            st.markdown(f"### Top pattern: **{top_cancer}** ({top_risk:.2%})")
            st.plotly_chart(build_gauge(top_risk, top_cancer))

            st.bar_chart(pd.DataFrame({"Risk": probs}, index=class_names))

            # Save history
            st.session_state["history"].append({
                "Timestamp": datetime.utcnow().isoformat(),
                "Top cancer": top_cancer,
                "Risk (%)": round(top_risk * 100, 2)
            })

            # PDF download
            pdf = generate_pdf(extracted, class_names, probs, top_cancer, top_risk)
            st.download_button("Download PDF Report", pdf, "OncoVision_Report.pdf", "application/pdf")

        except Exception as e:
            st.error(f"Error: {e}")


if __name__ == "__main__":
    main()