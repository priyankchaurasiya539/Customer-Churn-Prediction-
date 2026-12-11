import joblib
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

# 1. Page Configuration (MUST be the first Streamlit command!)
st.set_page_config(
    page_title="ChurnAI | Neural Retention Engine",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Custom High-Tech Dark Glassmorphism CSS
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #0f172a 0%, #060913 60%, #02040a 100%);
        color: #e2e8f0;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.16), rgba(6, 182, 212, 0.10));
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 20px;
        box-shadow: 0 0 25px rgba(6, 182, 212, 0.12);
    }
    .hero-badge {
        display: inline-block;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 1px;
        color: #22d3ee;
        background: rgba(34, 211, 238, 0.12);
        border: 1px solid rgba(34, 211, 238, 0.35);
        padding: 4px 10px;
        border-radius: 999px;
        margin-bottom: 8px;
    }
    .glass-panel {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 18px;
        backdrop-filter: blur(10px);
    }
    .risk-high {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.22), rgba(127, 29, 29, 0.25));
        border: 1px solid rgba(248, 113, 113, 0.55);
        border-radius: 14px;
        padding: 18px;
        box-shadow: 0 0 24px rgba(239, 68, 68, 0.18);
    }
    .risk-low {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.20), rgba(6, 78, 59, 0.25));
        border: 1px solid rgba(52, 211, 153, 0.55);
        border-radius: 14px;
        padding: 18px;
        box-shadow: 0 0 24px rgba(16, 185, 129, 0.15);
    }
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #06b6d4, #6366f1);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.2rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        box-shadow: 0 0 18px rgba(99, 102, 241, 0.4);
    }
    div.stButton > button:first-child:hover {
        box-shadow: 0 0 26px rgba(34, 211, 238, 0.65);
        transform: translateY(-1px);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# 3. Define Exact ANN Architecture
class ChurnANN(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x)

# 4. Load Saved Preprocessor, Column Order, and PyTorch Weights
@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load("Models/preprocessor.pkl")
    feature_columns = joblib.load("Models/feature_columns.pkl")

    input_dim = len(preprocessor.get_feature_names_out())
    model = ChurnANN(input_features=input_dim)
    model.load_state_dict(torch.load("Models/churn_ann.pth", weights_only=True))
    model.eval()

    return preprocessor, feature_columns, model

preprocessor, feature_columns, model = load_artifacts()

# 5. Sidebar: Model Telemetry & Threshold Control
with st.sidebar:
    st.markdown("## ⚡ ChurnAI Telemetry")
    st.caption("PyTorch Deep Learning Engine")
    st.divider()

    threshold = st.slider(
        "Decision Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.30,
        step=0.05,
        help="Lower threshold catches more churners (higher Recall).",
    )

    st.divider()
    st.markdown("**Architecture**")
    st.code("Input (45) → 64 (ReLU)\n→ 32 (ReLU) → 1 (Logit)", language="text")

    c1, c2 = st.columns(2)
    c1.metric("ROC-AUC", "0.8447")
    c2.metric("Recall @0.30", "72.2%")

# 6. Hero Header Banner
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">⚡ PYTORCH NEURAL NETWORK • LIVE INFERENCE</div>
        <h1 style="margin:0; font-size:2rem; color:#f8fafc;">Telecom Customer Churn Command Center</h1>
        <p style="margin:6px 0 0 0; color:#94a3b8;">
            Configure customer attributes on the left and run real-time neural risk scoring on the right.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# 7. Main Split Layout: Left = Inputs | Right = AI Prediction Panel
left_col, right_col = st.columns([1.35, 1], gap="large")

with left_col:
    st.subheader("🎛️ Customer Telemetry Input")
    tab1, tab2, tab3 = st.tabs(["👤 Profile & Tenure", "📡 Telecom Services", "💳 Billing & Contract"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
        with c2:
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (Months with Company)", min_value=0, max_value=72, value=12)

    with tab2:
        c1, c2, c3 = st.columns(3)
        with c1:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        with c2:
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        with c3:
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
        with c2:
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=75.0)
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=15000.0, value=900.0)

    st.write("")
    predict_clicked = st.button("⚡ RUN NEURAL CHURN ANALYSIS", use_container_width=True)

with right_col:
    st.subheader("🧠 AI Risk Assessment")

    if predict_clicked:
        senior_val = 1 if senior_citizen == "Yes" else 0

        user_data = {
            "gender": gender,
            "SeniorCitizen": senior_val,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        input_df = pd.DataFrame([user_data])[feature_columns]
        processed_input = preprocessor.transform(input_df)
        input_tensor = torch.tensor(processed_input, dtype=torch.float32)

        with torch.no_grad():
            logit = model(input_tensor).item()
            prob = torch.sigmoid(torch.tensor(logit)).item()

        is_churn = prob >= threshold
        status_class = "risk-high" if is_churn else "risk-low"
        status_label = "🚨 HIGH CHURN RISK" if is_churn else "✅ LOW CHURN RISK (RETAINED)"
        action_text = (
            "Trigger retention workflow: offer 1-year contract discount or free Tech Support."
            if is_churn
            else "Customer looks stable. No immediate retention intervention required."
        )

        st.markdown(
            f"""
            <div class="{status_class}">
                <div style="font-size:13px; letter-spacing:1px; opacity:0.85;">NEURAL VERDICT</div>
                <h2 style="margin:4px 0 10px 0;">{status_label}</h2>
                <div style="font-size:36px; font-weight:700;">{prob * 100:.2f}%</div>
                <div style="font-size:13px; opacity:0.85;">Predicted Churn Probability (Threshold: {threshold*100:.0f}%)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")
        st.progress(min(max(prob, 0.0), 1.0))

        m1, m2 = st.columns(2)
        m1.metric("Raw Logit Score", f"{logit:+.3f}")
        m2.metric("Active Cutoff", f"{threshold:.2f}")

        st.info(f"**Recommended Action:** {action_text}")

        # Highlight common churn signals from the inputs
        signals = []
        if contract == "Month-to-month":
            signals.append("Month-to-month contract (no lock-in)")
        if tenure < 12:
            signals.append(f"New customer (tenure = {tenure} months)")
        if internet_service == "Fiber optic":
            signals.append("Fiber optic user (higher churn segment)")
        if payment_method == "Electronic check":
            signals.append("Electronic check payment")
        if online_security == "No" or tech_support == "No":
            signals.append("Missing Online Security / Tech Support")

        if signals:
            st.markdown("**Detected Risk Signals:**")
            for s in signals:
                st.markdown(f"- ⚠️ {s}")
    else:
        st.markdown(
            """
            <div class="glass-panel">
                <h4 style="margin-top:0; color:#38bdf8;">Awaiting Telemetry Input...</h4>
                <p style="color:#94a3b8; margin-bottom:0;">
                    Adjust the customer profile across the three tabs on the left and click
                    <strong>⚡ RUN NEURAL CHURN ANALYSIS</strong> to compute live probabilities from your trained PyTorch ANN.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )