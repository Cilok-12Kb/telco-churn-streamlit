import streamlit as st
import pandas as pd
import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# =====================================================
# CUSTOM TRANSFORMER (WAJIB ADA KARENA ADA DI MODEL)
# =====================================================
class IQRCapper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.Q1 = X.quantile(0.25)
        self.Q3 = X.quantile(0.75)
        self.IQR = self.Q3 - self.Q1
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        lower = self.Q1 - 1.5 * self.IQR
        upper = self.Q3 + 1.5 * self.IQR
        return X.clip(lower=lower, upper=upper, axis=1)

# =========================
# KONFIGURASI HALAMAN
# =========================
st.set_page_config(
    page_title="Telco Customer Churn Prediction",
    page_icon="📉",
    layout="centered"
)

st.title("📊 Telco Customer Churn Prediction")
st.write(
    "Aplikasi ini memprediksi **kemungkinan pelanggan berhenti (churn)** "
    "menggunakan model Machine Learning."
)

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    return joblib.load("best_churn_model.joblib")

model = load_model()

# =========================
# FORM INPUT
# =========================
st.header("📝 Input Data Pelanggan")

with st.form("churn_form"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (bulan)", min_value=0, max_value=100, value=12)

    with col2:
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    monthly = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
    total = st.number_input("Total Charges", min_value=0.0, value=800.0)

    submitted = st.form_submit_button("🔮 Prediksi Churn")

# =========================
# PROSES PREDIKSI
# =========================
if submitted:
    input_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": contract,
        "PaperlessBilling": "Yes",
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("📌 Hasil Prediksi")

    if prediction == "Yes":
        st.error("⚠️ Pelanggan **BERPOTENSI CHURN**")
    else:
        st.success("✅ Pelanggan **TIDAK CHURN**")

    st.metric(
        label="Probabilitas Churn",
        value=f"{probability * 100:.2f}%"
    )

    st.progress(int(probability * 100))

# =========================
# PENJELASAN FITUR
# =========================
with st.expander("ℹ️ Penjelasan Fitur"):
    st.markdown("""
    - **Tenure**: Lama berlangganan (bulan)
    - **Contract**: Jenis kontrak pelanggan
    - **Monthly Charges**: Biaya bulanan
    - **Internet Service**: Jenis layanan internet
    - **Payment Method**: Metode pembayaran
    """)

st.caption("📚 Model: Machine Learning (Pipeline + Hyperparameter Tuning)")
