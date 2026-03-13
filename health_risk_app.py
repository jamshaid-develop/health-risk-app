import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

# ─── Files Load ───────────────────────────────
df = pd.read_csv('Health_Risk_Dataset.csv')

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('le_consciousness.pkl', 'rb') as f:
    le = pickle.load(f)

with open('le_target.pkl', 'rb') as f:
    le_target = pickle.load(f)

# ─── Navigation Bar ───────────────────────────
st.sidebar.title("🏥 Health Risk App")
page = st.sidebar.radio("Navigation", [
    "🏠 Home",
    "📋 Dataset Overview",
    "🧹 Data Cleaning",
    "📊 Visualizations",
    "💡 Insights",
    "🤖 Predict Risk"
])

# ─── Page 1: Home ─────────────────────────────
if page == "🏠 Home":
    st.title("🏥 Health Risk Prediction App")
    st.write("""
    Welcome! This app predicts patient risk level
    based on health indicators.
    """)
    st.info("""
    **Dataset Info:**
    - 1000 Patients
    - 10 Features
    - Target: Risk Level (Normal, Low, Medium, High)
    """)

# ─── Page 2: Dataset Overview ─────────────────
elif page == "📋 Dataset Overview":
    st.title("📋 Dataset Overview")

    st.subheader("First 5 Rows")
    st.dataframe(df.head())

    st.subheader("Shape")
    st.write(f"Rows: {df.shape[0]}  |  Columns: {df.shape[1]}")

    st.subheader("Data Types")
    st.dataframe(df.dtypes.astype(str))

    st.subheader("Statistical Summary")
    st.dataframe(df.describe())

# ─── Page 3: Data Cleaning ────────────────────
elif page == "🧹 Data Cleaning":
    st.title("🧹 Data Cleaning")

    st.subheader("Missing Values")
    st.dataframe(df.isnull().sum().rename("Missing Count"))

    st.subheader("Duplicate Rows")
    st.write(f"Total Duplicates: {df.duplicated().sum()}")

    st.subheader("Data Types")
    st.dataframe(df.dtypes.astype(str))

# ─── Page 4: Visualizations ───────────────────
elif page == "📊 Visualizations":
    st.title("📊 Visualizations")

    # Risk Level Distribution
    st.subheader("Risk Level Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x='Risk_Level', data=df, palette='Set2', ax=ax)
    st.pyplot(fig)

    # Histogram
    st.subheader("Features Distribution")
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    numerical_cols = ['Respiratory_Rate', 'Oxygen_Saturation',
                      'Systolic_BP', 'Heart_Rate', 'Temperature']
    for i, col in enumerate(numerical_cols):
        axes[i//3][i%3].hist(df[col], bins=20,
                              color='steelblue', edgecolor='black')
        axes[i//3][i%3].set_title(col)
    axes[1][2].axis('off')
    plt.tight_layout()
    st.pyplot(fig)

    # Correlation Heatmap
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(numeric_only=True),
                annot=True, cmap='coolwarm', fmt='.2f', ax=ax)
    st.pyplot(fig)

    # Boxplot
    st.subheader("Risk Level vs Heart Rate")
    fig, ax = plt.subplots()
    sns.boxplot(x='Risk_Level', y='Heart_Rate', data=df,
                palette='Set3', ax=ax)
    st.pyplot(fig)

# ─── Page 5: Insights ─────────────────────────
elif page == "💡 Insights":
    st.title("💡 Key Insights")

    st.success("✅ Dataset bilkul clean hai — 0 missing values")
    st.warning("⚠️ Medium Risk patients sabse zyada hain (Class Imbalance)")
    st.info("📊 Heart Rate aur Systolic BP High Risk mein zyada hain")
    st.info("📊 Oxygen Saturation Low hone par Risk zyada hota hai")

# ─── Page 6: Predict Risk ─────────────────────
elif page == "🤖 Predict Risk":
    st.title("🤖 Predict Patient Risk Level")

    col1, col2 = st.columns(2)

    with col1:
        respiratory_rate  = st.slider("Respiratory Rate",  12, 40, 20)
        oxygen_saturation = st.slider("Oxygen Saturation", 74, 100, 95)
        o2_scale          = st.slider("O2 Scale",          1, 2, 1)
        systolic_bp       = st.slider("Systolic BP",       50, 146, 110)

    with col2:
        heart_rate    = st.slider("Heart Rate",   60, 163, 90)
        temperature   = st.slider("Temperature",  35.6, 41.8, 37.5)
        on_oxygen     = st.selectbox("On Oxygen", [0, 1],
                                      format_func=lambda x: "Yes" if x == 1 else "No")
        consciousness = st.selectbox("Consciousness",
                                      le.classes_.tolist())

    if st.button("🔍 Predict"):
        consciousness_encoded = le.transform([consciousness])[0]

        input_data = np.array([[respiratory_rate, oxygen_saturation,
                                 o2_scale, systolic_bp, heart_rate,
                                 temperature, consciousness_encoded,
                                 on_oxygen]])

        prediction = model.predict(input_data)
        result = le_target.inverse_transform(prediction)[0]

        if result == 'High':
            st.error(f"🔴 Risk Level: {result}")
        elif result == 'Medium':
            st.warning(f"🟡 Risk Level: {result}")
        elif result == 'Low':
            st.info(f"🔵 Risk Level: {result}")
        else:
            st.success(f"🟢 Risk Level: {result}")