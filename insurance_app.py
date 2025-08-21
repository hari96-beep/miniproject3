import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import mlflow.pyfunc

# -------------------------------
# Load dataset
# -------------------------------
df = pd.read_csv(r"C:\Users\vishn\OneDrive\Desktop\medical_insurance_cleaned.csv")

# -------------------------------
# Load best model from MLflow
# -------------------------------
MODEL_URI = "models:/XGBRegressor/1"
model = mlflow.pyfunc.load_model(MODEL_URI)

# Define expected features
expected_features = ["age", "sex", "bmi", "children", "smoker", "region"]

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="Medical Insurance Prediction App", layout="wide")
st.title("🏥 Medical Insurance Cost Prediction App")

# Sidebar menu
tabs = st.sidebar.radio(
    "Navigation",
    ["Introduction", "EDA - Univariate", "EDA - Bivariate", "EDA - Multivariate", "EDA - Outliers", "EDA - Correlation", "Prediction"]
)

# -------------------------------
# Introduction
# -------------------------------
if tabs == "Introduction":
    st.header("📌 Welcome to the Medical Insurance Cost Prediction App")
    st.markdown("""
    This app helps you **analyze**, **visualize**, and **predict** medical insurance charges.

    **Features:**
    - Explore the data using **EDA** sections
    - Understand trends in **charges, BMI, smoking, region**
    - Predict medical charges using ML model
    """)

# -------------------------------
# EDA - Univariate
# -------------------------------
elif tabs == "EDA - Univariate":
    st.header("📊 Univariate Analysis")

    # Charges distribution
    st.subheader("Distribution of Medical Insurance Charges")
    fig, ax = plt.subplots()
    sns.histplot(df["charges"], kde=True, ax=ax)
    st.pyplot(fig)

    # Age distribution
    st.subheader("Age Distribution")
    fig, ax = plt.subplots()
    sns.histplot(df["age"], bins=20, kde=True, ax=ax)
    st.pyplot(fig)

    # Smokers vs Non-Smokers
    st.subheader("Smokers vs Non-Smokers")
    fig, ax = plt.subplots()
    sns.countplot(x="smoker", data=df, ax=ax)
    st.pyplot(fig)

    # Average BMI
    st.subheader("Average BMI in Dataset")
    st.metric("Average BMI", round(df["bmi"].mean(), 2))

    # Regions count
    st.subheader("Policyholders by Region")
    fig, ax = plt.subplots()
    sns.countplot(x="region", data=df, ax=ax)
    st.pyplot(fig)

# -------------------------------
# EDA - Bivariate
# -------------------------------
elif tabs == "EDA - Bivariate":
    st.header("🔗 Bivariate Analysis")

    # Charges vs Age
    st.subheader("Charges vs Age")
    fig, ax = plt.subplots()
    sns.scatterplot(x="age", y="charges", data=df, ax=ax)
    st.pyplot(fig)

    # Charges vs Smoker
    st.subheader("Average Charges: Smokers vs Non-Smokers")
    fig, ax = plt.subplots()
    sns.barplot(x="smoker", y="charges", data=df, ax=ax)
    st.pyplot(fig)

    # Charges vs BMI
    st.subheader("Charges vs BMI")
    fig, ax = plt.subplots()
    sns.scatterplot(x="bmi", y="charges", data=df, ax=ax)
    st.pyplot(fig)

    # Charges vs Gender
    st.subheader("Charges by Gender")
    fig, ax = plt.subplots()
    sns.barplot(x="sex", y="charges", data=df, ax=ax)
    st.pyplot(fig)

    # Children vs Charges
    st.subheader("Children vs Charges")
    fig, ax = plt.subplots()
    sns.boxplot(x="children", y="charges", data=df, ax=ax)
    st.pyplot(fig)

# -------------------------------
# EDA - Multivariate
# -------------------------------
elif tabs == "EDA - Multivariate":
    st.header("🌐 Multivariate Analysis")

    # Smoking & Age vs Charges
    st.subheader("Impact of Smoking & Age on Charges")
    fig, ax = plt.subplots()
    sns.scatterplot(x="age", y="charges", hue="smoker", data=df, ax=ax)
    st.pyplot(fig)

    # Gender & Region vs Charges for Smokers
    st.subheader("Gender & Region Impact on Charges for Smokers")
    fig, ax = plt.subplots()
    sns.barplot(x="region", y="charges", hue="sex", data=df[df["smoker"] == 1], ax=ax)
    st.pyplot(fig)

    # Age, BMI & Smoking
    st.subheader("Age, BMI & Smoking Effect")
    fig, ax = plt.subplots()
    sns.scatterplot(x="bmi", y="charges", hue="smoker", size="age", data=df, ax=ax)
    st.pyplot(fig)

    # Obese Smokers vs Non-Obese Non-Smokers
    st.subheader("Obese Smokers vs Non-Obese Non-Smokers")
    obese = df[(df["bmi"] > 30) & (df["smoker"] == 1)]
    non_obese = df[(df["bmi"] <= 30) & (df["smoker"] == 0)]
    st.write(f"Average Charges - Obese Smokers: **${obese['charges'].mean():,.2f}**")
    st.write(f"Average Charges - Non-Obese Non-Smokers: **${non_obese['charges'].mean():,.2f}**")

# -------------------------------
# EDA - Outliers
# -------------------------------
elif tabs == "EDA - Outliers":
    st.header("⚠️ Outlier Detection")

    # Outliers in Charges
    st.subheader("Outliers in Charges")
    fig, ax = plt.subplots()
    sns.boxplot(y="charges", data=df, ax=ax)
    st.pyplot(fig)

    # Highest payers
    st.subheader("Top 5 Highest Insurance Charges")
    st.dataframe(df.nlargest(5, "charges"))

    # Extreme BMI values
    st.subheader("Extreme BMI Values")
    fig, ax = plt.subplots()
    sns.boxplot(y="bmi", data=df, ax=ax)
    st.pyplot(fig)

# -------------------------------
# EDA - Correlation
# -------------------------------
elif tabs == "EDA - Correlation":
    st.header("📈 Correlation Analysis")

    corr = df.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    st.subheader("Features Most Correlated with Charges")
    st.write(corr["charges"].sort_values(ascending=False))

# -------------------------------
# Prediction Section
# -------------------------------
elif tabs == "Prediction":
    st.header("💡 Predict Insurance Charges")

    # Inputs
    age = st.number_input("Age", 18, 100, 30)
    sex = st.selectbox("Sex", [0, 1])
    bmi = st.number_input("BMI", 10.0, 50.0, 25.0)
    children = st.number_input("Children", 0, 5, 0)
    smoker = st.selectbox("Smoker", [0, 1])
    region = st.selectbox("Region (encoded)", [0, 1, 2, 3])

    # Create DataFrame
    input_data = pd.DataFrame([[age, sex, bmi, children, smoker, region]], columns=expected_features)

    if st.button("Predict"):
        try:
            prediction = model.predict(input_data)
            st.success(f"💰 Predicted Insurance Charge: ${prediction[0]:,.2f}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
