# app.py
# Employee Salary Prediction | Streamlit
# Run: streamlit run app.py
#
# Keep salary_prediction.pkl and (optionally) employee_salary_dataset.csv
# in the same folder as this file when deploying.

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# ----------------------------- Page setup -----------------------------
st.set_page_config(
    page_title="Employee Salary Predictor",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "salary_prediction.pkl"
TARGET = "Annual_Salary_LPA"

# These mappings reproduce the encoding used in the supplied notebook.
ENCODERS = {
    "Gender": {"Female": 0, "Male": 1},
    "Education": {"Diploma": 0, "Bachelor": 1, "Master": 2, "PhD": 3},
    "Department": {
        "Operations": 0, "IT": 1, "Sales": 2, "HR": 3, "Marketing": 4
    },
    "Job_Level": {
        "Junior": 1, "Mid": 2, "Senior": 3, "Lead": 4, "Manager": 5
    },
    "Remote_Work": {"No": 0, "Yes": 1},
    "City": {"Hyderabad": 0, "Mumbai": 1, "Chennai": 2, "Delhi": 3},
}

FEATURES = [
    "Age", "Gender", "Education", "Experience_Years", "Department",
    "Job_Level", "Performance_Rating", "Certifications", "Overtime_Hours",
    "Remote_Work", "City", "Company_Tenure", "Projects_Completed",
    "Skill_Score",
]

# ----------------------------- Styling -----------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f5f7fb; }
    .block-container { padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1450px; }
    .hero {
        padding: 28px 32px; border-radius: 22px; color: white;
        background: linear-gradient(120deg, #101c3a 0%, #174a78 58%, #167b83 100%);
        margin-bottom: 22px; box-shadow: 0 12px 30px rgba(20,50,90,.13);
    }
    .hero h1 { color: white; font-size: 2.15rem; margin: 0 0 8px 0; font-weight: 800; }
    .hero p { color: #d9e8f6; margin: 0; font-size: 1rem; }
    .section-title { font-size: 1.22rem; font-weight: 800; color: #15233d; margin: 8px 0 14px; }
    .info-card {
        background: white; border: 1px solid #e8edf5; border-radius: 16px;
        padding: 18px 20px; box-shadow: 0 5px 18px rgba(25,45,80,.045);
    }
    .prediction-card {
        background: linear-gradient(135deg, #e9f8f5, #f2fbff);
        border: 1px solid #ccebe5; border-radius: 18px; padding: 24px;
        text-align: center; margin: 12px 0 18px;
    }
    .prediction-label { color: #426b70; font-size: .9rem; font-weight: 700; }
    .prediction-value { color: #087c70; font-size: 2.65rem; font-weight: 800; margin: 5px 0; }
    div[data-testid="stMetric"] {
        background: white; padding: 16px 18px; border: 1px solid #e8edf5;
        border-radius: 15px; box-shadow: 0 5px 18px rgba(25,45,80,.04);
    }
    div.stButton > button[kind="primary"] {
        border-radius: 10px; font-weight: 700; min-height: 3rem;
        background: #116b79; border: none;
    }
    div.stButton > button[kind="primary"]:hover { background: #0b5360; }
    [data-testid="stSidebar"] { background: #eef3f9; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Load model/data -----------------------------
@st.cache_resource
def load_model(path_string):
    return joblib.load(path_string)

@st.cache_data
def load_dataset(path_string):
    return pd.read_csv(path_string)

if not MODEL_PATH.exists():
    st.error(
        "Model file not found. Place **salary_prediction.pkl** in the same "
        "folder as app.py, then restart the app."
    )
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Unable to load the trained model: {exc}")
    st.stop()

# Use the model's stored feature order when available.
model_features = list(getattr(model, "feature_names_in_", FEATURES))
if len(model_features) != 14 or set(model_features) != set(FEATURES):
    st.error(
        "The loaded model does not match the 14 input features expected by "
        "this application. Please verify that salary_prediction.pkl is the "
        "model created from the supplied notebook."
    )
    st.stop()

csv_candidates = [
    BASE_DIR / "employee_salary_dataset.csv",
    BASE_DIR / "employee_salary_dataset(1).csv",
]
dataset = None
for candidate in csv_candidates:
    if candidate.exists():
        try:
            dataset = load_dataset(str(candidate))
            break
        except Exception:
            dataset = None

# ----------------------------- Header -----------------------------
st.markdown(
    """
    <div class="hero">
      <h1>💼 Employee Salary Predictor</h1>
      <p>Estimate annual employee salary using a trained Machine Learning model.
      Explore the dataset, enter employee details, and generate an instant prediction.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.markdown("## 💼 Salary Predictor")
    st.caption("Machine Learning Application")
    st.divider()
    page = st.radio(
        "NAVIGATION",
        ["Salary Prediction", "Dataset Explorer", "About the Model"],
        label_visibility="visible",
    )
    st.divider()
    st.caption("**Prediction target**")
    st.markdown("Annual Salary (LPA)")
    st.caption("Model: Linear Regression")
    st.caption("Inputs: 14 employee attributes")

# ----------------------------- Prediction page -----------------------------
if page == "Salary Prediction":
    st.markdown('<div class="section-title">👤 Employee Information</div>', unsafe_allow_html=True)
    st.write("Enter the employee details below to estimate their annual salary.")

    # The form now uses the full available page width. Prediction output is
    # displayed below the form instead of occupying a narrow right-hand column.
    with st.form("salary_prediction_form"):
        st.markdown("**Personal & Professional Details**")
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            age = st.number_input("Age (years)", min_value=18, max_value=70, value=28, step=1)
            gender = st.selectbox("Gender", ["Male", "Female"])
            education = st.selectbox("Education", ["Diploma", "Bachelor", "Master", "PhD"], index=2)
            experience = st.number_input("Experience (years)", min_value=0.0, max_value=50.0, value=6.0, step=0.5)
        with c2:
            department = st.selectbox("Department", ["Operations", "IT", "Sales", "HR", "Marketing"])
            job_level = st.selectbox("Job Level", ["Junior", "Mid", "Senior", "Lead", "Manager"])
            performance = st.slider("Performance Rating", min_value=1, max_value=5, value=4)
            certifications = st.number_input("Certifications", min_value=0, max_value=30, value=4, step=1)
        with c3:
            overtime = st.number_input("Overtime Hours / Month", min_value=0, max_value=200, value=15, step=1)
            remote = st.selectbox("Remote Work", ["Yes", "No"])
            city = st.selectbox("City", ["Hyderabad", "Mumbai", "Chennai", "Delhi"])
            tenure = st.number_input("Company Tenure (years)", min_value=0, max_value=50, value=6, step=1)

        st.markdown("**Additional Skills & Work Details**")
        c4, c5 = st.columns(2, gap="large")
        with c4:
            projects = st.number_input("Projects Completed", min_value=0, max_value=500, value=5, step=1)
        with c5:
            skill_score = st.slider("Skill Score", min_value=0.0, max_value=100.0, value=85.0, step=1.0)

        submitted = st.form_submit_button(
            "✨ Predict Annual Salary", type="primary", use_container_width=True
        )

    st.markdown("### 📊 Prediction Result")
    if submitted:
        input_values = {
            "Age": float(age),
            "Gender": ENCODERS["Gender"][gender],
            "Education": ENCODERS["Education"][education],
            "Experience_Years": float(experience),
            "Department": ENCODERS["Department"][department],
            "Job_Level": ENCODERS["Job_Level"][job_level],
            "Performance_Rating": int(performance),
            "Certifications": int(certifications),
            "Overtime_Hours": int(overtime),
            "Remote_Work": ENCODERS["Remote_Work"][remote],
            "City": ENCODERS["City"][city],
            "Company_Tenure": int(tenure),
            "Projects_Completed": int(projects),
            "Skill_Score": float(skill_score),
        }

        input_df = pd.DataFrame([input_values], columns=FEATURES)
        input_df = input_df[model_features]

        try:
            prediction = float(np.asarray(model.predict(input_df)).ravel()[0])
            if not np.isfinite(prediction):
                raise ValueError("The model returned a non-finite prediction.")

            st.markdown(
                f"""
                <div class="prediction-card">
                  <div class="prediction-label">PREDICTED ANNUAL SALARY</div>
                  <div class="prediction-value">₹ {prediction:,.2f} LPA</div>
                  <div style="color:#52777a;font-size:.95rem;">Approximately ₹ {prediction * 100000:,.0f} per year</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.success("Salary prediction generated successfully.")
            with st.expander("View encoded model input"):
                st.dataframe(input_df, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download Prediction (CSV)",
                data=pd.DataFrame([{
                    **{k: v for k, v in input_values.items()},
                    "Predicted_Annual_Salary_LPA": round(prediction, 2),
                }]).to_csv(index=False).encode("utf-8"),
                file_name="salary_prediction_result.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
    else:
        st.info("Complete the employee details above and click **Predict Annual Salary** to see the result.")

    with st.expander("ℹ️ How does this prediction work?"):
        st.write(
            "The application encodes categorical selections using the mappings "
            "from your notebook and passes the 14 employee features to your "
            "trained Linear Regression model. The predicted salary is an estimate, "
            "not a guaranteed compensation offer."
        )

# ----------------------------- Dataset explorer -----------------------------
elif page == "Dataset Explorer":
    st.markdown('<div class="section-title">📈 Employee Salary Dataset</div>', unsafe_allow_html=True)
    if dataset is None:
        st.warning(
            "Dataset CSV was not found. Add **employee_salary_dataset.csv** "
            "beside app.py to enable dataset statistics and charts. "
            "Salary prediction will continue to work without the CSV."
        )
    else:
        if TARGET not in dataset.columns:
            st.error(f"The CSV does not contain the required target column: {TARGET}")
        else:
            total_rows = len(dataset)
            avg_salary = dataset[TARGET].mean()
            median_salary = dataset[TARGET].median()
            max_salary = dataset[TARGET].max()

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Employees", f"{total_rows:,}")
            m2.metric("Average Salary", f"{avg_salary:,.2f} LPA")
            m3.metric("Median Salary", f"{median_salary:,.2f} LPA")
            m4.metric("Highest Salary", f"{max_salary:,.2f} LPA")

            chart1, chart2 = st.columns(2, gap="large")
            with chart1:
                st.markdown("**Annual Salary Distribution**")
                hist = pd.cut(dataset[TARGET].dropna(), bins=12).value_counts().sort_index()
                hist_df = hist.rename_axis("Salary Range").reset_index(name="Employees")
                hist_df["Salary Range"] = hist_df["Salary Range"].astype(str)
                st.bar_chart(hist_df.set_index("Salary Range"), use_container_width=True)
            with chart2:
                st.markdown("**Average Salary by Department**")
                if "Department" in dataset.columns:
                    dept_salary = (
                        dataset.groupby("Department", dropna=False)[TARGET]
                        .mean().sort_values(ascending=False)
                    )
                    st.bar_chart(dept_salary, use_container_width=True)
                else:
                    st.info("Department column is not available in this CSV.")

            st.markdown("**Dataset Preview**")
            st.dataframe(dataset.head(20), use_container_width=True, hide_index=True)
            st.caption(f"Showing the first 20 rows of {total_rows:,} records.")
            st.download_button(
                "⬇️ Download Dataset",
                data=dataset.to_csv(index=False).encode("utf-8"),
                file_name="employee_salary_dataset.csv",
                mime="text/csv",
            )

# ----------------------------- Model information -----------------------------
else:
    st.markdown('<div class="section-title">🧠 About This Machine Learning Model</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="info-card">
          <h3 style="margin-top:0;color:#15233d;">Linear Regression</h3>
          This application uses the trained Linear Regression model supplied with the project
          to estimate an employee's annual salary in Lakhs Per Annum (LPA).
          <hr>
          <b>Target variable</b><br>Annual_Salary_LPA
          <br><br><b>Model input features</b><br>
          Age, Gender, Education, Experience_Years, Department, Job_Level,
          Performance_Rating, Certifications, Overtime_Hours, Remote_Work,
          City, Company_Tenure, Projects_Completed, Skill_Score.
          <br><br><b>Preprocessing</b><br>
          Categorical features are converted to the numeric codes used when
          the supplied model was trained. Employee_ID is excluded.
          <br><br><b>Prediction unit</b><br>
          LPA (Lakhs Per Annum).
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### Categorical encoding used")
    encoding_rows = []
    for feature, mapping in ENCODERS.items():
        for label, code in mapping.items():
            encoding_rows.append({"Feature": feature, "Category": label, "Encoded Value": code})
    st.dataframe(pd.DataFrame(encoding_rows), use_container_width=True, hide_index=True)

    st.warning(
        "The supplied .pkl file contains the fitted Linear Regression estimator, "
        "not a complete preprocessing Pipeline. This app applies the categorical "
        "mappings from the notebook before prediction. Do not add StandardScaler "
        "to this app: the final estimator in the notebook was fitted on unscaled "
        "encoded X and y."
    )

st.divider()
st.caption("Employee Salary Prediction • Built with Streamlit and Scikit-learn")
