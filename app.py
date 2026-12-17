
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Robot Battery AI",
    page_icon="🔋",
    layout="wide"
)

# Firebase Authentication
import requests

API_KEY = st.secrets["FIREBASE_API_KEY"]

def signup(email, password):
    url = f"https://identitytoolkit.googleapis.com/v1/accounts:signUp?key={API_KEY}"
    data = {
        "email": email,
        "password": password,
        "returnSecureToken": True
    }
    return requests.post(url, json=data)

def login(email, password):
    url = f"https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key={API_KEY}"
    data = {
        "email": email,
        "password": password,
        "returnSecureToken": True
    }
    return requests.post(url, json=data)


# Login / Signup screen
if "user" not in st.session_state:
    st.session_state.user = None

if st.session_state.user is None:

    st.title("🔋 Robot Battery AI")
    choice = st.radio("Select Option", ["Login", "Sign Up"])

    email = st.text_input("Email")
    password = st.text_input("Password", type="password")

    if choice == "Sign Up":
        if st.button("Create Account"):
            response = signup(email, password)

            if response.status_code == 200:
                st.success("Account created! Please Login.")
            else:
                st.error("Signup failed. Please check your details.")

    else:
        if st.button("Login"):
            response = login(email, password)

            if response.status_code == 200:
                st.session_state.user = response.json()
                st.success("Login successful!")
                st.rerun()
            else:
                st.error("Login failed. Check your email and password.")

    st.stop()# Load trained model
model = joblib.load("best_model.pkl")

# Session history
if "history" not in st.session_state:
    st.session_state.history = []

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #101820;
}
[data-testid="stSidebar"] {
    background-color: #17232e;
}
h1, h2, h3 {
    color: #20c997;
}
div.stButton > button {
    background-color: #16a36a;
    color: white;
    border-radius: 10px;
    border: none;
    height: 45px;
    font-weight: bold;
}
div.stButton > button:hover {
    background-color: #118453;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("🔋 ROBOT BATTERY AI")
st.sidebar.caption("Intelligent Battery Monitoring")
st.sidebar.write("Logged in as:")
st.sidebar.write(st.session_state.user["email"])

if st.sidebar.button("Logout"):
    st.session_state.user = None
    st.rerun()

page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "Battery Prediction", "Prediction History", "About Project"]
)

st.sidebar.divider()
st.sidebar.success("Machine Learning Model Ready")

# Dashboard
if page == "Dashboard":

    st.title("🤖 Robot Battery Dashboard")
    st.write("Monitor and predict robot battery performance.")

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Predictions", len(st.session_state.history))

    if st.session_state.history:
        latest = st.session_state.history[-1]
        col2.metric(
            "Latest Battery Life",
            f"{latest['Prediction']:.2f} min"
        )
        col3.metric(
            "Latest Voltage",
            f"{latest['Voltage']:.2f} V"
        )
    else:
        col2.metric("Latest Battery Life", "No prediction")
        col3.metric("Latest Voltage", "No reading")

    st.divider()

    st.subheader("Battery Prediction Overview")

    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.plot(
            history_df.index + 1,
            history_df["Prediction"],
            marker="o"
        )

        ax.set_title("Remaining Battery Life")
        ax.set_xlabel("Prediction Number")
        ax.set_ylabel("Battery Life (Minutes)")
        ax.grid(True, alpha=0.3)

        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Make your first prediction to see the dashboard graph.")

    st.caption("Predictions are based on a simulated educational dataset.")

# Battery Prediction
elif page == "Battery Prediction":

    st.title("🔋 Battery Life Prediction")
    st.write("Enter robot operating conditions below.")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        voltage = st.number_input(
            "Battery Voltage (V)", 10.0, 12.6, 12.0
        )

        current = st.number_input(
            "Current Draw (A)", 0.5, 5.0, 2.0
        )

        motor_load = st.number_input(
            "Motor Load (kg)", 1.0, 10.0, 5.0
        )

    with col2:
        robot_speed = st.number_input(
            "Robot Speed (m/s)", 0.5, 5.0, 3.0
        )

        temperature = st.number_input(
            "Temperature (°C)", 20.0, 45.0, 30.0
        )

        elapsed_time = st.number_input(
            "Elapsed Time (minutes)", 0.0, 60.0, 10.0
        )

    st.divider()

    if st.button("⚡ PREDICT BATTERY LIFE", use_container_width=True):

        input_data = pd.DataFrame([{
            "Voltage": voltage,
            "Current": current,
            "Motor_Load": motor_load,
            "Robot_Speed": robot_speed,
            "Temperature": temperature,
            "Elapsed_Time": elapsed_time
        }])

        prediction = float(model.predict(input_data)[0])
        prediction = max(0, prediction)

        st.session_state.history.append({
            "Voltage": voltage,
            "Current": current,
            "Motor_Load": motor_load,
            "Robot_Speed": robot_speed,
            "Temperature": temperature,
            "Elapsed_Time": elapsed_time,
            "Prediction": prediction
        })

        st.success("Prediction generated successfully!")

        st.metric(
            "Predicted Remaining Battery Life",
            f"{prediction:.2f} Minutes"
        )

        st.progress(min(prediction / 120, 1.0))

        if prediction <= 10:
            st.warning("Low predicted battery life. Check the robot.")
        else:
            st.info("Predicted battery life is above 10 minutes.")

# Prediction History
elif page == "Prediction History":

    st.title("📊 Prediction History")
    st.write("View your previous battery predictions.")

    if st.session_state.history:

        history_df = pd.DataFrame(st.session_state.history)

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Prediction Report",
            data=csv,
            file_name="battery_prediction_history.csv",
            mime="text/csv"
        )

    else:
        st.info("No prediction history available yet.")

# About Project
elif page == "About Project":

    st.title("About Robot Battery AI")

    st.write("""
    This project predicts the remaining battery life
    of a robot using Machine Learning.

    **Technologies Used:**
    - Python
    - NumPy
    - Pandas
    - Matplotlib
    - Scikit-Learn
    - Streamlit

    **Machine Learning Models:**
    - Simple Linear Regression
    - Multiple Linear Regression
    - Polynomial Regression

    The best-performing model is selected
    based on test-set performance.

    The current application uses simulated
    educational data, not live robot sensor readings.
    """)

    st.success("Robot Battery AI - Project Dashboard")
