import streamlit as st
import pandas as pd
import pickle
from streamlit_carousel import carousel

st.set_page_config(
    page_title="Lung Cancer Detection System",
    layout="wide"
)

carousel_items = [
    {"img": "img1.jpg", "title": "Early Detection Saves Lives", "text": "Detect lung cancer faster with AI"},
    {"img": "img2.jpeg", "title": "lifestyle Based Analysis", "text": "Accelerating lung cancer diagnosis with intelligent technology"}
]

@st.cache_resource
def load_xgb_model():
    with open("lung_cancer_xgb_model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

model_xgb = load_xgb_model()

st.markdown("""
<style>
.stButton>button {
    background-color: #0077b6 !important;
    color: white !important;
    border-radius: 10px;
    border: 1px solid #00b4d8;
    font-size: 18px;
    transition: 0.3s;
}
.stButton>button:hover {
    background-color: #00b4d8 !important;
    color: black !important;
}
div[data-testid="stTabs"] button {
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)

carousel(items=carousel_items, fade=True, container_height=600)
st.markdown("<h1 style='text-align:center;'>Lung Cancer Detection System</h1>", unsafe_allow_html=True)


tab1, = st.tabs(["Patient Evaluation"])


with tab1:

    st.subheader("Enter Medical Information")

    def radio(label):
        choice = st.pills(label, ("Yes", "No"), selection_mode="single")
        if choice is None:
            return None
        return 1 if choice == "Yes" else 0

    inputs = {}

    col_age, col_gender = st.columns([1, 1])
    with col_age:
        inputs['Age'] = st.number_input(
            "Enter your age",
            min_value=18,
            max_value=100,
            step=1,
            format="%d"
        )

    with col_gender:
        gender = st.selectbox("Gender:", ("Male", "Female"), index=None, placeholder="Select Gender")


    symptoms = [
        "Do you Smoke?",
        "Do you have yellow fingers?",
        "Do you feel Anxiety?",
        "Do you experience any kind of peer pressure?",
        "Do you have any chronic medical conditions?",
        "Do you often feel unusually tired or fatigued?",
        "Do you have any known allergies?",
        "Do you experience wheezing (a whistling sound while breathing)?",
        "Do you consume alcohol?",
        "Do you have frequent or persistent coughing?",
        "Do you feel breathless during normal activities?",
        "Do you have difficulty swallowing food or liquids?",
        "Do you have frequent chest discomfort?"
    ]

    col1, col2 = st.columns(2)
    for i, s in enumerate(symptoms):
        with (col1 if i % 2 == 0 else col2):
            inputs[s] = radio(s)

    if st.button("Predict Lung Cancer Risk"):


        if gender is None:
            st.error("Please select your gender before predicting.")
            st.stop()

        inputs["Gender"] = 1 if gender == "Male" else 0


        for s in symptoms:
            if inputs[s] is None:
                st.error(f"Please select Yes or No for: {s}")
                st.stop()


        input_df = pd.DataFrame([inputs])


        prediction = model_xgb.predict(input_df)[0]
        prob = model_xgb.predict_proba(input_df)[0][1]


        if prob < 0.4:
            status, color = "Low Risk", "#2ecc71"
        elif prob < 0.7:
            status, color = "Moderate Risk", "#f39c12"
        else:
            status, color = "High Risk", "#e74c3c"

        st.markdown(f"""
        <div style="background-color:{color};padding:20px;border-radius:15px;
                    text-align:center;font-size:25px;color:white;font-weight:bold;">
            {status}<br>Probability: {prob * 100:.2f}%
        </div>
        """, unsafe_allow_html=True)

        st.progress(int(prob * 100))
