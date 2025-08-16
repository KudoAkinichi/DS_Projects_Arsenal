
import streamlit as st
import pandas as pd
import pickle

st.title("SAT Performance Predictor")

user_input = {
    "average_math": st.slider("Average Math Score", 200, 800, step=10),
    "percent_tested": st.slider("Percent Tested", 0, 100),
    "average_writing": st.slider("Average Writing Score", 200, 800, step=10),
    "average_reading": st.slider("Average Reading Score", 200, 800, step=10),
}

user_df = pd.DataFrame([user_input])

# Load saved model
model = pickle.load(open("model.pkl", "rb"))
prediction = model.predict(user_df)

st.write("Predicted:", "High Performing" if prediction[0] == 1 else "Low Performing")
