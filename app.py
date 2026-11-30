import streamlit as st
import numpy as np
import joblib

# Load the saved model
model = joblib.load("house_price_model.pkl")

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")

st.title("🏠 House Price Prediction System")
st.write("Enter the property details below to estimate the house price.")

# Input fields for the 5 selected features
med_inc = st.number_input("Median Income in Area (in $10,000s)", min_value=0.5, max_value=15.0, value=3.5, step=0.1)
house_age = st.slider("House Age (Years)", min_value=1, max_value=60, value=20)
ave_rooms = st.number_input("Average Number of Rooms", min_value=1.0, max_value=15.0, value=5.0, step=0.5)
ave_bedrms = st.number_input("Average Number of Bedrooms", min_value=1.0, max_value=6.0, value=1.5, step=0.5)
population = st.number_input("Area Population", min_value=100, max_value=10000, value=1200, step=100)

if st.button("Predict Price"):
    input_data = np.array([[med_inc, house_age, ave_rooms, ave_bedrms, population]])
    prediction = model.predict(input_data)[0]
    
    # Convert prediction (in $100,000s) to actual dollar value
    estimated_price = max(0, prediction * 100000)
    
    st.success(f"Estimated House Price: **${estimated_price:,.2f}**")