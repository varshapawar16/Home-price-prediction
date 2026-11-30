# 🏡 Home Price Prediction

A Machine Learning web application that estimates residential property prices based on key housing features using **Linear Regression** and **Streamlit**.

## Overview
This project demonstrates an end-to-end ML workflow—from preprocessing housing data and training a regression model to deploying an interactive prediction interface.

## Key Highlights
- **Data Preprocessing:** Handled missing values, filtered outliers, and selected key predictive features.
- **Model Training & Evaluation:** Built a Linear Regression model evaluated on MAE, RMSE, and R² metrics.
- **Model Persistence:** Serialized the trained model using `joblib` for fast loading.
- **Web Interface:** Built a user-friendly frontend with Streamlit for instant price estimation.

## Tools & Libraries
- Python
- Pandas & NumPy
- Scikit-learn & Joblib
- Streamlit

## Repository Files
- `train.py` — Data preprocessing, model training, evaluation, and saving the model.
- `house_price_model.pkl` — Saved Linear Regression model.
- `app.py` — Streamlit web application script.
- `requirements.txt` — List of required Python packages.

## Setup & Usage
1. Clone this repository:
   ```bash
   git clone [https://github.com/varshapawar16/Home-price-prediction.git](https://github.com/varshapawar16/Home-price-prediction.git)
   cd Home-price-prediction
   ```
2. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
