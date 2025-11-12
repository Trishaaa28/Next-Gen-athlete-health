from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
import shap
import os
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import base64
from io import BytesIO
import plotly.express as px
import datetime

# Flask app
app = Flask(__name__)

# Load models and scaler
scaler = joblib.load('models/scaler.pkl')
ml_model = joblib.load('models/xgboost.pkl')
mlp_model = load_model('models/mlp_model.keras')

# Feature columns used (must match input form)
FEATURE_COLUMNS = [
    'Age', 'FIFA rating', 'avg_before_rating', 'avg_after_rating',
    'rating_drop', 'Team Name', 'Position', 'Injury'
]

# Create SHAP explainer once
explainer = shap.Explainer(ml_model)

# Prediction log path
PREDICTION_LOG = 'data/predictions_log.csv'
os.makedirs('data', exist_ok=True)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    prediction = None
    explanation_plot = None
    if request.method == 'POST':
        try:
            # Collect input
            data = [
                float(request.form['Age']),
                float(request.form['FIFA']),
                float(request.form['before_rating']),
                float(request.form['after_rating']),
                float(request.form['rating_drop']),
                int(request.form['Team']),
                int(request.form['Position']),
                int(request.form['Injury'])
            ]

            # Create DataFrame for input
            input_df = pd.DataFrame([data], columns=FEATURE_COLUMNS)

            # Scale for MLP
            input_scaled = scaler.transform(input_df)

            # Predict using MLP
            pred_prob = mlp_model.predict(input_scaled)[0][0]
            prediction = f"⚠️ High Risk ({pred_prob:.2f})" if pred_prob > 0.5 else f"✅ Low Risk ({pred_prob:.2f})"

            # SHAP explanation (only feature columns)
            shap_values = explainer(input_df[FEATURE_COLUMNS])
            plt.figure(figsize=(8, 4))
            shap.plots.bar(shap_values[0], show=False)
            img = BytesIO()
            plt.savefig(img, format='png')
            img.seek(0)
            explanation_plot = base64.b64encode(img.getvalue()).decode()
            plt.close()

            # Prepare for logging
            log_df = input_df.copy()
            log_df['risk_score'] = pred_prob
            log_df['prediction'] = 'High' if pred_prob > 0.5 else 'Low'
            log_df['timestamp'] = datetime.datetime.now()

            # Save to CSV
            if not os.path.exists(PREDICTION_LOG):
                log_df.to_csv(PREDICTION_LOG, index=False)
            else:
                log_df.to_csv(PREDICTION_LOG, mode='a', index=False, header=False)

        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render_template('predict.html', prediction=prediction, explanation_plot=explanation_plot)

@app.route('/analytics')
def analytics():
    try:
        df = pd.read_csv(PREDICTION_LOG)
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        # Risk over time
        fig1 = px.line(df, x='timestamp', y='risk_score', title='Injury Risk Over Time')

        # Team-wise risk
        fig2 = px.box(df, x='Team Name', y='risk_score', title='Team-wise Injury Risk')

        # Position-based histogram
        fig3 = px.histogram(df, x='Position', color='prediction', barmode='group',
                            title='Position-based Risk Distribution')

        return render_template("analytics.html",
                               graph1=fig1.to_html(full_html=False),
                               graph2=fig2.to_html(full_html=False),
                               graph3=fig3.to_html(full_html=False))
    except Exception as e:
        return f"Analytics Error: {str(e)}"

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

if __name__ == '__main__':
    app.run(debug=True)
