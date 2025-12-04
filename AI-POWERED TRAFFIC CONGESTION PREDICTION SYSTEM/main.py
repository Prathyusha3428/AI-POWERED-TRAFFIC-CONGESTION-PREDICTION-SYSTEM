from flask import Flask, request, jsonify, render_template_string
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
import os
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)

MODEL_PATH = "best_traffic_model.pkl"
SCALER_PATH = "traffic_scaler.pkl"

model = None
scaler = None
model_loaded = False


def load_models():
    global model, scaler, model_loaded
    try:
        if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
            return False
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        model_loaded = True
        return True
    except:
        return False


load_models()

FEATURES = ["val_djme_annee_1", "val_djmh_annee_1", "val_cam_annee_1",
            "val_30e_heure", "ide_sectn_trafc"]


def get_congestion_level(predicted_flow):
    if predicted_flow < 15000:
        return {
            "level": "Low",
            "color": "#10b981",
            "icon": "fa-check-circle",
            "description": "Traffic is flowing smoothly with minimal delays",
            "recommendation": "Normal travel conditions expected. Safe to proceed with planned route."
        }
    elif predicted_flow < 30000:
        return {
            "level": "Moderate",
            "color": "#f59e0b",
            "icon": "fa-exclamation-triangle",
            "description": "Moderate traffic with possible minor delays",
            "recommendation": "Plan for slight delays during peak hours. Consider alternate routes if time-sensitive."
        }
    else:
        return {
            "level": "High",
            "color": "#ef4444",
            "icon": "fa-times-circle",
            "description": "Heavy traffic with significant delays expected",
            "recommendation": "Strongly consider alternate routes or adjust travel time. Expect major delays."
        }


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Traffic Congestion Prediction System</title>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            min-height: 100vh;
            position: relative;
            overflow-x: hidden;
        }

        /* Background with overlay */
        body::before {
            content: '';
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: url('https://images.unsplash.com/photo-1449824913935-59a10b8d2000?q=80&w=2000') center/cover fixed;
            z-index: -2;
        }

        body::after {
            content: '';
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: linear-gradient(135deg, rgba(102, 126, 234, 0.85) 0%, rgba(118, 75, 162, 0.85) 100%);
            z-index: -1;
            backdrop-filter: blur(3px);
        }

        .navbar {
            background: rgba(255, 255, 255, 0.15);
            backdrop-filter: blur(20px);
            padding: 20px 0;
            box-shadow: 0 4px 30px rgba(0, 0, 0, 0.15);
            border-bottom: 1px solid rgba(255, 255, 255, 0.2);
            position: sticky;
            top: 0;
            z-index: 1000;
        }

        .navbar-content {
            max-width: 1400px;
            margin: 0 auto;
            padding: 0 30px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .logo {
            display: flex;
            align-items: center;
            gap: 15px;
        }

        .logo i {
            font-size: 2.2rem;
            color: white;
            filter: drop-shadow(0 2px 4px rgba(0,0,0,0.2));
        }

        .logo h1 {
            font-size: 1.6rem;
            font-weight: 700;
            color: white;
            text-shadow: 0 2px 4px rgba(0,0,0,0.2);
        }

        .status-badge {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 10px 20px;
            border-radius: 25px;
            font-size: 0.9rem;
            font-weight: 600;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.3);
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        }

        .status-badge.ready {
            background: rgba(16, 185, 129, 0.25);
            color: white;
        }

        .status-badge.error {
            background: rgba(239, 68, 68, 0.25);
            color: white;
        }

        .main-container {
            max-width: 1500px;
            margin: 0 auto;
            padding: 50px 30px;
        }

        .hero-section {
            text-align: center;
            color: white;
            margin-bottom: 50px;
            animation: fadeInDown 0.8s ease-out;
        }

        @keyframes fadeInDown {
            from {
                opacity: 0;
                transform: translateY(-30px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        .hero-section h2 {
            font-size: 2.8rem;
            font-weight: 800;
            margin-bottom: 15px;
            text-shadow: 0 4px 10px rgba(0, 0, 0, 0.3);
            letter-spacing: -0.5px;
        }

        .hero-section p {
            font-size: 1.25rem;
            opacity: 0.95;
            text-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);
            font-weight: 300;
        }

        .content-grid {
            display: grid;
            grid-template-columns: 550px 1fr;
            gap: 35px;
            align-items: start;
            animation: fadeInUp 0.8s ease-out 0.2s both;
        }

        @keyframes fadeInUp {
            from {
                opacity: 0;
                transform: translateY(30px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        .card {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(20px);
            border-radius: 24px;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.25);
            overflow: hidden;
            border: 1px solid rgba(255, 255, 255, 0.3);
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }

        .card:hover {
            transform: translateY(-5px);
            box-shadow: 0 25px 70px rgba(0, 0, 0, 0.3);
        }

        .card-header {
            background: linear-gradient(135deg, rgba(102, 126, 234, 0.95) 0%, rgba(118, 75, 162, 0.95) 100%);
            color: white;
            padding: 25px 35px;
            display: flex;
            align-items: center;
            gap: 15px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.2);
        }

        .card-header i {
            font-size: 1.8rem;
            filter: drop-shadow(0 2px 4px rgba(0,0,0,0.2));
        }

        .card-header h3 {
            font-size: 1.4rem;
            font-weight: 700;
            text-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);
        }

        .card-body {
            padding: 35px;
        }

        .form-group {
            margin-bottom: 25px;
        }

        .form-label {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 10px;
            color: #1f2937;
            font-weight: 700;
            font-size: 0.95rem;
        }

        .form-label i {
            color: #667eea;
            width: 18px;
            font-size: 1.1rem;
        }

        .form-input {
            width: 100%;
            padding: 14px 18px;
            border: 2px solid rgba(102, 126, 234, 0.2);
            background: rgba(255, 255, 255, 0.9);
            border-radius: 12px;
            font-size: 1rem;
            transition: all 0.3s ease;
            font-weight: 500;
        }

        .form-input:focus {
            outline: none;
            border-color: #667eea;
            background: white;
            box-shadow: 0 0 0 4px rgba(102, 126, 234, 0.15);
            transform: translateY(-1px);
        }

        .form-hint {
            display: block;
            margin-top: 8px;
            color: #6b7280;
            font-size: 0.8rem;
            font-style: italic;
        }

        .btn-predict {
            width: 100%;
            padding: 16px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 12px;
            font-size: 1.1rem;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 12px;
            box-shadow: 0 8px 20px rgba(102, 126, 234, 0.4);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .btn-predict:hover:not(:disabled) {
            transform: translateY(-3px);
            box-shadow: 0 12px 30px rgba(102, 126, 234, 0.5);
        }

        .btn-predict:active:not(:disabled) {
            transform: translateY(-1px);
        }

        .btn-predict:disabled {
            opacity: 0.6;
            cursor: not-allowed;
        }

        .result-section {
            min-height: 550px;
        }

        .empty-state {
            text-align: center;
            padding: 80px 30px;
            color: #9ca3af;
        }

        .empty-state i {
            font-size: 6rem;
            margin-bottom: 25px;
            opacity: 0.25;
        }

        .empty-state h4 {
            font-size: 1.4rem;
            margin-bottom: 12px;
            color: #6b7280;
            font-weight: 600;
        }

        .empty-state p {
            font-size: 1rem;
            line-height: 1.6;
        }

        .loading-state {
            display: none;
            text-align: center;
            padding: 80px 30px;
        }

        .loading-state.show {
            display: block;
        }

        .spinner {
            width: 70px;
            height: 70px;
            border: 6px solid rgba(102, 126, 234, 0.2);
            border-top-color: #667eea;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 25px;
        }

        @keyframes spin {
            to { transform: rotate(360deg); }
        }

        .loading-text {
            color: #667eea;
            font-weight: 700;
            font-size: 1.2rem;
        }

        .result-content {
            display: none;
        }

        .result-content.show {
            display: block;
            animation: fadeIn 0.5s ease-out;
        }

        @keyframes fadeIn {
            from { opacity: 0; }
            to { opacity: 1; }
        }

        .metric-card {
            background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
            padding: 25px;
            border-radius: 16px;
            text-align: center;
            margin-bottom: 20px;
            position: relative;
            overflow: hidden;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.08);
        }

        .metric-card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, #667eea, #764ba2);
        }

        .metric-icon {
            font-size: 2rem;
            margin-bottom: 12px;
            color: #667eea;
        }

        .metric-value {
            font-size: 3rem;
            font-weight: 900;
            color: #1f2937;
            line-height: 1;
            margin-bottom: 8px;
            letter-spacing: -2px;
        }

        .metric-label {
            font-size: 0.8rem;
            color: #6b7280;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            font-weight: 700;
        }

        .congestion-alert {
            display: flex;
            align-items: center;
            gap: 15px;
            padding: 18px 22px;
            border-radius: 14px;
            color: white;
            margin-bottom: 20px;
            font-weight: 600;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.15);
        }

        .congestion-alert i {
            font-size: 1.8rem;
        }

        .congestion-details {
            flex: 1;
        }

        .congestion-level {
            font-size: 1.3rem;
            margin-bottom: 5px;
            font-weight: 800;
        }

        .congestion-desc {
            font-size: 0.85rem;
            opacity: 0.95;
            font-weight: 400;
        }

        .info-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 18px;
            margin-bottom: 20px;
        }

        .info-box {
            background: rgba(249, 250, 251, 0.8);
            padding: 18px;
            border-radius: 14px;
            border-left: 4px solid #667eea;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
        }

        .info-box-header {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 12px;
        }

        .info-box-header i {
            color: #667eea;
            font-size: 1.1rem;
        }

        .info-box-header h4 {
            color: #1f2937;
            font-size: 0.95rem;
            font-weight: 700;
        }

        .info-box p {
            color: #4b5563;
            line-height: 1.6;
            font-size: 0.85rem;
        }

        .recommendation-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px 25px;
            border-radius: 14px;
            margin-bottom: 20px;
            box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);
        }

        .recommendation-header {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 12px;
        }

        .recommendation-header i {
            font-size: 1.3rem;
        }

        .recommendation-header h4 {
            font-size: 1.05rem;
            font-weight: 700;
        }

        .recommendation-text {
            line-height: 1.7;
            opacity: 0.95;
            font-size: 0.9rem;
        }

        .summary-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
        }

        .summary-item {
            display: flex;
            align-items: center;
            gap: 8px;
            color: #4b5563;
            font-size: 0.8rem;
        }

        .summary-item i {
            color: #667eea;
            width: 14px;
            font-size: 0.85rem;
        }

        .summary-item strong {
            color: #1f2937;
            font-weight: 700;
        }

        .timestamp-footer {
            text-align: center;
            padding: 14px;
            background: rgba(249, 250, 251, 0.6);
            border-radius: 10px;
            color: #6b7280;
            font-size: 0.75rem;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            font-weight: 600;
        }

        .error-alert {
            display: none;
            background: rgba(254, 226, 226, 0.95);
            color: #991b1b;
            padding: 18px 24px;
            border-radius: 12px;
            margin-top: 20px;
            border-left: 5px solid #ef4444;
            align-items: center;
            gap: 15px;
            font-weight: 600;
        }

        .error-alert.show {
            display: flex;
        }

        .error-alert i {
            font-size: 1.4rem;
        }

        @media (max-width: 1200px) {
            .content-grid {
                grid-template-columns: 1fr;
            }

            .info-grid {
                grid-template-columns: 1fr;
            }
        }

        @media (max-width: 768px) {
            .navbar-content {
                flex-direction: column;
                gap: 15px;
            }

            .hero-section h2 {
                font-size: 2rem;
            }

            .hero-section p {
                font-size: 1rem;
            }

            .summary-grid {
                grid-template-columns: 1fr;
            }

            .metric-value {
                font-size: 3rem;
            }

            .card-body {
                padding: 25px;
            }
        }
    </style>
</head>
<body>
    <nav class="navbar">
        <div class="navbar-content">
            <div class="logo">
                <i class="fas fa-traffic-light"></i>
                <h1>AI Traffic Prediction System</h1>
            </div>
            {% if model_status %}
            <div class="status-badge ready">
                <i class="fas fa-check-circle"></i> System Ready
            </div>
            {% else %}
            <div class="status-badge error">
                <i class="fas fa-exclamation-circle"></i> Model Error
            </div>
            {% endif %}
        </div>
    </nav>

    <div class="main-container">
        <div class="hero-section">
            <h2>Real-Time Traffic Congestion Prediction</h2>
            <p>AI-powered forecasting for smarter transportation planning</p>
        </div>

        <div class="content-grid">
            <div class="card">
                <div class="card-header">
                    <i class="fas fa-edit"></i>
                    <h3>Input Traffic Data</h3>
                </div>
                <div class="card-body">
                    <form id="predictionForm">
                        <div class="form-group">
                            <label class="form-label">
                                <i class="fas fa-road"></i>
                                Traffic Section Code
                            </label>
                            <input type="text" class="form-input" id="section_code" 
                                   placeholder="e.g., 00020-06-020-000D" required>
                            <span class="form-hint">Unique identifier for the road section</span>
                        </div>

                        <div class="form-group">
                            <label class="form-label">
                                <i class="fas fa-sun"></i>
                                Average Daily Summer Flow (DJME)
                            </label>
                            <input type="number" class="form-input" id="djme" 
                                   placeholder="25000" step="0.01" required>
                            <span class="form-hint">Vehicles per day during summer</span>
                        </div>

                        <div class="form-group">
                            <label class="form-label">
                                <i class="fas fa-snowflake"></i>
                                Average Daily Winter Flow (DJMH)
                            </label>
                            <input type="number" class="form-input" id="djmh" 
                                   placeholder="22000" step="0.01" required>
                            <span class="form-hint">Vehicles per day during winter</span>
                        </div>

                        <div class="form-group">
                            <label class="form-label">
                                <i class="fas fa-truck"></i>
                                Heavy Vehicles Percentage (%)
                            </label>
                            <input type="number" class="form-input" id="cam" 
                                   placeholder="15.5" step="0.01" required>
                            <span class="form-hint">Percentage of trucks and heavy vehicles</span>
                        </div>

                        <div class="form-group">
                            <label class="form-label">
                                <i class="fas fa-clock"></i>
                                30th Hour Flow
                            </label>
                            <input type="number" class="form-input" id="h30" 
                                   placeholder="3500" step="0.01" required>
                            <span class="form-hint">Traffic during 30th busiest hour</span>
                        </div>

                        <button type="submit" class="btn-predict" id="submitBtn">
                            <i class="fas fa-chart-line"></i>
                            Predict Traffic Congestion
                        </button>
                    </form>

                    <div class="error-alert" id="error">
                        <i class="fas fa-exclamation-triangle"></i>
                        <span id="errorText"></span>
                    </div>
                </div>
            </div>

            <div class="card">
                <div class="card-header">
                    <i class="fas fa-chart-bar"></i>
                    <h3>Prediction Results</h3>
                </div>
                <div class="card-body result-section">
                    <div class="empty-state" id="emptyState">
                        <i class="fas fa-clipboard-list"></i>
                        <h4>No Prediction Yet</h4>
                        <p>Fill in the traffic data form and click predict to see results</p>
                    </div>

                    <div class="loading-state" id="loading">
                        <div class="spinner"></div>
                        <p class="loading-text">
                            <i class="fas fa-cog fa-spin"></i> Analyzing traffic patterns...
                        </p>
                    </div>

                    <div class="result-content" id="result">
                        <div class="metric-card">
                            <i class="fas fa-car metric-icon"></i>
                            <div class="metric-value" id="trafficValue">0</div>
                            <div class="metric-label">Vehicles per Day</div>
                        </div>

                        <div class="congestion-alert" id="congestionAlert">
                            <i class="fas fa-check-circle" id="congestionIcon"></i>
                            <div class="congestion-details">
                                <div class="congestion-level" id="congestionLevel">Low Congestion</div>
                                <div class="congestion-desc" id="congestionDesc"></div>
                            </div>
                        </div>

                        <div class="recommendation-card">
                            <div class="recommendation-header">
                                <i class="fas fa-lightbulb"></i>
                                <h4>Recommendation</h4>
                            </div>
                            <p class="recommendation-text" id="recommendation"></p>
                        </div>

                        <div class="info-grid">
                            <div class="info-box">
                                <div class="info-box-header">
                                    <i class="fas fa-info-circle"></i>
                                    <h4>Traffic Analysis</h4>
                                </div>
                                <p id="description"></p>
                            </div>

                            <div class="info-box">
                                <div class="info-box-header">
                                    <i class="fas fa-database"></i>
                                    <h4>Input Summary</h4>
                                </div>
                                <div class="summary-grid" id="inputSummary"></div>
                            </div>
                        </div>

                        <div class="timestamp-footer">
                            <i class="fas fa-calendar-alt"></i>
                            <span>Prediction generated at <span id="timestamp"></span></span>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        document.getElementById('predictionForm').addEventListener('submit', async (e) => {
            e.preventDefault();

            const submitBtn = document.getElementById('submitBtn');
            const loading = document.getElementById('loading');
            const result = document.getElementById('result');
            const error = document.getElementById('error');
            const emptyState = document.getElementById('emptyState');

            result.classList.remove('show');
            error.classList.remove('show');
            emptyState.style.display = 'none';
            loading.classList.add('show');
            submitBtn.disabled = true;

            const formData = {
                section_code: document.getElementById('section_code').value,
                djme: parseFloat(document.getElementById('djme').value),
                djmh: parseFloat(document.getElementById('djmh').value),
                cam: parseFloat(document.getElementById('cam').value),
                h30: parseFloat(document.getElementById('h30').value)
            };

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(formData)
                });

                const data = await response.json();

                if (response.ok) {
                    document.getElementById('trafficValue').textContent = 
                        data.predicted_traffic.toFixed(0);

                    const alert = document.getElementById('congestionAlert');
                    const icon = document.getElementById('congestionIcon');
                    const level = document.getElementById('congestionLevel');
                    const desc = document.getElementById('congestionDesc');

                    alert.style.backgroundColor = data.congestion_level.color;
                    icon.className = 'fas ' + data.congestion_level.icon;
                    level.textContent = data.congestion_level.level + ' Congestion';
                    desc.textContent = data.congestion_level.description;

                    document.getElementById('description').textContent = 
                        data.congestion_level.description;
                    document.getElementById('recommendation').textContent = 
                        data.congestion_level.recommendation;
                    document.getElementById('timestamp').textContent = 
                        data.timestamp;

                    const summary = document.getElementById('inputSummary');
                    summary.innerHTML = `
                        <div class="summary-item">
                            <i class="fas fa-road"></i>
                            <span><strong>Section:</strong> ${formData.section_code}</span>
                        </div>
                        <div class="summary-item">
                            <i class="fas fa-sun"></i>
                            <span><strong>Summer:</strong> ${formData.djme.toLocaleString()}</span>
                        </div>
                        <div class="summary-item">
                            <i class="fas fa-snowflake"></i>
                            <span><strong>Winter:</strong> ${formData.djmh.toLocaleString()}</span>
                        </div>
                        <div class="summary-item">
                            <i class="fas fa-truck"></i>
                            <span><strong>Heavy:</strong> ${formData.cam}%</span>
                        </div>
                        <div class="summary-item">
                            <i class="fas fa-clock"></i>
                            <span><strong>30th Hour:</strong> ${formData.h30.toLocaleString()}</span>
                        </div>
                    `;

                    result.classList.add('show');
                } else {
                    document.getElementById('errorText').textContent = data.error || 'An error occurred';
                    error.classList.add('show');
                    emptyState.style.display = 'block';
                }
            } catch (err) {
                document.getElementById('errorText').textContent = 'Network error: ' + err.message;
                error.classList.add('show');
                emptyState.style.display = 'block';
            } finally {
                loading.classList.remove('show');
                submitBtn.disabled = false;
            }
        });
    </script>
</body>
</html>
"""


@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE, model_status=model_loaded)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        if not model_loaded or model is None or scaler is None:
            return jsonify({'error': 'Model not loaded. Please restart the server.'}), 500

        data = request.get_json()

        required_fields = ['section_code', 'djme', 'djmh', 'cam', 'h30']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400

        section_code = data['section_code']
        djme = float(data['djme'])
        djmh = float(data['djmh'])
        cam = float(data['cam'])
        h30 = float(data['h30'])

        section_encoded = abs(hash(section_code)) % 1000

        input_features = pd.DataFrame([{
            "val_djme_annee_1": djme,
            "val_djmh_annee_1": djmh,
            "val_cam_annee_1": cam,
            "val_30e_heure": h30,
            "ide_sectn_trafc": section_encoded
        }])[FEATURES]

        input_scaled = scaler.transform(input_features)
        prediction = model.predict(input_scaled)[0]
        congestion_info = get_congestion_level(prediction)

        response = {
            'success': True,
            'predicted_traffic': float(prediction),
            'congestion_level': congestion_info,
            'input_data': {
                'section_code': section_code,
                'djme': djme,
                'djmh': djmh,
                'heavy_vehicles_pct': cam,
                'h30_flow': h30
            },
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        return jsonify(response), 200

    except ValueError as e:
        return jsonify({'error': f'Invalid input data: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy' if model_loaded else 'unhealthy',
        'model_loaded': model_loaded,
        'model_type': type(model).__name__ if model else None,
        'scaler_type': type(scaler).__name__ if scaler else None,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }), 200 if model_loaded else 503


@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    try:
        if not model_loaded:
            return jsonify({'error': 'Model not loaded.'}), 500

        data = request.get_json()

        if 'predictions' not in data or not isinstance(data['predictions'], list):
            return jsonify({'error': 'Invalid format. Expected "predictions" array.'}), 400

        results = []

        for idx, item in enumerate(data['predictions']):
            try:
                section_encoded = abs(hash(item.get('section_code', ''))) % 1000

                input_features = pd.DataFrame([{
                    "val_djme_annee_1": float(item['djme']),
                    "val_djmh_annee_1": float(item['djmh']),
                    "val_cam_annee_1": float(item['cam']),
                    "val_30e_heure": float(item['h30']),
                    "ide_sectn_trafc": section_encoded
                }])[FEATURES]

                input_scaled = scaler.transform(input_features)
                prediction = model.predict(input_scaled)[0]
                congestion_info = get_congestion_level(prediction)

                results.append({
                    'index': idx,
                    'section_code': item.get('section_code', 'unknown'),
                    'predicted_traffic': float(prediction),
                    'congestion_level': congestion_info['level']
                })
            except Exception as e:
                results.append({'index': idx, 'error': str(e)})

        return jsonify({
            'success': True,
            'results': results,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }), 200

    except Exception as e:
        return jsonify({'error': f'Batch prediction failed: {str(e)}'}), 500


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("  AI TRAFFIC CONGESTION PREDICTION SYSTEM")
    print("=" * 70)

    if model_loaded:
        print("\n✓ System Status: READY")
        print(f"✓ Model: {type(model).__name__}")
        print(f"✓ Scaler: {type(scaler).__name__}")
    else:
        print("\n✗ System Status: ERROR - Model not loaded")

    print("\n Server: http://127.0.0.1:5000")
    print("=" * 70 + "\n")

    app.run(debug=False, host='0.0.0.0', port=5000, use_reloader=False)