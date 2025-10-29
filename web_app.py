#!/usr/bin/env python3
"""
Web GUI for Malware Detection
Using models from models_binary and models_multiclass_optimized
"""

from flask import Flask, render_template_string, request, jsonify
import joblib
import numpy as np
from pathlib import Path
import json
import base64

app = Flask(__name__)

# Load models
BINARY_MODEL_PATH = "models_binary/binary_rf_model.pkl"
BINARY_SCALER_PATH = "models_binary/scaler.pkl"
MULTICLASS_MODELS_PATH = "models_multiclass_optimized"
FEATURES_PATH = "models_binary/feature_names.pkl"

# Global variables
binary_model = None
binary_scaler = None
multiclass_lgb = None
multiclass_rf = None
multiclass_et = None
multiclass_scaler = None
multiclass_label_encoder = None
feature_names = []

def load_models():
    """Load all models"""
    global binary_model, binary_scaler
    global multiclass_lgb, multiclass_rf, multiclass_et, multiclass_scaler, multiclass_label_encoder
    global feature_names
    
    try:
        # Load binary model
        binary_model = joblib.load(BINARY_MODEL_PATH)
        binary_scaler = joblib.load(BINARY_SCALER_PATH)
        print("✅ Binary model loaded")
        
        # Load multiclass models
        multiclass_lgb = joblib.load(f"{MULTICLASS_MODELS_PATH}/optimized_lgb_model.pkl")
        multiclass_rf = joblib.load(f"{MULTICLASS_MODELS_PATH}/optimized_rf_model.pkl")
        multiclass_et = joblib.load(f"{MULTICLASS_MODELS_PATH}/optimized_et_model.pkl")
        multiclass_scaler = joblib.load(f"{MULTICLASS_MODELS_PATH}/optimized_scaler.pkl")
        multiclass_label_encoder = joblib.load(f"{MULTICLASS_MODELS_PATH}/optimized_label_encoder.pkl")
        print("✅ Multiclass models loaded")
        
        # Load feature names
        import pickle
        with open(FEATURES_PATH, 'rb') as f:
            feature_names = pickle.load(f)
        print(f"✅ Loaded {len(feature_names)} features")
        
    except Exception as e:
        print(f"❌ Error loading models: {e}")

def predict_malware(features):
    """Predict malware using ensemble"""
    if binary_model is None or multiclass_lgb is None:
        return None
    
    # Binary prediction
    features_scaled = binary_scaler.transform([features])
    binary_pred = binary_model.predict(features_scaled)[0]
    binary_proba = binary_model.predict_proba(features_scaled)[0]
    
    result = {
        'is_malware': bool(binary_pred),
        'malware_confidence': float(binary_proba[1]),
        'family': 'unknown',
        'family_confidence': 0.0
    }
    
    # Multiclass prediction (only for malware)
    if binary_pred == 1:
        try:
            features_mc_scaled = multiclass_scaler.transform([features])
            
            lgb_proba = multiclass_lgb.predict(features_mc_scaled)
            rf_proba = multiclass_rf.predict_proba(features_mc_scaled)
            et_proba = multiclass_et.predict_proba(features_mc_scaled)
            
            # Ensemble
            ensemble_proba = 0.5 * lgb_proba + 0.3 * rf_proba + 0.2 * et_proba
            family_idx = np.argmax(ensemble_proba[0])
            
            family_name = str(multiclass_label_encoder.classes_[family_idx])
            family_conf = float(ensemble_proba[0][family_idx])
            
            result['family'] = family_name
            result['family_confidence'] = family_conf
            
        except Exception as e:
            print(f"Multiclass prediction error: {e}")
    
    return result

# HTML Template
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Malware Detection System</title>
    <meta charset="utf-8">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 800px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
        }
        h1 {
            color: #333;
            text-align: center;
            margin-bottom: 30px;
            font-size: 2em;
        }
        .upload-area {
            border: 3px dashed #667eea;
            border-radius: 10px;
            padding: 40px;
            text-align: center;
            margin-bottom: 20px;
            transition: all 0.3s;
        }
        .upload-area:hover {
            background: #f5f5f5;
            border-color: #764ba2;
        }
        .file-input {
            display: none;
        }
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 12px 30px;
            border: none;
            border-radius: 25px;
            cursor: pointer;
            font-size: 16px;
            font-weight: bold;
            transition: transform 0.2s;
        }
        .btn:hover {
            transform: scale(1.05);
        }
        .btn:active {
            transform: scale(0.95);
        }
        .result {
            margin-top: 30px;
            padding: 20px;
            border-radius: 10px;
            display: none;
        }
        .result.malware {
            background: #fee;
            border: 2px solid #f44;
        }
        .result.benign {
            background: #efe;
            border: 2px solid #4f4;
        }
        .result-box {
            padding: 20px;
            margin: 10px 0;
            border-radius: 8px;
            background: white;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        .status {
            font-size: 1.5em;
            font-weight: bold;
            padding: 10px;
            border-radius: 5px;
            text-align: center;
            margin: 10px 0;
        }
        .status.malware {
            background: #ff6b6b;
            color: white;
        }
        .status.benign {
            background: #51cf66;
            color: white;
        }
        .confidence {
            font-size: 1.2em;
            margin: 10px 0;
            color: #666;
        }
        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🛡️ Malware Detection System</h1>
        
        <div class="upload-area">
            <p style="font-size: 1.2em; margin-bottom: 15px;">Upload file features (JSON format)</p>
            <input type="file" id="fileInput" class="file-input" accept=".json">
            <button class="btn" onclick="document.getElementById('fileInput').click()">
                Choose File
            </button>
            <button class="btn" onclick="uploadFile()" style="margin-left: 10px;">
                Analyze
            </button>
        </div>
        
        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p>Analyzing...</p>
        </div>
        
        <div class="result" id="result"></div>
    </div>

    <script>
        function uploadFile() {
            const fileInput = document.getElementById('fileInput');
            const file = fileInput.files[0];
            
            if (!file) {
                alert('Please select a file!');
                return;
            }
            
            const reader = new FileReader();
            reader.onload = function(e) {
                const content = e.target.result;
                analyzeMalware(content);
            };
            reader.readAsText(file);
        }
        
        function analyzeMalware(jsonContent) {
            document.getElementById('loading').style.display = 'block';
            document.getElementById('result').style.display = 'none';
            
            try {
                const features = JSON.parse(jsonContent);
                
                fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({features: features})
                })
                .then(response => response.json())
                .then(data => {
                    document.getElementById('loading').style.display = 'none';
                    showResult(data);
                })
                .catch(error => {
                    console.error('Error:', error);
                    alert('Error analyzing file');
                });
            } catch (e) {
                alert('Invalid JSON file');
                document.getElementById('loading').style.display = 'none';
            }
        }
        
        function showResult(data) {
            const resultDiv = document.getElementById('result');
            const isMalware = data.is_malware;
            
            resultDiv.className = 'result ' + (isMalware ? 'malware' : 'benign');
            resultDiv.style.display = 'block';
            
            const statusClass = isMalware ? 'malware' : 'benign';
            const statusText = isMalware ? '⚠️ MALWARE DETECTED' : '✅ SAFE (Benign)';
            
            resultDiv.innerHTML = `
                <div class="result-box">
                    <div class="status ${statusClass}">${statusText}</div>
                    <div class="confidence">
                        Confidence: ${(data.malware_confidence * 100).toFixed(2)}%
                    </div>
                    ${isMalware ? `
                        <div class="result-box">
                            <h3>Malware Family: ${data.family}</h3>
                            <p>Family Confidence: ${(data.family_confidence * 100).toFixed(2)}%</p>
                        </div>
                    ` : ''}
                </div>
            `;
        }
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        features = data['features']
        
        # Convert to numpy array
        if isinstance(features, list):
            features = np.array(features)
        
        result = predict_malware(features)
        
        if result is None:
            return jsonify({'error': 'Models not loaded'}), 500
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    print("Loading models...")
    load_models()
    print("Starting web server...")
    app.run(debug=True, host='0.0.0.0', port=5000)

