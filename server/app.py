import os
import torch
import numpy as np
import cv2
import json
from flask import Flask, request, jsonify, send_from_directory, abort
from PIL import Image

# Import Utils
# Ensure 'server' is in pythonpath or run as module, but relative imports inside utils work if we run from server/
from utils.model_utils import load_model, predict, generate_gradcam, DISEASE_LIST
from utils.preprocessing import preprocess_image
from utils.report_generator import generate_pdf

# Config
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) # DacNet/server
CLIENT_DIR = os.path.join(os.path.dirname(BASE_DIR), 'client') # DacNet/client
UPLOAD_FOLDER = os.path.join(CLIENT_DIR, 'assets', 'uploads')
REPORTS_FOLDER = os.path.join(CLIENT_DIR, 'assets', 'reports')

app = Flask(__name__, static_folder=CLIENT_DIR)

# Ensure dirs exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORTS_FOLDER, exist_ok=True)

# Load Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None

try:
    print(f"Loading model on {device}...")
    model = load_model(device)
    print("Model loaded successfully.")
except Exception as e:
    print(f"CRITICAL: Failed to load model. {e}")

@app.route('/')
def serve_client():
    return send_from_directory(CLIENT_DIR, 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory(CLIENT_DIR, path)

@app.route('/api/analyze', methods=['POST'])
def analyze():
    if model is None:
        return jsonify({'error': 'AI Model is not loaded. Check server logs.'}), 503

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        # Save Original
        safe_filename = file.filename.replace(" ", "_") # Simple sanitization
        filepath = os.path.join(UPLOAD_FOLDER, safe_filename)
        file.save(filepath)

        # Process
        image = Image.open(filepath).convert("RGB")
        img_tensor = preprocess_image(image)

        # Predict
        probs = predict(model, img_tensor, device)
        top_disease = max(probs, key=probs.get)
        target_idx = DISEASE_LIST.index(top_disease)

        # GradCAM
        cam = generate_gradcam(model, img_tensor, target_idx, device)
        
        # Overlay (BGR fix applied)
        image_resized = image.resize((224, 224)) 
        img_np = np.array(image_resized)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img_bgr, 0.6, heatmap, 0.4, 0)
        
        overlay_filename = 'gradcam_' + safe_filename
        overlay_path = os.path.join(UPLOAD_FOLDER, overlay_filename)
        cv2.imwrite(overlay_path, overlay)

        # Generate Report
        try:
            report_filename = generate_pdf(
                filepath, 
                overlay_path, 
                probs, 
                REPORTS_FOLDER, 
                safe_filename
            )
        except Exception as e:
            print(f"Report Generation Error: {e}")
            report_filename = None

        # Return JSON
        return jsonify({
            'success': True,
            'filename': safe_filename,
            'top_disease': top_disease,
            'confidence': probs[top_disease],
            'predictions': probs,
            'original_url': f'/assets/uploads/{safe_filename}',
            'gradcam_url': f'/assets/uploads/{overlay_filename}',
            'report_url': f'/assets/reports/{report_filename}' if report_filename else None
        })

    except Exception as e:
        print(f"Analysis Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    try:
        files = sorted(
            [os.path.join(UPLOAD_FOLDER, f) for f in os.listdir(UPLOAD_FOLDER) 
             if f.lower().endswith(('.png', '.jpg', '.jpeg')) and not f.startswith('gradcam_')],
            key=os.path.getmtime,
            reverse=True
        )
        history_items = []
        for f in files[:10]:
            name = os.path.basename(f)
            history_items.append({
                'filename': name,
                'url': f'/assets/uploads/{name}'
            })
        return jsonify({'history': history_items})
    except Exception as e:
        return jsonify({'history': []})

if __name__ == '__main__':
    print("Starting DacNet Server...")
    print(f"Serving Client from: {CLIENT_DIR}")
    app.run(debug=True, port=5000)
