import os
import torch
import numpy as np
import cv2
from flask import Flask, render_template, request, url_for, send_from_directory, abort
from PIL import Image
from utils.model_utils import load_model, predict, generate_gradcam, DISEASE_LIST
from utils.preprocessing import preprocess_image
from utils.report_generator import generate_pdf

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['REPORTS_FOLDER'] = 'static/reports'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['REPORTS_FOLDER'], exist_ok=True)

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None

def init_model():
    global model
    try:
        model = load_model(device)
        print(">>> Model loaded successfully on", device)
    except Exception as e:
        print(f">!! Error loading model: {e}")

# Initialize model on startup
init_model()

def get_recent_history():
    """Returns list of recently uploaded files"""
    try:
        files = sorted(
            [os.path.join(app.config['UPLOAD_FOLDER'], f) for f in os.listdir(app.config['UPLOAD_FOLDER']) 
             if f.lower().endswith(('.png', '.jpg', '.jpeg'))],
            key=os.path.getmtime,
            reverse=True
        )
        # Return just filenames, limited to 10
        return [os.path.basename(f) for f in files[:10]]
    except Exception:
        return []

@app.route('/', methods=['GET', 'POST'])
def index():
    history = get_recent_history()
    
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', error='No file part', history=history)
        
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', error='No selected file', history=history)

        if file:
            try:
                # Save Original
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
                file.save(filepath)
                
                if model is None:
                     return render_template('index.html', error='AI Model unavailable. Check server logs.', history=history)

                # Process image
                image = Image.open(filepath).convert("RGB")
                img_tensor = preprocess_image(image)
                
                # Predict
                probs = predict(model, img_tensor, device)
                top_disease = max(probs, key=probs.get)
                target_idx = DISEASE_LIST.index(top_disease)
                
                # GradCAM
                cam = generate_gradcam(model, img_tensor, target_idx, device)
                
                # Overlay
                # Resize original to 224x224 for overlay consistency
                # In a real app we might want to keep original res, but this ensures alignment
                image_resized = image.resize((224, 224)) 
                img_np = np.array(image_resized)
                # Convert RGB (PIL) to BGR (OpenCV)
                img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                
                heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
                overlay = cv2.addWeighted(img_bgr, 0.6, heatmap, 0.4, 0)
                
                overlay_filename = 'gradcam_' + file.filename
                overlay_path = os.path.join(app.config['UPLOAD_FOLDER'], overlay_filename)
                cv2.imwrite(overlay_path, overlay)

                # Generate Report
                # Note: report_generator now saves to static/reports and returns filename
                try:
                    report_filename = generate_pdf(
                        filepath, 
                        overlay_path, 
                        probs, 
                        app.config['REPORTS_FOLDER'], 
                        file.filename
                    )
                except Exception as report_err:
                    print(f"Report generation failed: {report_err}")
                    report_filename = None
                
                # Refresh history
                history = get_recent_history()

                return render_template('index.html', 
                                    original_image=url_for('static', filename=f'uploads/{file.filename}'), 
                                    gradcam_image=url_for('static', filename=f'uploads/{overlay_filename}'), 
                                    predictions=probs,
                                    top_disease=top_disease,
                                    original_filename=file.filename,
                                    history=history) 
            except Exception as e:
                # Log error
                print(f"Processing Error: {e}")
                return render_template('index.html', error=f"Analysis failed: {str(e)}", history=history)

    return render_template('index.html', history=history)

@app.route('/download_report/<filename>')
def download_report_route(filename):
    # Construct expected report filename
    report_filename = f"Report_{os.path.splitext(filename)[0]}.pdf"
    # Ensure it exists
    if not os.path.exists(os.path.join(app.config['REPORTS_FOLDER'], report_filename)):
        abort(404)
        
    return send_from_directory(app.config['REPORTS_FOLDER'], report_filename, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
