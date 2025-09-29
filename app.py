from flask import Flask, render_template, request, redirect, url_for, send_file
from werkzeug.utils import secure_filename
import os
import cv2
from vehicle_distance_system import VehicleDistanceSystem

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['PROCESSED_FOLDER'] = 'processed'
app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 1024  # 1GB limit

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['PROCESSED_FOLDER'], exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'video' not in request.files:
        return render_template('index.html', message='No file part', success=False)

    file = request.files['video']
    if file.filename == '':
        return render_template('index.html', message='No selected file', success=False)

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(input_path)

        # Check video duration (limit to 1.5 minutes)
        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = frame_count / fps if fps > 0 else 0
        cap.release()

        if duration > 90:  # 1.5 minutes
            os.remove(input_path)
            return render_template('index.html', message='Video too long. Please upload a video up to 1.5 minutes.', success=False)

        # Process the video
        try:
            system = VehicleDistanceSystem(model_path='yolov8n.pt')
            output_filename = f"processed_{filename}"
            output_path = os.path.join(app.config['PROCESSED_FOLDER'], output_filename)
            system.process_video(input_path, output_path)

            # Clean up input file
            os.remove(input_path)

            download_link = url_for('download_file', filename=output_filename)
            return render_template('index.html', message='Video processed successfully!', success=True, download_link=download_link)

        except Exception as e:
            # Clean up on error
            if os.path.exists(input_path):
                os.remove(input_path)
            return render_template('index.html', message=f'Error processing video: {str(e)}', success=False)
    else:
        return render_template('index.html', message='Invalid file type. Please upload a video file.', success=False)

@app.route('/download/<filename>')
def download_file(filename):
    return send_file(os.path.join(app.config['PROCESSED_FOLDER'], filename), as_attachment=True)

def allowed_file(filename):
    ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

if __name__ == '__main__':
    app.run(debug=True)
