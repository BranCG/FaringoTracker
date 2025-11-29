import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from processor import process_video
import uuid

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
PROCESSED_FOLDER = 'processed'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    filename = str(uuid.uuid4()) + "_" + file.filename
    input_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(input_path)
    
    # Get lines from request
    import json
    lines = []
    if 'lines' in request.form:
        try:
            lines = json.loads(request.form['lines'])
        except:
            print("Error parsing lines")
    
    # Process the video
    output_filename = "processed_" + filename
    output_path = os.path.join(PROCESSED_FOLDER, output_filename)
    
    try:
        process_video(input_path, output_path, lines)
        return jsonify({
            'message': 'Video processed successfully',
            'original_url': f'/uploads/{filename}',
            'processed_url': f'/processed/{output_filename}'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route('/processed/<filename>')
def processed_file(filename):
    return send_from_directory(PROCESSED_FOLDER, filename)

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'ok'}), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
