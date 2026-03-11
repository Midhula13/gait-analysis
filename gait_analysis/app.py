"""
Real-time Gait Analysis Web Dashboard
Flask application with video streaming and gait metrics display
Supports both webcam and video file input
"""

from flask import Flask, render_template, Response, jsonify, request, send_file
import cv2
import numpy as np
import threading
import time
import winsound
import os
import sys
import json
from datetime import datetime
from collections import deque

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__)

# Global instances
cap = None
is_running = False
video_thread = None
input_source = "webcam"
video_path = None
upload_folder = "uploads"
source_version = 0  # Increment when source changes
os.makedirs(upload_folder, exist_ok=True)

# Metrics history for charting
metrics_history = {
    'timestamps': deque(maxlen=100),
    'cadence': deque(maxlen=100),
    'speed': deque(maxlen=100),
    'symmetry': deque(maxlen=100),
    'vertical_motion': deque(maxlen=100),
    'step_count': deque(maxlen=100)
}

# For browser compatibility
MIME_TYPE_MJPEG = "multipart/x-mixed-replace; boundary=frame"


def get_gait_analyzer():
    """Lazy import to avoid circular issues"""
    from gait_analyzer import GaitAnalyzer
    return GaitAnalyzer()


gait_analyzer = None


def get_analyzer():
    """Get or create gait analyzer instance"""
    global gait_analyzer
    if gait_analyzer is None:
        from gait_analyzer import GaitAnalyzer
        gait_analyzer = GaitAnalyzer()
    return gait_analyzer


def generate_frames():
    """Generator for video frames with enhanced analysis"""
    global cap, is_running, metrics_history, input_source, source_version
    
    analyzer = get_analyzer()
    start_time = time.time()
    last_version = source_version
    
    while is_running and cap is not None:
        # Check if source changed
        if source_version != last_version:
            # Reset analyzer for new source
            analyzer.reset()
            
            # Clear metrics history
            metrics_history['timestamps'].clear()
            metrics_history['cadence'].clear()
            metrics_history['speed'].clear()
            metrics_history['symmetry'].clear()
            metrics_history['vertical_motion'].clear()
            metrics_history['step_count'].clear()
            
            start_time = time.time()
            last_version = source_version
        
        ret, frame = cap.read()
        if not ret:
            # For video files, loop back to beginning
            if input_source == "video":
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break
        
        # Analyze frame
        analyzed_frame, metrics = analyzer.analyze_frame(frame)
        
        # Update metrics history
        current_time = time.time() - start_time
        metrics_history['timestamps'].append(current_time)
        metrics_history['cadence'].append(metrics['cadence'])
        metrics_history['speed'].append(metrics['walking_speed'])
        metrics_history['symmetry'].append(metrics['gait_symmetry'])
        metrics_history['vertical_motion'].append(metrics['vertical_motion'])
        metrics_history['step_count'].append(metrics['step_count'])
        
        # Encode frame as JPEG
        _, buffer = cv2.imencode('.jpg', analyzed_frame, 
                                 [cv2.IMWRITE_JPEG_QUALITY, 85])
        
        # Yield frame with proper boundary
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        
        # Play buzzer sound for abnormal gait
        if metrics['is_abnormal'] and is_running:
            try:
                winsound.Beep(800, 100)
            except:
                pass
        
        # Control frame rate (~30 FPS)
        time.sleep(0.033)


@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    """Video streaming endpoint"""
    return Response(
        generate_frames(),
        mimetype=MIME_TYPE_MJPEG
    )


@app.route('/metrics')
def metrics():
    """API endpoint for all gait metrics"""
    analyzer = get_analyzer()
    return jsonify(analyzer._get_metrics_dict())


@app.route('/metrics_history')
def metrics_history_endpoint():
    """API endpoint for metrics history (for charts)"""
    return jsonify({
        'timestamps': list(metrics_history['timestamps']),
        'cadence': list(metrics_history['cadence']),
        'speed': list(metrics_history['speed']),
        'symmetry': list(metrics_history['symmetry']),
        'vertical_motion': list(metrics_history['vertical_motion']),
        'step_count': list(metrics_history['step_count'])
    })


@app.route('/start', methods=['POST'])
def start_analysis():
    """Start gait analysis with webcam"""
    global cap, is_running, input_source, metrics_history, source_version
    
    if not is_running:
        input_source = "webcam"
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            return jsonify({'status': 'error', 'message': 'Could not open camera'})
        
        # Set optimal resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Increment source version to trigger reinitialization
        source_version += 1
        
        # Reset analyzer and metrics history
        analyzer = get_analyzer()
        analyzer.reset()
        
        # Clear metrics history
        metrics_history['timestamps'].clear()
        metrics_history['cadence'].clear()
        metrics_history['speed'].clear()
        metrics_history['symmetry'].clear()
        metrics_history['vertical_motion'].clear()
        metrics_history['step_count'].clear()
        
        is_running = True
        
        return jsonify({
            'status': 'success', 
            'message': 'Webcam analysis started',
            'input_source': 'webcam'
        })
    
    return jsonify({'status': 'info', 'message': 'Analysis already running'})


@app.route('/upload_video', methods=['POST'])
def upload_video():
    """Upload and analyze a video file"""
    global cap, is_running, input_source, video_path, metrics_history, source_version
    
    if 'video' not in request.files:
        return jsonify({'status': 'error', 'message': 'No video file provided'})
    
    video = request.files['video']
    if video.filename == '':
        return jsonify({'status': 'error', 'message': 'No file selected'})
    
    # Stop any running analysis
    if is_running:
        is_running = False
        if cap:
            cap.release()
            cap = None
        time.sleep(0.5)
    
    # Increment source version to trigger reinitialization
    source_version += 1
    
    # Save uploaded video
    safe_filename = f"upload_{int(time.time())}_{video.filename}"
    video_path = os.path.join(upload_folder, safe_filename)
    video.save(video_path)
    
    # Open video file
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return jsonify({'status': 'error', 'message': 'Could not open video file'})
    
    input_source = "video"
    
    # Reset analyzer and metrics history
    analyzer = get_analyzer()
    analyzer.reset()
    
    metrics_history['timestamps'].clear()
    metrics_history['cadence'].clear()
    metrics_history['speed'].clear()
    metrics_history['symmetry'].clear()
    metrics_history['vertical_motion'].clear()
    metrics_history['step_count'].clear()
    
    # Start analysis
    is_running = True
    
    return jsonify({
        'status': 'success', 
        'message': f'Video analysis started: {video.filename}',
        'filename': video.filename,
        'input_source': 'video'
    })


@app.route('/stop', methods=['POST'])
def stop_analysis():
    """Stop gait analysis"""
    global cap, is_running
    
    if is_running:
        is_running = False
        
        if cap:
            cap.release()
            cap = None
        
        return jsonify({'status': 'success', 'message': 'Analysis stopped'})
    
    return jsonify({'status': 'info', 'message': 'Analysis not running'})


@app.route('/reset', methods=['POST'])
def reset_analysis():
    """Reset gait analysis metrics"""
    global metrics_history
    
    analyzer = get_analyzer()
    analyzer.reset()
    
    metrics_history['timestamps'].clear()
    metrics_history['cadence'].clear()
    metrics_history['speed'].clear()
    metrics_history['symmetry'].clear()
    metrics_history['vertical_motion'].clear()
    metrics_history['step_count'].clear()
    
    return jsonify({'status': 'success', 'message': 'Metrics reset'})


@app.route('/buzzer', methods=['POST'])
def trigger_buzzer():
    """Trigger buzzer sound"""
    try:
        frequencies = [600, 800, 1000, 800]
        for freq in frequencies:
            winsound.Beep(freq, 50)
        return jsonify({'status': 'success', 'message': 'Buzzer played'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})


@app.route('/export', methods=['POST'])
def export_analysis():
    """Export analysis data as JSON"""
    analyzer = get_analyzer()
    data = {
        'export_time': datetime.now().isoformat(),
        'input_source': input_source,
        'metrics': analyzer._get_metrics_dict(),
        'metrics_history': {
            'timestamps': list(metrics_history['timestamps']),
            'cadence': list(metrics_history['cadence']),
            'speed': list(metrics_history['speed']),
            'symmetry': list(metrics_history['symmetry']),
            'vertical_motion': list(metrics_history['vertical_motion']),
            'step_count': list(metrics_history['step_count'])
        }
    }
    
    export_path = os.path.join(upload_folder, f"gait_analysis_{int(time.time())}.json")
    with open(export_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    return send_file(export_path, as_attachment=True, download_name=f"gait_analysis_{int(time.time())}.json")


@app.route('/calibrate', methods=['POST'])
def calibrate_camera():
    """Calibrate for better analysis"""
    data = request.get_json()
    height = data.get('height_cm', 170)  # Person height in cm
    distance = data.get('distance_cm', 200)  # Distance from camera in cm
    
    # Store calibration parameters
    analyzer = get_analyzer()
    # Scale factor: pixels to cm
    analyzer.pixels_per_cm = analyzer.frame_height / height
    
    return jsonify({
        'status': 'success',
        'message': 'Calibration updated',
        'pixels_per_cm': round(analyzer.pixels_per_cm, 2)
    })


if __name__ == '__main__':
    print("=" * 60)
    print("  Real-time Gait Analysis Server")
    print("=" * 60)
    print("\nStarting server...")
    print("Open http://localhost:5000 in your browser")
    print("\nFeatures:")
    print("  - Real-time gait analysis with webcam")
    print("  - Video file upload and analysis")
    print("  - Step detection and counting")
    print("  - Cadence, speed, and stride analysis")
    print("  - Gait symmetry detection")
    print("  - Abnormal gait detection")
    print("  - Real-time metrics visualization")
    print("  - Export analysis data")
    print("=" * 60)
    
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
