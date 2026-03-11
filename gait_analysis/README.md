# 🚶 Real-time Gait Analysis System

Advanced computer vision-based gait analysis system that analyzes walking patterns from video input (webcam or uploaded videos).

## ✨ Features

- **Real-time Analysis**: Process video streams from webcam
- **Video Upload**: Upload video files for analysis
- **Comprehensive Metrics**: Step count, cadence, speed, symmetry, and more
- **Gait Phase Detection**: Identifies stance, swing, and loading phases
- **Abnormal Gait Detection**: Alerts for irregular walking patterns
- **Visual Reports**: Generate HTML reports with detailed analysis
- **Data Export**: Export analysis data in JSON format
- **Interactive Dashboard**: Real-time charts and visualizations

## 📊 Analysis Metrics

| Metric | Description |
|--------|-------------|
| **Step Count** | Total number of steps detected |
| **Cadence** | Steps per minute |
| **Walking Speed** | Speed in pixels/second |
| **Stride Length** | Distance between consecutive steps |
| **Step Length** | Average step length |
| **Gait Symmetry** | Left/right leg motion balance (0-100%) |
| **Stance Phase** | Percentage of gait cycle with foot on ground |
| **Swing Phase** | Percentage of gait cycle with foot in air |
| **Double Support** | Time both feet are on ground |
| **Confidence** | Analysis reliability percentage |

## 🚀 Quick Start

### Option 1: Web Dashboard (Recommended)

1. **Start the server**:
   ```bash
   cd gait_analysis
   python app.py
   ```

2. **Open in browser**: Navigate to `http://localhost:5000`

3. **Use the dashboard**:
   - Click "Start Webcam" for live analysis
   - Upload a video file for video analysis
   - View real-time metrics and charts
   - Export data using the "Export Data" button

### Option 2: Command Line Analysis

**Quick console output**:
```bash
cd gait_analysis
python analyze_video.py your_video.mp4
```

**With progress visualization**:
```bash
python analyze_video.py your_video.mp4 --show
```

**Save results to JSON**:
```bash
python analyze_video.py your_video.mp4 --save
```

### Option 3: Generate HTML Report

**Create visual report**:
```bash
cd gait_analysis
python generate_report.py your_video.mp4
```

This generates a beautifully formatted HTML report with all metrics.

## 📁 File Structure

```
gait_analysis/
├── app.py              # Flask web application
├── gait_analyzer.py    # Core analysis algorithms
├── analyze_video.py    # Command-line video analysis
├── generate_report.py  # HTML report generator
├── test_gait.py        # Simple webcam test
├── templates/
│   └── index.html      # Web dashboard interface
├── static/
│   └── style.css       # Dashboard styles
├── uploads/            # Uploaded videos and exports
└── requirements.txt   # Python dependencies
```

## 📦 Installation

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Or install individually**:
   ```bash
   pip install Flask opencv-python numpy
   ```

## 💻 Usage Examples

### Web Dashboard

```bash
# Start the web server
python app.py
# Then open http://localhost:5000
```

### Command Line

```bash
# Analyze video with console output
python analyze_video.py video.mp4

# Analyze with video preview
python analyze_video.py video.mp4 --show

# Analyze and save JSON results
python analyze_video.py video.mp4 --save

# Analyze, show, and save
python analyze_video.py video.mp4 --show --save
```

### Generate Report

```bash
# Generate HTML report
python generate_report.py video.mp4

# With video preview
python generate_report.py video.mp4 --show
```

## 🎯 Best Practices for Video Upload

For optimal analysis results:
- **View**: Side or back view of the person walking
- **Visibility**: Person fully visible from head to toe
- **Background**: Plain, uncluttered background
- **Speed**: Normal walking pace
- **Lighting**: Good, even lighting
- **Camera**: Stable camera position

## 🔧 API Endpoints (Web Dashboard)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main dashboard |
| `/video_feed` | GET | MJPEG video stream |
| `/metrics` | GET | Current analysis metrics |
| `/metrics_history` | GET | Historical metrics for charts |
| `/start` | POST | Start webcam analysis |
| `/upload_video` | POST | Upload and analyze video |
| `/stop` | POST | Stop analysis |
| `/reset` | POST | Reset metrics |
| `/export` | POST | Export data as JSON |
| `/calibrate` | POST | Calibrate for better accuracy |

## ⚠️ Abnormal Gait Detection

The system automatically detects abnormal gait patterns:

- **Sudden Stops**: Extended periods without movement
- **Irregular Step Timing**: Highly variable step intervals
- **Asymmetric Gait**: Left/right imbalance > 30%
- **Abnormal Cadence**: < 30 spm (too slow) or > 180 spm (running?)
- **Excessive Motion**: Unusual movement patterns

## 📈 Sample Output

```
============================================================
  GAIT ANALYSIS SUMMARY
============================================================
Video File: walking_video.mp4
Analysis Time: 2024-01-15 14:30:00
------------------------------------------------------------

📊 PRIMARY METRICS:
  👣 Total Steps:        45
     - Left Steps:       22
     - Right Steps:      23
  ⏱️ Cadence:            95.5 steps/minute
  💨 Walking Speed:      125.3 pixels/second
  📏 Stride Length:     78.5 pixels
  📐 Step Length:       42.1 pixels

🔬 ADVANCED METRICS:
  ⚖️  Gait Symmetry:     92.5%
  🦶 Stance Phase:       60.0%
  🦶 Swing Phase:        40.0%
  ⏱️  Stride Time:       0.631 seconds
  📊 Double Support:     20.0%

🎯 STATUS:
  ✅ Normal Gait

📈 Analysis Confidence:  85.2%
  Total Frames Analyzed:  1250
============================================================
```

## 🐛 Troubleshooting

### Camera Not Opening
```bash
# Check camera index (usually 0 for built-in, 1 for external)
python -c "import cv2; cap = cv2.VideoCapture(0); print(cap.isOpened())"
```

### Poor Analysis Quality
- Ensure good lighting
- Keep camera stable
- Use plain background
- Record from side/back view
- Calibrate using person height and distance

### Slow Performance
- Use lower resolution videos
- Close other applications
- Ensure sufficient system resources

## 🤝 Contributing

Feel free to enhance the system:
- Improve leg detection algorithms
- Add ML-based gait classification
- Enhance visualization
- Add more metrics

## 📄 License

Open source - feel free to use and modify.

## 🙏 Acknowledgments

- OpenCV for computer vision capabilities
- Flask for web framework
- Chart.js for visualizations
