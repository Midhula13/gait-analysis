#!/usr/bin/env python3
"""
Generate HTML Report from Gait Analysis
Create a visually appealing report from video analysis results
"""

import json
import os
from datetime import datetime
from gait_analyzer import GaitAnalyzer


def create_html_report(metrics, video_path, output_path=None):
    """Generate a comprehensive HTML report"""
    
    if output_path is None:
        base_name = os.path.splitext(video_path)[0]
        output_path = f"{base_name}_report.html"
    
    # Determine gait status
    if metrics['is_abnormal']:
        status_class = 'abnormal'
        status_text = f'⚠️ ABNORMAL GAIT - {metrics["abnormal_reason"]}'
    else:
        status_class = 'normal'
        status_text = '✅ Normal Gait'
    
    # Determine symmetry status
    if metrics['gait_symmetry'] >= 80:
        symmetry_status = 'excellent'
        symmetry_text = 'Excellent'
    elif metrics['gait_symmetry'] >= 60:
        symmetry_status = 'good'
        symmetry_text = 'Good'
    elif metrics['gait_symmetry'] >= 40:
        symmetry_status = 'fair'
        symmetry_text = 'Fair'
    else:
        symmetry_status = 'poor'
        symmetry_text = 'Poor'
    
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Gait Analysis Report</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: #e8e8e8;
            min-height: 100vh;
            padding: 20px;
        }}
        
        .report-container {{
            max-width: 1000px;
            margin: 0 auto;
            background: rgba(255, 255, 255, 0.05);
            border-radius: 20px;
            padding: 30px;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }}
        
        .header {{
            text-align: center;
            margin-bottom: 30px;
            padding-bottom: 20px;
            border-bottom: 2px solid rgba(255, 255, 255, 0.1);
        }}
        
        .header h1 {{
            font-size: 2.5em;
            background: linear-gradient(90deg, #00d9ff, #00ff88);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 10px;
        }}
        
        .header .subtitle {{
            color: #888;
            font-size: 1.1em;
        }}
        
        .status-banner {{
            padding: 20px;
            border-radius: 15px;
            text-align: center;
            font-size: 1.5em;
            font-weight: bold;
            margin-bottom: 30px;
        }}
        
        .status-banner.normal {{
            background: linear-gradient(90deg, rgba(0, 255, 136, 0.2), rgba(0, 255, 136, 0.1));
            border: 2px solid #00ff88;
            color: #00ff88;
        }}
        
        .status-banner.abnormal {{
            background: linear-gradient(90deg, rgba(255, 107, 107, 0.2), rgba(255, 107, 107, 0.1));
            border: 2px solid #ff6b6b;
            color: #ff6b6b;
        }}
        
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        
        .metric-card {{
            background: rgba(255, 255, 255, 0.05);
            border-radius: 15px;
            padding: 20px;
            text-align: center;
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }}
        
        .metric-card:hover {{
            transform: translateY(-5px);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        }}
        
        .metric-card.large {{
            grid-column: span 2;
            background: linear-gradient(135deg, rgba(0, 217, 255, 0.1), rgba(0, 255, 136, 0.1));
        }}
        
        .metric-icon {{
            font-size: 2.5em;
            margin-bottom: 10px;
        }}
        
        .metric-value {{
            font-size: 2em;
            font-weight: bold;
            color: #00d9ff;
            margin-bottom: 5px;
        }}
        
        .metric-label {{
            color: #888;
            font-size: 0.9em;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        
        .metric-detail {{
            font-size: 0.8em;
            color: #666;
            margin-top: 10px;
        }}
        
        .progress-section {{
            margin-bottom: 30px;
        }}
        
        .progress-item {{
            margin-bottom: 20px;
        }}
        
        .progress-label {{
            display: flex;
            justify-content: space-between;
            margin-bottom: 8px;
        }}
        
        .progress-bar {{
            height: 12px;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 6px;
            overflow: hidden;
        }}
        
        .progress-fill {{
            height: 100%;
            border-radius: 6px;
            transition: width 1s ease;
        }}
        
        .progress-fill.excellent {{ background: linear-gradient(90deg, #00ff88, #00d9ff); }}
        .progress-fill.good {{ background: linear-gradient(90deg, #00d9ff, #00ff88); }}
        .progress-fill.fair {{ background: linear-gradient(90deg, #ffc107, #ff9800); }}
        .progress-fill.poor {{ background: linear-gradient(90deg, #ff6b6b, #ff5252); }}
        
        .info-section {{
            background: rgba(255, 255, 255, 0.03);
            border-radius: 15px;
            padding: 20px;
            margin-top: 20px;
        }}
        
        .info-section h3 {{
            color: #00d9ff;
            margin-bottom: 15px;
            font-size: 1.2em;
        }}
        
        .info-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
        }}
        
        .info-item {{
            display: flex;
            justify-content: space-between;
            padding: 10px;
            background: rgba(255, 255, 255, 0.05);
            border-radius: 8px;
        }}
        
        .footer {{
            text-align: center;
            margin-top: 30px;
            padding-top: 20px;
            border-top: 2px solid rgba(255, 255, 255, 0.1);
            color: #666;
        }}
        
        @media print {{
            body {{
                background: white;
                color: black;
            }}
            .report-container {{
                background: white;
                border: 1px solid #ddd;
            }}
        }}
    </style>
</head>
<body>
    <div class="report-container">
        <div class="header">
            <h1>Gait Analysis Report</h1>
            <p class="subtitle">Generated on {datetime.now().strftime('%B %d, %Y at %H:%M')}</p>
        </div>
        
        <div class="status-banner {status_class}">
            {status_text}
        </div>
        
        <div class="metrics-grid">
            <div class="metric-card large">
                <div class="metric-icon">Steps</div>
                <div class="metric-value">{metrics['step_count']}</div>
                <div class="metric-label">Total Steps</div>
                <div class="metric-detail">
                    Left: {metrics['left_step_count']} | Right: {metrics['right_step_count']}
                </div>
            </div>
            
            <div class="metric-card">
                <div class="metric-icon">Cadence</div>
                <div class="metric-value">{metrics['cadence']:.1f}</div>
                <div class="metric-label">Cadence (spm)</div>
            </div>
            
            <div class="metric-card">
                <div class="metric-icon">Speed</div>
                <div class="metric-value">{metrics['walking_speed']:.1f}</div>
                <div class="metric-label">Speed (px/s)</div>
            </div>
            
            <div class="metric-card">
                <div class="metric-icon">Stride</div>
                <div class="metric-value">{metrics['stride_length']:.1f}</div>
                <div class="metric-label">Stride (px)</div>
            </div>
            
            <div class="metric-card">
                <div class="metric-icon">Step</div>
                <div class="metric-value">{metrics['step_length']:.1f}</div>
                <div class="metric-label">Step Length</div>
            </div>
        </div>
        
        <div class="progress-section">
            <h3 style="color: #00d9ff; margin-bottom: 20px;">Analysis Metrics</h3>
            
            <div class="progress-item">
                <div class="progress-label">
                    <span>Gait Symmetry - {symmetry_text}</span>
                    <span>{metrics['gait_symmetry']:.1f}%</span>
                </div>
                <div class="progress-bar">
                    <div class="progress-fill {symmetry_status}" style="width: {metrics['gait_symmetry']}%"></div>
                </div>
            </div>
            
            <div class="progress-item">
                <div class="progress-label">
                    <span>Stance Phase</span>
                    <span>{metrics['stance_ratio']:.1f}%</span>
                </div>
                <div class="progress-bar">
                    <div class="progress-fill good" style="width: {metrics['stance_ratio']}%"></div>
                </div>
            </div>
            
            <div class="progress-item">
                <div class="progress-label">
                    <span>Double Support</span>
                    <span>{metrics['double_support_ratio']:.1f}%</span>
                </div>
                <div class="progress-bar">
                    <div class="progress-fill" style="width: {metrics['double_support_ratio']}%; background: linear-gradient(90deg, #9c27b0, #e040fb);"></div>
                </div>
            </div>
            
            <div class="progress-item">
                <div class="progress-label">
                    <span>Analysis Confidence</span>
                    <span>{metrics['confidence']:.1f}%</span>
                </div>
                <div class="progress-bar">
                    <div class="progress-fill {'excellent' if metrics['confidence'] >= 80 else 'good' if metrics['confidence'] >= 60 else 'fair'}" style="width: {metrics['confidence']}%"></div>
                </div>
            </div>
        </div>
        
        <div class="info-section">
            <h3>Analysis Details</h3>
            <div class="info-grid">
                <div class="info-item">
                    <span>Stride Time:</span>
                    <span>{metrics['stride_time']:.3f}s</span>
                </div>
                <div class="info-item">
                    <span>Stance Time:</span>
                    <span>{metrics['stance_time']:.3f}s</span>
                </div>
                <div class="info-item">
                    <span>Swing Time:</span>
                    <span>{metrics['swing_time']:.3f}s</span>
                </div>
                <div class="info-item">
                    <span>Vertical Motion:</span>
                    <span>{metrics['vertical_motion']:.1f}</span>
                </div>
                <div class="info-item">
                    <span>Horizontal Motion:</span>
                    <span>{metrics['horizontal_motion']:.1f}</span>
                </div>
                <div class="info-item">
                    <span>Frames Analyzed:</span>
                    <span>{metrics['frame_count']}</span>
                </div>
            </div>
        </div>
        
        <div class="footer">
            <p>Gait Analysis System | Powered by OpenCV & Computer Vision</p>
            <p>Video: {os.path.basename(video_path)}</p>
        </div>
    </div>
</body>
</html>"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"📄 HTML report generated: {output_path}")
    return output_path


def analyze_and_generate_report(video_path, show_video=False, generate_html=True):
    """Analyze video and generate report"""
    import cv2
    
    print(f"\nAnalyzing video: {video_path}")
    
    # Initialize analyzer
    analyzer = GaitAnalyzer()
    
    # Open video file
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file")
        return None
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {width}x{height} @ {fps:.1f} FPS, {total_frames} frames")
    
    frame_count = 0
    last_percent = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Show progress
        if total_frames > 0:
            percent = int(frame_count * 100 / total_frames)
            if percent > last_percent:
                print(f"\rProgress: {percent}% ({frame_count}/{total_frames})", end="", flush=True)
                last_percent = percent
        
        # Analyze frame
        _, metrics = analyzer.analyze_frame(frame)
        
        # Show video if requested
        if show_video:
            cv2.imshow("Analysis", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    print()  # New line
    cap.release()
    if show_video:
        cv2.destroyAllWindows()
    
    # Get final metrics
    final_metrics = analyzer._get_metrics_dict()
    
    # Generate HTML report
    if generate_html:
        report_path = create_html_report(final_metrics, video_path)
    
    return final_metrics


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python generate_report.py <video_file> [--show]")
        sys.exit(1)
    
    video_path = sys.argv[1]
    show_video = '--show' in sys.argv
    
    metrics = analyze_and_generate_report(video_path, show_video)
    
    if metrics:
        print("\n✅ Analysis complete!")
