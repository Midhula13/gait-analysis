"""
Simple test script to verify gait analyzer works
Run this first to test: python test_gait.py
"""

import cv2
import numpy as np
from gait_analyzer import GaitAnalyzer

def test_with_webcam():
    """Test gait analysis with webcam"""
    print("Testing Gait Analyzer with Webcam...")
    print("Press 'q' to quit, 'r' to reset")
    
    analyzer = GaitAnalyzer()
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Analyze frame
        analyzed_frame, metrics = analyzer.analyze_frame(frame)
        
        # Display results
        cv2.putText(analyzed_frame, f"Steps: {metrics['step_count']}", (20, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(analyzed_frame, f"Status: {'Normal' if not metrics['is_abnormal'] else 'Abnormal'}", (20, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255) if metrics['is_abnormal'] else (0, 255, 0), 2)
        
        cv2.imshow("Gait Analysis Test", analyzed_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            analyzer.reset()
            print("Metrics reset")
    
    cap.release()
    cv2.destroyAllWindows()
    print("Test completed!")

if __name__ == "__main__":
    test_with_webcam()
