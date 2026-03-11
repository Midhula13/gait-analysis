#!/usr/bin/env python3
"""
Video Gait Analysis Script
Process a video file and output gait analysis results

Usage:
    python analyze_video.py <video_file_path>
    python analyze_video.py --help
"""

import cv2
import numpy as np
import sys
import os
from datetime import datetime
from gait_analyzer import GaitAnalyzer


def print_analysis_summary(metrics, video_path):
    """Print formatted analysis summary"""
    print("\n" + "="*60)
    print("  GAIT ANALYSIS SUMMARY")
    print("="*60)
    print(f"Video File: {os.path.basename(video_path)}")
    print(f"Analysis Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("-"*60)
    
    print("\nPRIMARY METRICS:")
    print(f"  Steps:        {metrics['step_count']}")
    print(f"     - Left:    {metrics['left_step_count']}")
    print(f"     - Right:   {metrics['right_step_count']}")
    print(f"  Cadence:             {metrics['cadence']:.1f} steps/minute")
    print(f"  Walking Speed:       {metrics['walking_speed']:.1f} pixels/second")
    print(f"  Stride Length:       {metrics['stride_length']:.1f} pixels")
    print(f"  Step Length:         {metrics['step_length']:.1f} pixels")
    
    print("\nADVANCED METRICS:")
    print(f"  Gait Symmetry:       {metrics['gait_symmetry']:.1f}%")
    print(f"  Stance Phase:        {metrics['stance_ratio']:.1f}%")
    print(f"  Swing Phase:         {100 - metrics['stance_ratio']:.1f}%")
    print(f"  Stride Time:         {metrics['stride_time']:.3f} seconds")
    print(f"  Double Support:      {metrics['double_support_ratio']:.1f}%")
    print(f"  Vertical Motion:     {metrics['vertical_motion']:.1f}")
    print(f"  Horizontal Motion:   {metrics['horizontal_motion']:.1f}")
    
    print("\nSTATUS:")
    if metrics['is_abnormal']:
        print(f"  ABNORMAL GAIT DETECTED")
        print(f"  Reason: {metrics['abnormal_reason']}")
    else:
        print(f"  Normal Gait")
    
    print(f"\nAnalysis Confidence:  {metrics['confidence']:.1f}%")
    print(f"  Total Frames:        {metrics['frame_count']}")
    print("="*60 + "\n")


def analyze_video(video_path, show_video=False):
    """Analyze a video file and return metrics"""
    
    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)
    
    print(f"\nProcessing video: {video_path}")
    print("Analyzing gait... (press 'q' to stop early)")
    
    # Initialize analyzer
    analyzer = GaitAnalyzer()
    
    # Open video file
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"❌ Error: Could not open video file: {video_path}")
        sys.exit(1)
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video properties: {width}x{height} @ {fps:.1f} FPS, {total_frames} frames")
    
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
                print(f"\rProgress: {percent}% ({frame_count}/{total_frames} frames)", end="", flush=True)
                last_percent = percent
        
        # Analyze frame
        analyzed_frame, metrics = analyzer.analyze_frame(frame)
        
        # Show video if requested
        if show_video:
            cv2.putText(analyzed_frame, f"Steps: {metrics['step_count']}", (20, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(analyzed_frame, f"Cadence: {metrics['cadence']:.0f} spm", (20, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Gait Analysis", analyzed_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n\nAnalysis stopped early by user")
                break
    
    print()  # New line after progress
    cap.release()
    if show_video:
        cv2.destroyAllWindows()
    
    # Get final metrics
    final_metrics = analyzer._get_metrics_dict()
    
    # Print summary
    print_analysis_summary(final_metrics, video_path)
    
    return final_metrics


def save_analysis_to_file(metrics, video_path, output_path=None):
    """Save analysis results to JSON file"""
    import json
    
    if output_path is None:
        base_name = os.path.splitext(video_path)[0]
        output_path = f"{base_name}_analysis.json"
    
    # Convert numpy types to native Python types
    def convert_to_serializable(obj):
        if hasattr(obj, 'item'):  # numpy types
            return obj.item()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(i) for i in obj]
        return obj
    
    data = {
        'analysis_time': datetime.now().isoformat(),
        'video_file': video_path,
        'metrics': convert_to_serializable(metrics)
    }
    
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Analysis saved to: {output_path}")
    return output_path


def main():
    """Main entry point"""
    
    if len(sys.argv) < 2:
        print(__doc__)
        print("\nUsage examples:")
        print(f"  python {sys.argv[0]} video.mp4")
        print(f"  python {sys.argv[0]} video.mp4 --save")
        print(f"  python {sys.argv[0]} video.mp4 --show")
        sys.exit(1)
    
    video_path = sys.argv[1]
    show_video = '--show' in sys.argv or '-s' in sys.argv
    save_results = '--save' in sys.argv
    
    # Analyze video
    metrics = analyze_video(video_path, show_video=show_video)
    
    # Save results if requested
    if save_results:
        save_analysis_to_file(metrics, video_path)
    
    return metrics


if __name__ == "__main__":
    main()
