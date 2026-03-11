"""
Enhanced Gait Analyzer - Improved Computer Vision Based
Features: Motion tracking, step detection, gait symmetry, phase detection
"""

import cv2
import numpy as np
import time
from collections import deque
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any


@dataclass
class GaitMetrics:
    """Data class for storing gait metrics"""
    step_count: int = 0
    cadence: float = 0.0  # steps per minute
    walking_speed: float = 0.0  # pixels per second
    stride_length: float = 0.0  # pixels
    stride_time: float = 0.0  # seconds
    stance_time: float = 0.0  # seconds
    swing_time: float = 0.0  # seconds
    stance_ratio: float = 0.0  # stance phase percentage
    vertical_motion: float = 0.0
    horizontal_motion: float = 0.0
    gait_symmetry: float = 0.0  # 0-100, 100 = perfectly symmetric
    left_step_count: int = 0
    right_step_count: int = 0
    step_length: float = 0.0  # average step length
    double_support_ratio: float = 0.0  # percentage of gait cycle in double support
    is_abnormal: bool = False
    abnormal_reason: str = ""
    confidence: float = 0.0  # analysis confidence


class GaitAnalyzer:
    """Enhanced Gait Analyzer with improved motion analysis"""
    
    def __init__(self, frame_width: int = 640, frame_height: int = 480):
        # Frame dimensions
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # Background subtractor with improved parameters
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            detectShadows=False, history=500, varThreshold=16
        )
        
        # Previous frames for differencing
        self.prev_frame = None
        self.prev_gray = None
        self.prev_mask = None
        
        # Motion history for smoothing
        self.motion_history = deque(maxlen=30)
        
        # Detection thresholds - optimized for better accuracy
        self.thresholds = {
            'min_motion_area': 200,
            'max_motion_area': 200000,
            'min_step_height': 5,
            'max_step_height': 300,
            'min_step_interval': 0.15,  # minimum time between steps (seconds)
            'max_step_interval': 2.0,   # maximum time between steps
            'min_step_detect': 3,       # minimum motion for step detection (lowered)
            'max_step_detect': 250,     # maximum motion for step detection
            'min_speed': 0.5,
            'max_speed': 800.0,
            'symmetry_threshold': 50,   # below this = asymmetric gait (lowered)
            'stance_ratio_normal': (0.5, 0.7),
            'swing_ratio_normal': (0.3, 0.5),
        }
        
        # State tracking
        self.last_step_time = time.time()
        self.last_left_step = time.time()
        self.last_right_step = time.time()
        self.gait_start_time = None
        self.stop_start_time = None
        self.is_initialized = False
        
        # Body tracking
        self.body_centroid = None
        self.prev_body_centroid = None
        self.body_y_history = deque(maxlen=30)
        
        # Leg tracking
        self.left_leg_y = None
        self.right_leg_y = None
        self.prev_left_y = None
        self.prev_right_y = None
        self.left_leg_history = deque(maxlen=30)
        self.right_leg_history = deque(maxlen=30)
        
        # Vertical motion tracking for step detection
        self.vertical_motion_history = deque(maxlen=50)
        self.last_peak_time = None
        self.peak_threshold = 0.0
        
        # Centroid tracking
        self.centroid_history = deque(maxlen=100)
        self.trajectory_points = deque(maxlen=200)
        
        # Motion magnitude history
        self.motion_magnitude_history = deque(maxlen=30)
        
        # Frame counter
        self.frame_count = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # Gait phase detection
        self.gait_phases = []
        self.current_phase = "stance"
        self.phase_start_time = time.time()
        
        # Symmetry analysis
        self.left_motion_history = deque(maxlen=50)
        self.right_motion_history = deque(maxlen=50)
        
        # Motion tracking for step detection
        self.frame_motions = deque(maxlen=10)
        self.step_signal = deque(maxlen=50)
        
        # Confidence calculation
        self.analysis_confidence = 0.0
        
        # Gait parameters - call after all attributes are initialized
        self.reset_metrics()
        
    def reset_metrics(self):
        """Reset all gait metrics to initial values"""
        self.step_count = 0
        self.left_step_count = 0
        self.right_step_count = 0
        
        # Timing metrics
        self.cadence = 0.0
        self.walking_speed = 0.0
        self.stride_length = 0.0
        self.stride_time = 0.0
        self.stance_time = 0.0
        self.swing_time = 0.0
        self.stance_ratio = 0.6
        self.step_length = 0.0
        self.double_support_ratio = 20.0
        
        # Motion metrics
        self.vertical_motion = 0.0
        self.horizontal_motion = 0.0
        self.gait_symmetry = 100.0
        
        # Step timing history
        self.step_times = deque(maxlen=50)
        self.left_step_times = deque(maxlen=25)
        self.right_step_times = deque(maxlen=25)
        self.step_intervals = deque(maxlen=30)
        
        # Motion history
        self.centroid_history.clear()
        self.trajectory_points.clear()
        self.motion_history.clear()
        self.left_leg_history.clear()
        self.right_leg_history.clear()
        self.left_motion_history.clear()
        self.right_motion_history.clear()
        self.motion_magnitude_history.clear()
        self.vertical_motion_history.clear()
        self.frame_motions.clear()
        self.step_signal.clear()
        self.body_y_history.clear()
        
        # State
        self.is_abnormal = False
        self.abnormal_reason = ""
        self.gait_start_time = None
        self.stop_start_time = None
        self.last_step_time = time.time()
        self.last_left_step = time.time()
        self.last_right_step = time.time()
        self.current_phase = "stance"
        self.phase_start_time = time.time()
        self.last_peak_time = None
        self.peak_threshold = 2.0
        
    def apply_background_subtraction(self, frame: np.ndarray) -> np.ndarray:
        """Apply improved MOG2 background subtraction"""
        fg_mask = self.bg_subtractor.apply(frame, learningRate=0.01)
        return fg_mask
    
    def apply_morphological_operations(self, mask: np.ndarray) -> np.ndarray:
        """Apply morphological operations to clean up the mask"""
        # Use elliptical kernel for better shape preservation
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Additional dilation for better silhouette capture
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.dilate(mask, kernel_dilate, iterations=1)
        
        # Remove small noise
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.thresholds['min_motion_area']:
                cv2.drawContours(mask, [contour], -1, 0, -1)
        
        return mask
    
    def apply_frame_differencing(self, current_gray: np.ndarray, prev_gray: np.ndarray) -> np.ndarray:
        """Apply frame differencing with adaptive threshold"""
        if prev_gray is None:
            return None
        
        frame_diff = cv2.absdiff(current_gray, prev_gray)
        
        # Adaptive thresholding
        mean_diff = np.mean(frame_diff)
        _, motion_mask = cv2.threshold(
            frame_diff, max(8, int(mean_diff * 1.2)), 255, cv2.THRESH_BINARY
        )
        
        return motion_mask
    
    def compute_optical_flow(self, current_gray: np.ndarray, prev_gray: np.ndarray, 
                             mask: Optional[np.ndarray] = None) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Compute dense optical flow for motion analysis"""
        if prev_gray is None:
            return None, None, None
        
        try:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, current_gray, None,
                0.5, 5, 15, 3, 7, 1.5, 0
            )
            
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            
            if mask is not None:
                mag = cv2.bitwise_and(mag, mag, mask=mask.astype(np.uint8))
            
            return mag, ang, flow
            
        except Exception:
            return None, None, None
    
    def detect_body(self, mask: np.ndarray, frame_shape: Tuple) -> Optional[Tuple[int, int]]:
        """Detect body centroid from motion mask"""
        h, w = mask.shape
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # Get largest contour (person silhouette)
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        if area < self.thresholds['min_motion_area']:
            return None
        
        # Calculate centroid
        M = cv2.moments(largest_contour)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            return (cx, cy)
        
        return None
    
    def detect_body_regions(self, mask: np.ndarray, frame_shape: Tuple) -> Dict[str, Tuple]:
        """Detect different body regions from silhouette"""
        h, w = mask.shape
        regions = {}
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return regions
        
        # Get largest contour (person silhouette)
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        if area < self.thresholds['min_motion_area']:
            return regions
        
        # Calculate bounding box
        x, y, bw, bh = cv2.boundingRect(largest_contour)
        
        # Define body regions based on bounding box
        regions['body'] = (x, y, bw, bh)
        regions['head'] = (x + bw//3, y, bw//3, bh//4)
        regions['torso'] = (x, y + bh//4, bw, bh//2)
        regions['left_leg'] = (x, y + 3*bh//4, bw//2 - 2, bh//4 + 2)
        regions['right_leg'] = (x + bw//2 + 2, y + 3*bh//4, bw//2 - 2, bh//4 + 2)
        
        return regions
    
    def detect_legs_improved(self, mask: np.ndarray, frame_shape: Tuple, 
                             body_bbox: Optional[Tuple] = None) -> Tuple[Optional[int], Optional[int]]:
        """Improved leg detection using lower half of body"""
        h, w = mask.shape
        
        if body_bbox is not None:
            # Use body bounding box for leg region
            x, y, bw, bh = body_bbox
            leg_y = y + int(0.65 * bh)  # Start from lower part of body
            leg_h = bh - int(0.65 * bh)
            lower_half = mask[leg_y:leg_y+leg_h, x:x+bw]
            offset_x = x
            offset_y = leg_y
        else:
            # Fall back to lower half of frame
            lower_half = mask[h//2:, :]
            offset_x = 0
            offset_y = h//2
        
        contours, _ = cv2.findContours(lower_half, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        left_y = None
        right_y = None
        
        if contours:
            # Sort by area and take top 4
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:4]
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < self.thresholds['min_motion_area']:
                    continue
                
                M = cv2.moments(contour)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"]) + offset_x
                    cy = int(M["m01"] / M["m00"]) + offset_y
                    
                    # Determine if left or right leg based on x position relative to body
                    if body_bbox is not None:
                        body_center_x = body_bbox[0] + body_bbox[2] // 2
                        if cx < body_center_x:
                            if left_y is None or cy > left_y:
                                left_y = cy
                        else:
                            if right_y is None or cy > right_y:
                                right_y = cy
                    else:
                        # Use frame center
                        frame_center = w // 2
                        if cx < frame_center:
                            if left_y is None or cy > left_y:
                                left_y = cy
                        else:
                            if right_y is None or cy > right_y:
                                right_y = cy
        
        # Smooth with history
        if left_y is not None:
            self.left_leg_history.append(left_y)
            left_y = int(np.median(self.left_leg_history))
        
        if right_y is not None:
            self.right_leg_history.append(right_y)
            right_y = int(np.median(self.right_leg_history))
        
        return left_y, right_y
    
    def detect_steps_from_motion(self, vertical_motion: float, current_time: float) -> Tuple[bool, Optional[str], float]:
        """Detect steps from vertical motion peaks"""
        step_detected = False
        step_leg = None
        motion_magnitude = 0
        
        # Add to history
        self.vertical_motion_history.append(vertical_motion)
        self.frame_motions.append(vertical_motion)
        
        if len(self.vertical_motion_history) < 5:
            return False, None, 0
        
        # Calculate adaptive threshold based on recent motion
        recent_motions = list(self.vertical_motion_history)[-10:]
        self.peak_threshold = np.mean(recent_motions) + np.std(recent_motions) * 0.5
        self.peak_threshold = max(self.peak_threshold, 1.0)  # Minimum threshold
        
        # Detect peaks (local maxima)
        if len(self.vertical_motion_history) >= 3:
            recent = list(self.vertical_motion_history)[-3:]
            if recent[1] > recent[0] and recent[1] > recent[2] and recent[1] > self.peak_threshold:
                # Check if enough time has passed since last peak
                if self.last_peak_time is None or current_time - self.last_peak_time > self.thresholds['min_step_interval']:
                    step_detected = True
                    self.last_peak_time = current_time
                    motion_magnitude = recent[1]
                    
                    # Alternate between left and right
                    total_steps = self.left_step_count + self.right_step_count
                    if total_steps % 2 == 0:
                        step_leg = "left"
                        self.left_step_count += 1
                        self.left_step_times.append(current_time)
                    else:
                        step_leg = "right"
                        self.right_step_count += 1
                        self.right_step_times.append(current_time)
        
        if step_detected:
            self.step_count += 1
            self.last_step_time = current_time
            self.step_times.append(current_time)
            
            if len(self.step_times) >= 2:
                interval = self.step_times[-1] - self.step_times[-2]
                if interval > 0:
                    self.step_intervals.append(interval)
        
        return step_detected, step_leg, motion_magnitude
    
    def detect_steps_legacy(self, left_y: Optional[int], right_y: Optional[int],
                           prev_left_y: Optional[int], prev_right_y: Optional[int]) -> Tuple[bool, Optional[str], float]:
        """Legacy step detection using vertical leg movement"""
        current_time = time.time()
        
        left_motion = abs(left_y - prev_left_y) if left_y and prev_left_y else 0
        right_motion = abs(right_y - prev_right_y) if right_y and prev_right_y else 0
        
        step_detected = False
        step_leg = None
        motion_magnitude = 0
        
        # Check left leg step
        if (left_y and prev_left_y and 
            self.thresholds['min_step_detect'] < left_motion < self.thresholds['max_step_detect']):
            
            interval = current_time - self.last_left_step
            if interval > self.thresholds['min_step_interval']:
                step_detected = True
                step_leg = "left"
                self.last_left_step = current_time
                motion_magnitude = left_motion
                
                self.left_step_count += 1
                self.left_step_times.append(current_time)
        
        # Check right leg step
        if (right_y and prev_right_y and 
            self.thresholds['min_step_detect'] < right_motion < self.thresholds['max_step_detect']):
            
            interval = current_time - self.last_right_step
            if interval > self.thresholds['min_step_interval']:
                if step_leg is None:  # Only count if left didn't detect
                    step_detected = True
                    step_leg = "right"
                    self.last_right_step = current_time
                    motion_magnitude = right_motion
                    
                    self.right_step_count += 1
                    self.right_step_times.append(current_time)
        
        if step_detected:
            self.step_count += 1
            self.last_step_time = current_time
            self.step_times.append(current_time)
            
            if len(self.step_times) >= 2:
                interval = self.step_times[-1] - self.step_times[-2]
                if interval > 0:
                    self.step_intervals.append(interval)
        
        return step_detected, step_leg, motion_magnitude
    
    def detect_step(self, left_y: Optional[int], right_y: Optional[int],
                   prev_left_y: Optional[int], prev_right_y: Optional[int]) -> Tuple[bool, Optional[str], float]:
        """Main step detection combining motion peaks and leg movement"""
        current_time = time.time()
        
        # Try motion peak detection first
        step_detected, step_leg, motion_magnitude = self.detect_steps_from_motion(
            self.vertical_motion, current_time
        )
        
        if not step_detected:
            # Fall back to leg movement detection
            step_detected, step_leg, motion_magnitude = self.detect_steps_legacy(
                left_y, right_y, prev_left_y, prev_right_y
            )
        
        return step_detected, step_leg, motion_magnitude
    
    def detect_gait_phase(self, vertical_motion: float, horizontal_motion: float, 
                         step_detected: bool, step_leg: Optional[str]) -> str:
        """Detect current gait phase (stance, swing, double support, etc.)"""
        current_time = time.time()
        
        # Thresholds for phase detection
        swing_threshold = 2.0  # Lowered for better detection
        stance_threshold = 1.0
        motion_threshold = 1.5
        
        if step_detected:
            # Just detected a step - transitioning to swing phase
            if step_leg == "left":
                self.current_phase = "left_swing"
            else:
                self.current_phase = "right_swing"
        elif vertical_motion > swing_threshold:
            # High vertical motion - swing phase
            self.current_phase = "swing"
        elif vertical_motion < stance_threshold and horizontal_motion < stance_threshold:
            # Low motion - stance phase
            self.current_phase = "stance"
        elif vertical_motion > motion_threshold:
            # Medium motion - loading response
            self.current_phase = "loading"
        else:
            # Default to stance
            self.current_phase = "stance"
        
        return self.current_phase
    
    def compute_gait_parameters(self):
        """Compute all gait parameters from history"""
        current_time = time.time()
        
        # Calculate cadence (steps per minute)
        if len(self.step_times) >= 2:
            recent_times = [t for t in self.step_times if current_time - t < 180]
            if len(recent_times) >= 2:
                time_span = recent_times[-1] - recent_times[0]
                if time_span > 0:
                    self.cadence = (len(recent_times) - 1) / time_span * 60
                else:
                    self.cadence = 0
            else:
                self.cadence = 0
        else:
            self.cadence = 0
        
        # Calculate walking speed from centroid movement
        if len(self.centroid_history) >= 5:
            recent_centroids = list(self.centroid_history)[-30:]
            if len(recent_centroids) >= 2:
                total_distance = 0
                for i in range(1, len(recent_centroids)):
                    dist = np.linalg.norm(
                        np.array(recent_centroids[i]) - np.array(recent_centroids[i-1])
                    )
                    total_distance += dist
                
                time_span = len(recent_centroids) / max(1, self.current_fps)
                if time_span > 0:
                    self.walking_speed = total_distance / time_span
                else:
                    self.walking_speed = 0
            else:
                self.walking_speed = 0
        else:
            self.walking_speed = 0
        
        # Calculate stride length and time
        if len(self.step_intervals) >= 1:
            avg_interval = np.mean(list(self.step_intervals)[-5:])
            self.stride_time = avg_interval
            if self.walking_speed > 0:
                self.stride_length = self.walking_speed * avg_interval
            else:
                self.stride_length = 0
        else:
            self.stride_time = 0
            self.stride_length = 0
        
        # Calculate step length
        if len(self.step_times) >= 2 and self.walking_speed > 0:
            recent_steps = list(self.step_times)[-4:]
            intervals = []
            for i in range(1, len(recent_steps)):
                intervals.append(recent_steps[i] - recent_steps[i-1])
            if intervals:
                avg_step_interval = np.mean(intervals)
                self.step_length = self.walking_speed * avg_step_interval / 2
            else:
                self.step_length = 0
        else:
            self.step_length = 0
        
        # Calculate stance and swing times
        if len(self.step_intervals) >= 1:
            avg_interval = np.mean(list(self.step_intervals)[-5:])
            # Normal gait: stance phase ~60%, swing phase ~40%
            self.stance_time = avg_interval * 0.6
            self.swing_time = avg_interval * 0.4
            self.stance_ratio = 0.6
        else:
            self.stance_time = 0
            self.swing_time = 0
            self.stance_ratio = 0.6
        
        # Calculate double support ratio
        if len(self.step_times) >= 4:
            self.double_support_ratio = 20.0
        else:
            self.double_support_ratio = 0
        
        # Calculate gait symmetry (0-100%)
        if len(self.left_motion_history) >= 5 and len(self.right_motion_history) >= 5:
            left_motion_mean = np.mean(list(self.left_motion_history)[-10:])
            right_motion_mean = np.mean(list(self.right_motion_history)[-10:])
            
            if left_motion_mean + right_motion_mean > 0:
                symmetry = min(left_motion_mean, right_motion_mean) / max(left_motion_mean, right_motion_mean)
                self.gait_symmetry = max(0, symmetry * 100)
            else:
                self.gait_symmetry = 100
        else:
            self.gait_symmetry = 100
        
        # Calculate analysis confidence based on data quality
        self.analysis_confidence = self._calculate_confidence()
    
    def _calculate_confidence(self) -> float:
        """Calculate analysis confidence based on data quality"""
        confidence = 0.0
        
        # Factor 1: Motion stability (0-30)
        if len(self.motion_magnitude_history) >= 10:
            motion_std = np.std(list(self.motion_magnitude_history)[-10:])
            if motion_std < 15:
                confidence += 30
            elif motion_std < 40:
                confidence += 20
            else:
                confidence += 10
        else:
            confidence += 10
        
        # Factor 2: Step regularity (0-30)
        if len(self.step_intervals) >= 3:
            interval_cv = np.std(list(self.step_intervals)[-5:]) / (np.mean(list(self.step_intervals)[-5:]) + 1e-10)
            if interval_cv < 0.3:
                confidence += 30
            elif interval_cv < 0.5:
                confidence += 20
            else:
                confidence += 10
        else:
            confidence += 15
        
        # Factor 3: Symmetry (0-20)
        if self.gait_symmetry > 70:
            confidence += 20
        elif self.gait_symmetry > 50:
            confidence += 15
        else:
            confidence += 10
        
        # Factor 4: Speed reasonableness (0-20)
        if self.thresholds['min_speed'] < self.walking_speed < self.thresholds['max_speed']:
            confidence += 20
        else:
            confidence += 10
        
        return min(100, confidence)
    
    def detect_abnormal_gait(self):
        """Detect abnormal gait patterns with improved algorithms"""
        current_time = time.time()
        
        # Check for sudden stops
        if self.walking_speed < self.thresholds['min_speed']:
            if self.stop_start_time is None:
                self.stop_start_time = current_time
                self.is_abnormal = False
            elif current_time - self.stop_start_time > self.thresholds['max_step_interval']:
                self.is_abnormal = True
                self.abnormal_reason = "Sudden Stop Detected"
                return
        else:
            self.stop_start_time = None
        
        # Check for irregular step timing
        if len(self.step_intervals) >= 5:
            recent_intervals = list(self.step_intervals)[-5:]
            interval_std = np.std(recent_intervals)
            interval_mean = np.mean(recent_intervals)
            
            if interval_mean > 0:
                cv = interval_std / interval_mean
                
                # High variability = abnormal
                if cv > 0.6:
                    self.is_abnormal = True
                    self.abnormal_reason = "Irregular Step Timing"
                    return
                
                # Very slow cadence
                if self.cadence > 0 and self.cadence < 20:
                    self.is_abnormal = True
                    self.abnormal_reason = "Abnormally Slow Cadence"
                    return
                
                # Very fast cadence (running)
                if self.cadence > 200:
                    self.is_abnormal = True
                    self.abnormal_reason = "Abnormally Fast Cadence (Running?)"
                    return
        
        # Check for asymmetric gait
        if self.gait_symmetry < self.thresholds['symmetry_threshold']:
            self.is_abnormal = True
            self.abnormal_reason = f"Asymmetric Gait ({self.gait_symmetry:.0f}%)"
            return
        
        # Check for too fast stepping
        if len(self.step_intervals) >= 1:
            recent_interval = self.step_intervals[-1]
            if recent_interval < self.thresholds['min_step_interval']:
                self.is_abnormal = True
                self.abnormal_reason = "Too Fast Stepping"
                return
        
        # Reset abnormal state if conditions are normal
        if self.is_abnormal:
            normal_frames = 0
            
            if self.walking_speed > self.thresholds['min_speed'] * 1.5:
                normal_frames += 1
                
            if len(self.step_intervals) < 2 or (
                len(self.step_intervals) >= 2 and 
                self.step_intervals[-1] > self.thresholds['min_step_interval']
            ):
                normal_frames += 1
            
            if self.gait_symmetry > self.thresholds['symmetry_threshold']:
                normal_frames += 1
            
            if normal_frames >= 2:
                self.is_abnormal = False
                self.abnormal_reason = ""
    
    def analyze_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Main analysis function for a single frame"""
        self.frame_count += 1
        
        # Calculate FPS
        if self.frame_count % 30 == 0:
            elapsed = time.time() - self.fps_start_time
            self.current_fps = 30 / elapsed if elapsed > 0 else 0
            self.fps_start_time = time.time()
        
        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (320, 240))
        
        # Convert to grayscale
        gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
        
        # Apply background subtraction
        mask = self.apply_background_subtraction(small_frame)
        
        # Apply morphological operations
        mask = self.apply_morphological_operations(mask)
        
        # Apply frame differencing
        frame_diff_mask = self.apply_frame_differencing(gray, self.prev_gray)
        
        # Combine masks
        if frame_diff_mask is not None:
            combined_mask = cv2.bitwise_or(mask, frame_diff_mask)
        else:
            combined_mask = mask
        
        # Compute optical flow
        mag, ang, flow = self.compute_optical_flow(gray, self.prev_gray, combined_mask)
        
        # Calculate motion metrics
        if mag is not None:
            total_motion = np.sum(mag)
            frame_motion = total_motion / (mag.size + 1e-10)
            self.motion_magnitude_history.append(frame_motion)
            
            self.vertical_motion = np.mean(mag * np.sin(ang)) if mag.size > 0 else 0
            self.horizontal_motion = np.mean(mag * np.cos(ang)) if mag.size > 0 else 0
        else:
            self.vertical_motion = 0
            self.horizontal_motion = 0
        
        # Detect body
        body_centroid = self.detect_body(combined_mask, small_frame.shape)
        
        # Detect body regions for better leg detection
        body_bbox = None
        regions = self.detect_body_regions(combined_mask, small_frame.shape)
        if 'body' in regions:
            body_bbox = regions['body']
        
        # Detect legs
        left_leg, right_leg = self.detect_legs_improved(combined_mask, small_frame.shape, body_bbox)
        
        # Store previous leg positions
        prev_left = self.left_leg_y
        prev_right = self.right_leg_y
        
        # Detect steps
        step_detected, step_leg, motion_magnitude = self.detect_step(
            left_leg, right_leg, prev_left, prev_right
        )
        
        # Update leg positions
        self.left_leg_y = left_leg
        self.right_leg_y = right_leg
        
        # Detect gait phase
        phase = self.detect_gait_phase(
            self.vertical_motion, self.horizontal_motion, step_detected, step_leg
        )
        
        # Track body centroid
        if body_centroid is not None:
            self.body_centroid = body_centroid
            self.centroid_history.append((body_centroid[0] * 2, body_centroid[1] * 2))
            self.trajectory_points.append((body_centroid[0] * 2, body_centroid[1] * 2))
            
            # Track vertical body movement
            if self.prev_body_centroid is not None:
                vertical_change = abs(body_centroid[1] - self.prev_body_centroid[1])
                self.body_y_history.append(vertical_change)
        
        self.prev_body_centroid = body_centroid
        
        # Store motion for symmetry analysis
        if left_leg:
            self.left_motion_history.append(self.vertical_motion)
        if right_leg:
            self.right_motion_history.append(self.vertical_motion)
        
        # Compute gait parameters
        self.compute_gait_parameters()
        
        # Detect abnormal gait
        self.detect_abnormal_gait()
        
        # Update previous frame
        self.prev_gray = gray.copy()
        self.prev_mask = combined_mask.copy()
        
        # Initialize gait start time
        if self.step_count > 0 and self.gait_start_time is None:
            self.gait_start_time = time.time()
        
        # Prepare visualization
        vis_frame = self._visualize_results(frame, left_leg, right_leg, step_detected, step_leg, phase)
        
        # Prepare metrics dictionary
        metrics = self._get_metrics_dict()
        
        return vis_frame, metrics
    
    def _visualize_results(self, frame: np.ndarray, left_leg: Optional[Tuple[int, int]], 
                          right_leg: Optional[Tuple[int, int]], step_detected: bool, 
                          step_leg: Optional[str], phase: str) -> np.ndarray:
        """Create visualization overlay on frame"""
        vis_frame = frame.copy()
        
        # Draw silhouette overlay
        if self.prev_mask is not None:
            mask_resized = cv2.resize(self.prev_mask, (frame.shape[1], frame.shape[0]))
            mask_colored = cv2.applyColorMap(
                (mask_resized * 0.3).astype(np.uint8), cv2.COLORMAP_JET
            )
            vis_frame = cv2.addWeighted(vis_frame, 0.8, mask_colored, 0.2, 0)
        
        # Draw trajectory
        if len(self.trajectory_points) >= 2:
            points = np.array(self.trajectory_points)
            for i in range(1, len(points)):
                cv2.line(vis_frame, points[i-1], points[i], (0, 255, 255), 2)
        
        # Draw centroid
        if len(self.centroid_history) > 0:
            cx, cy = self.centroid_history[-1]
            cv2.circle(vis_frame, (cx, cy), 8, (0, 255, 0), -1)
            cv2.circle(vis_frame, (cx, cy), 12, (0, 255, 0), 2)
        
        # Draw leg positions
        if left_leg is not None:
            if isinstance(left_leg, tuple):
                lx, ly = left_leg[0] * 2, left_leg[1] * 2
            else:
                # Assume it's just Y coordinate, estimate X
                lx = frame.shape[1] // 3
                ly = left_leg * 2
            cv2.circle(vis_frame, (lx, ly), 10, (255, 0, 0), -1)
            cv2.circle(vis_frame, (lx, ly), 14, (255, 0, 0), 2)
            cv2.putText(vis_frame, "L", (lx-5, ly-15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        if right_leg is not None:
            if isinstance(right_leg, tuple):
                rx, ry = right_leg[0] * 2, right_leg[1] * 2
            else:
                # Assume it's just Y coordinate, estimate X
                rx = 2 * frame.shape[1] // 3
                ry = right_leg * 2
            cv2.circle(vis_frame, (rx, ry), 10, (0, 0, 255), -1)
            cv2.circle(vis_frame, (rx, ry), 14, (0, 0, 255), 2)
            cv2.putText(vis_frame, "R", (rx-5, ry-15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        # Draw abnormal indicator
        if self.is_abnormal:
            cv2.putText(vis_frame, "ABNORMAL GAIT", (20, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
            cv2.putText(vis_frame, f"Reason: {self.abnormal_reason}", (20, 65),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Draw gait phase
        phase_colors = {
            'stance': (0, 255, 0),
            'swing': (0, 255, 255),
            'loading': (255, 255, 0),
            'left_swing': (255, 0, 0),
            'right_swing': (0, 0, 255),
            'unknown': (128, 128, 128)
        }
        phase_color = phase_colors.get(phase, (128, 128, 128))
        cv2.putText(vis_frame, f"Phase: {phase.upper()}", (20, 95),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, phase_color, 2)
        
        # Draw metrics on frame
        metrics_text = [
            f"Steps: {self.step_count}",
            f"Cadence: {self.cadence:.0f} spm",
            f"Speed: {self.walking_speed:.1f} px/s",
            f"Symmetry: {self.gait_symmetry:.0f}%",
            f"Confidence: {self.analysis_confidence:.0f}%"
        ]
        
        for i, text in enumerate(metrics_text):
            cv2.putText(vis_frame, text, (frame.shape[1] - 200, 30 + i * 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Draw step indicators
        if step_detected:
            color = (0, 255, 0) if step_leg == "left" else (0, 255, 255)
            indicator_text = f"{step_leg.upper()} STEP"
            cv2.putText(vis_frame, indicator_text, (frame.shape[1]//2 - 50, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        return vis_frame
    
    def _get_metrics_dict(self) -> Dict[str, Any]:
        """Get all metrics as a dictionary"""
        return {
            'step_count': int(self.step_count),
            'left_step_count': int(self.left_step_count),
            'right_step_count': int(self.right_step_count),
            'cadence': round(float(self.cadence), 1),
            'walking_speed': round(float(self.walking_speed), 1),
            'stride_length': round(float(self.stride_length), 1),
            'stride_time': round(float(self.stride_time), 3),
            'stance_time': round(float(self.stance_time), 3),
            'swing_time': round(float(self.swing_time), 3),
            'stance_ratio': round(float(self.stance_ratio) * 100, 1),
            'step_length': round(float(self.step_length), 1),
            'vertical_motion': round(float(self.vertical_motion), 1),
            'horizontal_motion': round(float(self.horizontal_motion), 1),
            'gait_symmetry': round(float(self.gait_symmetry), 1),
            'double_support_ratio': round(float(self.double_support_ratio), 1),
            'is_abnormal': bool(self.is_abnormal),
            'abnormal_reason': str(self.abnormal_reason),
            'confidence': round(float(self.analysis_confidence), 1),
            'current_phase': str(self.current_phase),
            'fps': round(float(self.current_fps), 1),
            'frame_count': int(self.frame_count)
        }
    
    def get_metrics(self) -> GaitMetrics:
        """Get all metrics as a GaitMetrics dataclass"""
        return GaitMetrics(
            step_count=self.step_count,
            cadence=self.cadence,
            walking_speed=self.walking_speed,
            stride_length=self.stride_length,
            stride_time=self.stride_time,
            stance_time=self.stance_time,
            swing_time=self.swing_time,
            stance_ratio=self.stance_ratio,
            vertical_motion=self.vertical_motion,
            horizontal_motion=self.horizontal_motion,
            gait_symmetry=self.gait_symmetry,
            left_step_count=self.left_step_count,
            right_step_count=self.right_step_count,
            step_length=self.step_length,
            double_support_ratio=self.double_support_ratio,
            is_abnormal=self.is_abnormal,
            abnormal_reason=self.abnormal_reason,
            confidence=self.analysis_confidence
        )
    
    def reset(self):
        """Reset the analyzer to initial state"""
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            detectShadows=False, history=500, varThreshold=16
        )
        self.prev_frame = None
        self.prev_gray = None
        self.prev_mask = None
        self.frame_count = 0
        self.reset_metrics()
        self.is_initialized = False
