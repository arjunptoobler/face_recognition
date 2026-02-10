"""
Video Processor for Streamlit WebRTC
Handles real-time face detection and recognition for live streaming
"""
import cv2
import numpy as np
from typing import List, Tuple
import time

from member_database import MemberDatabase
from face_detector import FaceDetector
import config


class VideoProcessor:
    """
    Custom video processor for streamlit-webrtc
    Performs face detection and recognition on video frames
    """
    
    def __init__(self):
        self.database = MemberDatabase()
        self.detector = FaceDetector()
        self.known_encodings, self.known_names = self.database.get_encodings()
        self.frame_count = 0
        self.last_detections = []
        self.fps = 0
        self.last_fps_time = time.time()
        
    def recv(self, frame):
        """
        Process incoming video frame
        
        Args:
            frame: Video frame from webrtc
            
        Returns:
            Processed frame with annotations
        """
        # Convert frame to numpy array
        img = frame.to_ndarray(format="bgr24")
        
        # Increment frame counter
        self.frame_count += 1
        
        # Process every N frames for performance
        if self.frame_count % config.PROCESS_EVERY_N_FRAMES == 0:
            # Resize for faster processing
            small_frame = cv2.resize(img, (0, 0), 
                                    fx=config.RESIZE_FRAME_SCALE,
                                    fy=config.RESIZE_FRAME_SCALE)
            
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            # Detect and recognize faces
            self.last_detections = self.detector.process_frame(
                rgb_frame, 
                self.known_encodings, 
                self.known_names
            )
        
        # Draw annotations on full-size frame
        for (top, right, bottom, left), name, confidence in self.last_detections:
            # Scale back up
            top = int(top / config.RESIZE_FRAME_SCALE)
            right = int(right / config.RESIZE_FRAME_SCALE)
            bottom = int(bottom / config.RESIZE_FRAME_SCALE)
            left = int(left / config.RESIZE_FRAME_SCALE)
            
            # Choose color
            if name == "Unknown":
                color = (0, 0, 255)  # Red for unknown
            else:
                color = (0, 255, 0)  # Green for known
            
            # Draw rectangle
            cv2.rectangle(img, (left, top), (right, bottom), color, 3)
            
            # Prepare label
            label = name
            if name != "Unknown" and confidence is not None:
                label += f" ({confidence:.0%})"
            
            # Calculate label position
            font_scale = 0.8
            thickness = 2
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 
                                        font_scale, thickness)[0]
            label_y = top - 10 if top - 10 > label_size[1] + 5 else bottom + 25
            
            # Black background for text
            cv2.rectangle(img,
                         (left, label_y - label_size[1] - 8),
                         (left + label_size[0] + 10, label_y + 5),
                         (0, 0, 0), -1)
            
            # Colored border
            cv2.rectangle(img,
                         (left, label_y - label_size[1] - 8),
                         (left + label_size[0] + 10, label_y + 5),
                         color, 2)
            
            # White text
            cv2.putText(img, label, (left + 5, label_y - 2),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, 
                       (255, 255, 255), thickness)
        
        # Calculate FPS
        current_time = time.time()
        if current_time - self.last_fps_time >= 1.0:
            self.fps = self.frame_count / (current_time - self.last_fps_time)
            self.frame_count = 0
            self.last_fps_time = current_time
        
        # Draw FPS counter
        if config.SHOW_FPS:
            cv2.putText(img, f"FPS: {self.fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Draw detection count
        cv2.putText(img, f"Faces: {len(self.last_detections)}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return img
