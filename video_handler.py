"""
Video Handling Module
Manages camera capture, frame processing, and display
"""
import cv2
import numpy as np
from typing import Optional, List, Tuple
import config


class VideoHandler:
    """Handles video capture and display"""
    
    def __init__(self, camera_index: int = config.CAMERA_INDEX):
        """
        Initialize video handler
        
        Args:
            camera_index: Index of the camera to use (0 for default webcam)
        """
        self.camera_index = camera_index
        self.video_capture = None
        self.is_running = False
        
    def initialize_camera(self) -> bool:
        """
        Initialize the camera
        
        Returns:
            True if camera initialized successfully, False otherwise
        """
        self.video_capture = cv2.VideoCapture(self.camera_index)
        
        if not self.video_capture.isOpened():
            print(f"✗ Error: Could not open camera {self.camera_index}")
            return False
        
        # Set camera properties
        self.video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.VIDEO_WIDTH)
        self.video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.VIDEO_HEIGHT)
        self.video_capture.set(cv2.CAP_PROP_FPS, config.VIDEO_FPS)
        
        self.is_running = True
        print(f"✓ Camera initialized successfully")
        return True
    
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a frame from the camera
        
        Returns:
            Tuple of (success, frame)
        """
        if not self.is_running or self.video_capture is None:
            return False, None
        
        ret, frame = self.video_capture.read()
        
        if not ret:
            print("✗ Error: Failed to capture frame")
            return False, None
        
        return True, frame
    
    def draw_annotations(self, frame: np.ndarray, 
                        detections: List[Tuple[Tuple[int, int, int, int], str, float]],
                        scale: float = 1.0) -> np.ndarray:
        """
        Draw bounding boxes and labels on the frame
        
        Args:
            frame: The video frame (BGR format)
            detections: List of (location, name, confidence) tuples
                       where location is (top, right, bottom, left)
            scale: Scale factor if frame was resized for processing
            
        Returns:
            Annotated frame
        """
        for (top, right, bottom, left), name, confidence in detections:
            # Scale back up face locations
            top = int(top / scale)
            right = int(right / scale)
            bottom = int(bottom / scale)
            left = int(left / scale)
            
            # Choose color based on recognition
            if name == "Unknown":
                color = config.COLOR_UNKNOWN_FACE
            else:
                color = config.COLOR_KNOWN_FACE
            
            # Draw rectangle around face
            cv2.rectangle(frame, (left, top), (right, bottom), color, config.BOX_THICKNESS)
            
            # Prepare label text
            if config.SHOW_CONFIDENCE and name != "Unknown":
                label = f"{name} ({confidence:.2f})"
            else:
                label = name
            
            # Draw label background
            label_size = cv2.getTextSize(label, config.FONT, config.FONT_SCALE, config.FONT_THICKNESS)[0]
            label_y = top - 10 if top - 10 > 10 else bottom + 20
            
            cv2.rectangle(frame, 
                         (left, label_y - label_size[1] - 5),
                         (left + label_size[0] + 5, label_y + 5),
                         color, -1)
            
            # Draw label text
            cv2.putText(frame, label, (left + 2, label_y),
                       config.FONT, config.FONT_SCALE, config.COLOR_TEXT,
                       config.FONT_THICKNESS)
        
        return frame
    
    def draw_fps(self, frame: np.ndarray, fps: float) -> np.ndarray:
        """
        Draw FPS counter on frame
        
        Args:
            frame: The video frame
            fps: Current FPS value
            
        Returns:
            Frame with FPS counter
        """
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(frame, fps_text, (10, 30),
                   config.FONT, config.FONT_SCALE, (0, 255, 0),
                   config.FONT_THICKNESS)
        return frame
    
    def draw_info(self, frame: np.ndarray, member_count: int) -> np.ndarray:
        """
        Draw system information on frame
        
        Args:
            frame: The video frame
            member_count: Number of registered members
            
        Returns:
            Frame with info text
        """
        info_text = f"Registered Members: {member_count}"
        cv2.putText(frame, info_text, (10, frame.shape[0] - 10),
                   config.FONT, 0.5, (255, 255, 255), 1)
        return frame
    
    def display_frame(self, frame: np.ndarray, window_name: str = "Face Recognition System") -> None:
        """
        Display the frame in a window
        
        Args:
            frame: The video frame to display
            window_name: Name of the display window
        """
        # Resize frame for display if needed
        display_frame = cv2.resize(frame, (config.DISPLAY_WIDTH, config.DISPLAY_HEIGHT))
        cv2.imshow(window_name, display_frame)
    
    def release(self) -> None:
        """Release camera and close windows"""
        self.is_running = False
        if self.video_capture is not None:
            self.video_capture.release()
        cv2.destroyAllWindows()
        print("✓ Camera released and windows closed")
