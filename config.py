"""
Configuration file for Face Recognition System
"""
import os

# Base paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
IMAGES_DIR = os.path.join(BASE_DIR, 'images', 'members')

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

# Database
ENCODINGS_FILE = os.path.join(DATA_DIR, 'member_encodings.json')

# Face Recognition Settings
RECOGNITION_TOLERANCE = 0.6  # Lower = stricter matching (0.0-1.0)
FACE_DETECTION_MODEL = 'hog'  # 'hog' is faster, 'cnn' is more accurate but requires GPU

# Performance Settings
PROCESS_EVERY_N_FRAMES = 2  # Process every Nth frame for better performance
RESIZE_FRAME_SCALE = 0.25  # Resize frame for faster processing (0.25 = 1/4 size)

# Video Settings
CAMERA_INDEX = 0  # Default webcam
VIDEO_WIDTH = 640
VIDEO_HEIGHT = 480
VIDEO_FPS = 30

# Display Settings
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

# Colors (BGR format for OpenCV)
COLOR_KNOWN_FACE = (0, 255, 0)  # Green for known faces
COLOR_UNKNOWN_FACE = (0, 0, 255)  # Red for unknown faces
COLOR_TEXT = (255, 255, 255)  # White text
COLOR_TEXT_BG = (0, 0, 0)  # Black background for text

# Drawing Settings
BOX_THICKNESS = 2
FONT = 1  # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_THICKNESS = 1

# Recognition Settings
MIN_CONFIDENCE_DISPLAY = 0.4  # Minimum confidence to display (inverse of distance)
SHOW_CONFIDENCE = True
SHOW_FPS = True
