"""
Live Face Detection Page
Real-time face detection and recognition with continuous video streaming
"""
import streamlit as st
import sys
import os
import cv2
import numpy as np
import time
from PIL import Image
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
import av

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from member_database import MemberDatabase
from face_detector import FaceDetector
from utils.streamlit_utils import apply_custom_css, format_confidence
import config

# Page configuration
st.set_page_config(
    page_title="Live Detection - Face Recognition",
    page_icon="🎥",
    layout="wide"
)

apply_custom_css()

# Initialize session state
if 'database' not in st.session_state:
    st.session_state.database = MemberDatabase()

if 'detector' not in st.session_state:
    st.session_state.detector = FaceDetector()

if 'detection_history' not in st.session_state:
    st.session_state.detection_history = []

if 'detection_count' not in st.session_state:
    st.session_state.detection_count = 0


# Video Processor Class for WebRTC
class FaceRecognitionProcessor(VideoProcessorBase):
    """Real-time video processor for face detection and recognition"""
    
    def __init__(self):
        self.database = st.session_state.database
        self.detector = st.session_state.detector
        self.known_encodings, self.known_names = self.database.get_encodings()
        self.frame_count = 0
        self.last_detections = []
        self.fps = 0
        self.last_fps_time = time.time()
        
    def recv(self, frame):
        """Process incoming video frame"""
        # Convert to numpy array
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
            
            # Update session state with latest detections
            for (top, right, bottom, left), name, confidence in self.last_detections:
                if name != "Unknown":
                    timestamp = time.strftime("%H:%M:%S")
                    st.session_state.detection_history.insert(0, {
                        'time': timestamp,
                        'name': name,
                        'confidence': confidence
                    })
                    st.session_state.detection_count += 1
            
            # Keep only last 20 detections
            st.session_state.detection_history = st.session_state.detection_history[:20]
        
        # Draw annotations on full-size frame
        for (top, right, bottom, left), name, confidence in self.last_detections:
            # Scale back up
            top = int(top / config.RESIZE_FRAME_SCALE)
            right = int(right / config.RESIZE_FRAME_SCALE)
            bottom = int(bottom / config.RESIZE_FRAME_SCALE)
            left = int(left / config.RESIZE_FRAME_SCALE)
            
            # Choose vibrant colors for better visibility
            if name == "Unknown":
                color = (255, 50, 50)  # Bright red for unknown
            else:
                color = (50, 255, 50)  # Bright green for known
            
            # Draw rectangle with thick border
            cv2.rectangle(img, (left, top), (right, bottom), color, 3)
            
            # Prepare label
            label = name
            if name != "Unknown" and confidence is not None:
                label += f" {confidence:.0%}"
            
            # Calculate label position
            font_scale = 0.9
            thickness = 2
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 
                                        font_scale, thickness)[0]
            label_y = top - 12 if top - 12 > label_size[1] + 10 else bottom + 30
            
            # Black background for text
            cv2.rectangle(img,
                         (left - 2, label_y - label_size[1] - 10),
                         (left + label_size[0] + 12, label_y + 8),
                         (0, 0, 0), -1)
            
            # Colored border around label
            cv2.rectangle(img,
                         (left - 2, label_y - label_size[1] - 10),
                         (left + label_size[0] + 12, label_y + 8),
                         color, 3)
            
            # White text for maximum contrast
            cv2.putText(img, label, (left + 5, label_y),
                       cv2.FONT_HERSHEY_DUPLEX, font_scale, 
                       (255, 255, 255), thickness)
        
        # Calculate FPS
        current_time = time.time()
        if current_time - self.last_fps_time >= 1.0:
            self.fps = self.frame_count / (current_time - self.last_fps_time)
            self.frame_count = 0
            self.last_fps_time = current_time
        
        # Draw FPS counter
        cv2.putText(img, f"FPS: {self.fps:.1f}", (10, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 255, 50), 2)
        
        # Draw detection count
        cv2.putText(img, f"Faces: {len(self.last_detections)}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 255, 50), 2)
        
        return av.VideoFrame.from_ndarray(img, format="bgr24")


# Header
st.title("🎥 Live Face Detection & Recognition")
st.write("Real-time continuous face detection and recognition from your webcam.")

st.divider()

# Get member count
stats = st.session_state.database.get_member_stats()

if stats['total_members'] == 0:
    st.warning("⚠️ No members registered yet! Please register at least one member before using live detection.")
    if st.button("➕ Go to Registration"):
        st.switch_page("pages/1_Register_Member.py")
    st.stop()

# Settings section
with st.expander("⚙️ Detection Settings"):
    col1, col2 = st.columns(2)
    
    with col1:
        tolerance = st.slider(
            "Recognition Tolerance",
            min_value=0.1,
            max_value=1.0,
            value=config.RECOGNITION_TOLERANCE,
            step=0.05,
            help="Lower = stricter matching. Default: 0.6"
        )
        st.session_state.detector.tolerance = tolerance
    
    with col2:
        st.info(f"**Registered Members**: {stats['total_members']}")
        if st.button("🔄 Reload Members"):
            st.session_state.database.load_encodings()
            st.success("Members reloaded!")
            st.rerun()

st.divider()

# Main streaming area
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 Live Video Stream")
    
    st.info("💡 **Allow camera access** when prompted by your browser")
    
    # WebRTC Streamer
    webrtc_ctx = webrtc_streamer(
        key="face-recognition",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=FaceRecognitionProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
    )
    
    # Instructions below video
    st.markdown("""
    **🔴 Live Stream Active**
    - Green boxes = Recognized members
    - Red boxes = Unknown persons
    - Names appear above faces
    - Detection happens continuously
    """)

with col2:
    st.subheader("📊 Detection Stats")
    
    # Live metrics
    st.metric("Total Detections", st.session_state.detection_count)
    st.metric("Registered Members", stats['total_members'])
    st.metric("Recognition Tolerance", f"{tolerance:.2f}")
    
    st.divider()
    
    # Detection history
    st.subheader("📜 Detection History")
    
    if st.session_state.detection_history:
        for i, detection in enumerate(st.session_state.detection_history[:10]):
            with st.container():
                col_a, col_b = st.columns([2, 1])
                with col_a:
                    st.write(f"**{detection['name']}**")
                with col_b:
                    st.caption(f"{detection['time']}")
                st.progress(detection['confidence'])
                if i < 9:
                    st.markdown("---")
        
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.detection_history = []
            st.session_state.detection_count = 0
            st.rerun()
    else:
        st.info("No detections yet. Position yourself in front of the camera!")

st.divider()

# Tips section
st.subheader("💡 Usage Tips")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    **🎯 Best Results**
    - Face the camera directly
    - Ensure good lighting
    - Stay 2-4 feet from camera
    - Remove obstructions
    """)

with col2:
    st.markdown("""
    **🎨 Visual Indicators**
    - 🟢 Green = Known member
    - 🔴 Red = Unknown person
    - White text on black
    - Thick colored borders
    """)

with col3:
    st.markdown("""
    **⚡ Performance**
    - Check FPS counter
    - Adjust tolerance as needed
    - Close other camera apps
    - Use good internet connection
    """)
