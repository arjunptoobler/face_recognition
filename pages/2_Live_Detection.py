"""
Live Face Detection Page
Real-time face detection and recognition
"""
import streamlit as st
import sys
import os
import cv2
import numpy as np
import time
from PIL import Image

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

# Header
st.title("🎥 Live Face Detection & Recognition")
st.write("Use your webcam to detect and recognize registered members in real-time.")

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
        show_confidence = st.checkbox("Show Confidence Scores", value=True)

st.divider()

# Main detection area
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 Camera Feed")
    
    # Camera input
    camera_frame = st.camera_input("Live Feed", key="live_camera")
    
    if camera_frame is not None:
        # Process frame
        image = Image.open(camera_frame)
        frame = np.array(image)
        
        # Convert RGB to BGR for processing
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if frame.shape[2] == 3 else frame
        
        # Get known encodings
        known_encodings, known_names = st.session_state.database.get_encodings()
        
        # Detect and recognize faces
        with st.spinner("Detecting faces..."):
            detections = st.session_state.detector.process_frame(frame_rgb, known_encodings, known_names)
        
        # Draw annotations
        for (top, right, bottom, left), name, confidence in detections:
            # Choose color
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            
            # Draw rectangle
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            
            # Draw label
            label = name
            if show_confidence and name != "Unknown":
                label += f" ({format_confidence(confidence)})"
            
            cv2.rectangle(frame, (left, top - 35), (right, top), color, -1)
            cv2.putText(frame, label, (left + 6, top - 6),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Add to history
            if name != "Unknown":
                timestamp = time.strftime("%H:%M:%S")
                st.session_state.detection_history.insert(0, {
                    'time': timestamp,
                    'name': name,
                    'confidence': confidence
                })
                # Keep only last 10 detections
                st.session_state.detection_history = st.session_state.detection_history[:10]
        
        # Display annotated frame
        st.image(frame, caption=f"Detected {len(detections)} face(s)", use_container_width=True)
        
        # Detection summary
        if detections:
            st.success(f"✅ Detected {len(detections)} face(s)")
            
            for (top, right, bottom, left), name, confidence in detections:
                if name != "Unknown":
                    st.write(f"**{name}** - Confidence: {format_confidence(confidence)}")
                else:
                    st.write(f"**Unknown Person** detected")
        else:
            st.info("No faces detected in the frame")

with col2:
    st.subheader("📊 Detection Info")
    
    # System stats
    st.metric("Registered Members", stats['total_members'])
    st.metric("Recognition Tolerance", f"{tolerance:.2f}")
    
    st.divider()
    
    # Detection history
    st.subheader("📜 Recent Detections")
    
    if st.session_state.detection_history:
        for detection in st.session_state.detection_history:
            with st.container():
                st.write(f"**{detection['time']}** - {detection['name']}")
                st.progress(detection['confidence'])
                st.caption(f"Confidence: {format_confidence(detection['confidence'])}")
        
        if st.button("🗑️ Clear History"):
            st.session_state.detection_history = []
            st.rerun()
    else:
        st.info("No detections yet")

st.divider()

# Instructions
st.subheader("📖 How to Use")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    **1️⃣ Position Yourself**
    - Face the camera
    - Ensure good lighting
    - Stay within frame
    """)

with col2:
    st.markdown("""
    **2️⃣ Wait for Detection**
    - System auto-detects faces
    - Green box = Known member
    - Red box = Unknown person
    """)

with col3:
    st.markdown("""
    **3️⃣ Check Results**
    - Name appears if recognized
    - Confidence score shown
    - History logged on right
    """)

# Refresh button
st.divider()
if st.button("🔄 Reload Members Database"):
    st.session_state.database.load_encodings()
    st.success("Database reloaded!")
    st.rerun()
