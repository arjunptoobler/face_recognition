"""
Member Registration Page
Register new members via image upload or webcam capture
"""
import streamlit as st
import sys
import os
import cv2
import numpy as np
from PIL import Image

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from member_database import MemberDatabase
from utils.streamlit_utils import (
    apply_custom_css, show_notification, validate_image,
    pil_to_cv2, draw_face_box
)

# Page configuration
st.set_page_config(
    page_title="Register Member - Face Recognition",
    page_icon="➕",
    layout="wide"
)

apply_custom_css()

# Initialize session state
if 'database' not in st.session_state:
    st.session_state.database = MemberDatabase()

# Header
st.title("➕ Register New Member")
st.write("Add a new member to the face recognition system by uploading a photo or capturing from webcam.")

st.divider()

# Registration mode selection
tab1, tab2 = st.tabs(["📤 Upload Image", "📷 Capture from Webcam"])

# Tab 1: Upload Image
with tab1:
    st.subheader("Upload Member Photo")
    
    uploaded_file = st.file_uploader(
        "Choose an image file (JPG, PNG)",
        type=['jpg', 'jpeg', 'png'],
        help="Upload a clear photo with the member's face visible"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        cv2_image = pil_to_cv2(image)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)
        
        with col2:
            # Validate image
            is_valid, message, face_count = validate_image(cv2_image)
            
            if is_valid:
                st.success(message)
                
                # Show detected face with box
                import face_recognition
                face_locations = face_recognition.face_locations(cv2_image)
                if face_locations:
                    annotated = cv2_image.copy()
                    annotated = draw_face_box(annotated, face_locations[0], color=(0, 255, 0))
                    st.image(annotated, caption="Face Detected", use_container_width=True)
            else:
                st.error(message)
        
        st.divider()
        
        # Registration form
        with st.form("upload_registration_form"):
            member_name = st.text_input(
                "Member Name",
                placeholder="Enter full name...",
                help="Enter the full name of the member"
            )
            
            submit_button = st.form_submit_button("✅ Register Member", use_container_width=True)
            
            if submit_button:
                if not member_name.strip():
                    st.error("❌ Please enter a member name")
                elif not is_valid:
                    st.error("❌ Image validation failed. Please upload a valid image with exactly one face.")
                else:
                    # Save image temporarily
                    temp_path = f"/tmp/temp_registration_{member_name.replace(' ', '_')}.jpg"
                    image.save(temp_path)
                    
                    # Register member
                    with st.spinner("Registering member..."):
                        success, msg = st.session_state.database.register_member(member_name, temp_path)
                    
                    # Clean up temp file
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                    
                    if success:
                        st.success(msg)
                        st.balloons()
                        st.info("✅ Member registered successfully! You can now use the Live Detection page to recognize them.")
                    else:
                        st.error(msg)

# Tab 2: Webcam Capture
with tab2:
    st.subheader("Capture Photo from Webcam")
    
    st.info("📸 Click the camera button below to capture a photo")
    
    # Webcam capture
    camera_photo = st.camera_input("Take a picture")
    
    if camera_photo is not None:
        # Process captured image
        image = Image.open(camera_photo)
        cv2_image = pil_to_cv2(image)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(image, caption="Captured Photo", use_container_width=True)
        
        with col2:
            # Validate image
            is_valid, message, face_count = validate_image(cv2_image)
            
            if is_valid:
                st.success(message)
                
                # Show detected face with box
                import face_recognition
                face_locations = face_recognition.face_locations(cv2_image)
                if face_locations:
                    annotated = cv2_image.copy()
                    annotated = draw_face_box(annotated, face_locations[0], color=(0, 255, 0))
                    st.image(annotated, caption="Face Detected", use_container_width=True)
            else:
                st.error(message)
        
        st.divider()
        
        # Registration form for webcam
        with st.form("webcam_registration_form"):
            member_name_webcam = st.text_input(
                "Member Name",
                placeholder="Enter full name...",
                help="Enter the full name of the member",
                key="webcam_name"
            )
            
            submit_button_webcam = st.form_submit_button("✅ Register Member", use_container_width=True)
            
            if submit_button_webcam:
                if not member_name_webcam.strip():
                    st.error("❌ Please enter a member name")
                elif not is_valid:
                    st.error("❌ Image validation failed. Please capture a clear photo with exactly one face.")
                else:
                    # Save image temporarily
                    temp_path = f"/tmp/temp_webcam_{member_name_webcam.replace(' ', '_')}.jpg"
                    image.save(temp_path)
                    
                    # Register member
                    with st.spinner("Registering member..."):
                        success, msg = st.session_state.database.register_member(member_name_webcam, temp_path)
                    
                    # Clean up temp file
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                    
                    if success:
                        st.success(msg)
                        st.balloons()
                        st.info("✅ Member registered successfully! You can now use the Live Detection page to recognize them.")
                    else:
                        st.error(msg)

st.divider()

# Tips section
st.subheader("💡 Tips for Best Results")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    **✅ Good Photo**
    - Clear, well-lit image
    - Face looking at camera
    - No obstructions
    - Single person only
    """)

with col2:
    st.markdown("""
    **❌ Avoid**
    - Dark or blurry images
    - Multiple people
    - Sunglasses or masks
    - Extreme angles
    """)

with col3:
    st.markdown("""
    **📸 Best Practices**
    - Use good lighting
    - Plain background
    - Front-facing pose
    - High resolution
    """)
