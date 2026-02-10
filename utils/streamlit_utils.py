"""
Streamlit Utility Functions
Helper functions for the Streamlit face recognition application
"""
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import face_recognition
from typing import Optional, Tuple


def apply_custom_css():
    """Apply custom CSS styling to the Streamlit app"""
    st.markdown("""
        <style>
        .main-header {
            font-size: 2.5rem;
            font-weight: bold;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 2rem;
        }
        .stat-card {
            background-color: #f0f2f6;
            padding: 1.5rem;
            border-radius: 0.5rem;
            text-align: center;
        }
        .stat-value {
            font-size: 2rem;
            font-weight: bold;
            color: #1f77b4;
        }
        .stat-label {
            font-size: 1rem;
            color: #666;
        }
        .success-box {
            padding: 1rem;
            background-color: #d4edda;
            border-left: 4px solid #28a745;
            border-radius: 0.25rem;
            margin: 1rem 0;
        }
        .error-box {
            padding: 1rem;
            background-color: #f8d7da;
            border-left: 4px solid #dc3545;
            border-radius: 0.25rem;
            margin: 1rem 0;
        }
        .warning-box {
            padding: 1rem;
            background-color: #fff3cd;
            border-left: 4px solid #ffc107;
            border-radius: 0.25rem;
            margin: 1rem 0;
        }
        </style>
    """, unsafe_allow_html=True)


def show_notification(message: str, type: str = "info"):
    """
    Display a notification message
    
    Args:
        message: Message to display
        type: Type of notification ('success', 'error', 'warning', 'info')
    """
    if type == "success":
        st.success(message)
    elif type == "error":
        st.error(message)
    elif type == "warning":
        st.warning(message)
    else:
        st.info(message)


def validate_image(image: np.ndarray) -> Tuple[bool, str, int]:
    """
    Validate that an image contains exactly one face
    
    Args:
        image: Input image as numpy array
        
    Returns:
        Tuple of (is_valid, message, face_count)
    """
    try:
        # Convert to RGB if needed
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        
        # Detect faces
        face_locations = face_recognition.face_locations(image)
        face_count = len(face_locations)
        
        if face_count == 0:
            return False, "❌ No face detected in the image. Please use a clear photo with a visible face.", 0
        elif face_count > 1:
            return False, f"❌ Multiple faces detected ({face_count}). Please use an image with only one person.", face_count
        else:
            return True, "✅ Face detected successfully!", 1
            
    except Exception as e:
        return False, f"❌ Error processing image: {str(e)}", 0


def format_confidence(confidence: float) -> str:
    """
    Format confidence score for display
    
    Args:
        confidence: Confidence score (0-1)
        
    Returns:
        Formatted string
    """
    percentage = confidence * 100
    return f"{percentage:.1f}%"


def pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
    """
    Convert PIL Image to OpenCV format
    
    Args:
        pil_image: PIL Image object
        
    Returns:
        OpenCV image (numpy array in RGB)
    """
    return np.array(pil_image.convert('RGB'))


def cv2_to_pil(cv2_image: np.ndarray) -> Image.Image:
    """
    Convert OpenCV image to PIL format
    
    Args:
        cv2_image: OpenCV image (numpy array)
        
    Returns:
        PIL Image object
    """
    if cv2_image.shape[2] == 3:
        return Image.fromarray(cv2_image)
    else:
        return Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))


def draw_face_box(image: np.ndarray, location: Tuple[int, int, int, int], 
                  name: str = None, confidence: float = None,
                  color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """
    Draw a bounding box and label on an image
    
    Args:
        image: Input image
        location: Face location as (top, right, bottom, left)
        name: Name to display
        confidence: Confidence score
        color: Box color in RGB
        
    Returns:
        Image with annotations
    """
    top, right, bottom, left = location
    
    # Draw rectangle with thicker border for better visibility
    cv2.rectangle(image, (left, top), (right, bottom), color, 3)
    
    # Draw label if provided
    if name:
        label = name
        if confidence is not None:
            label += f" ({confidence:.0%})"
        
        # Use larger font for better visibility
        font_scale = 0.8
        thickness = 2
        
        # Draw label background with black fill for contrast
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        label_y = top - 10 if top - 10 > label_size[1] + 5 else bottom + 25
        
        # Black background rectangle for better text contrast
        cv2.rectangle(image, 
                     (left, label_y - label_size[1] - 8),
                     (left + label_size[0] + 10, label_y + 5),
                     (0, 0, 0), -1)
        
        # Colored border around label
        cv2.rectangle(image, 
                     (left, label_y - label_size[1] - 8),
                     (left + label_size[0] + 10, label_y + 5),
                     color, 2)
        
        # White text for maximum contrast on black background
        cv2.putText(image, label, (left + 5, label_y - 2),
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
    
    return image


def create_member_card(name: str, registration_date: str, index: int):
    """
    Create a member information card
    
    Args:
        name: Member name
        registration_date: Registration date string
        index: Member index
    """
    with st.container():
        col1, col2, col3 = st.columns([3, 2, 1])
        with col1:
            st.write(f"**{name}**")
        with col2:
            st.write(f"📅 {registration_date}")
        with col3:
            return st.button("🗑️ Delete", key=f"delete_{index}")
    return False
