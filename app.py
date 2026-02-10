"""
Face Recognition System - Streamlit Web Application
Main application with multi-page navigation
"""
import streamlit as st
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from member_database import MemberDatabase
from utils.streamlit_utils import apply_custom_css, show_notification

# Page configuration
st.set_page_config(
    page_title="Face Recognition System",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply custom styling
apply_custom_css()

# Initialize session state
if 'database' not in st.session_state:
    st.session_state.database = MemberDatabase()

# Main header
st.markdown('<h1 class="main-header">👤 Face Recognition System</h1>', unsafe_allow_html=True)

# Sidebar navigation
with st.sidebar:
    st.image("https://api.dicebear.com/7.x/bottts/svg?seed=face-recognition", width=200)
    st.title("Navigation")
    
    # Get database stats
    stats = st.session_state.database.get_member_stats()
    
    st.metric("Registered Members", stats['total_members'])
    st.metric("Registered Today", stats['registered_today'])
    
    st.divider()
    
    st.info("""
    **Welcome to the Face Recognition System!**
    
    Use the pages above to:
    - 📊 View Dashboard
    - ➕ Register Members
    - 🎥 Live Detection
    - 👥 Manage Members
    """)
    
    st.divider()
    
    if st.button("🔄 Refresh Database"):
        st.session_state.database.load_encodings()
        st.rerun()

# Home/Dashboard page
st.header("📊 Dashboard")

# Display statistics in cards
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{stats['total_members']}</div>
            <div class="stat-label">Total Members</div>
        </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{stats['registered_today']}</div>
            <div class="stat-label">Registered Today</div>
        </div>
    """, unsafe_allow_html=True)

with col3:
    database_size = os.path.getsize(stats['database_file']) if os.path.exists(stats['database_file']) else 0
    size_kb = database_size / 1024
    st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{size_kb:.1f} KB</div>
            <div class="stat-label">Database Size</div>
        </div>
    """, unsafe_allow_html=True)

st.divider()

# Recent members
st.subheader("📋 Recent Registrations")

if stats['total_members'] > 0:
    members = st.session_state.database.get_member_details()
    
    # Show last 5 members
    recent_members = sorted(members, key=lambda x: x['registration_date'], reverse=True)[:5]
    
    for member in recent_members:
        col1, col2 = st.columns([3, 1])
        with col1:
            st.write(f"**{member['name']}**")
        with col2:
            st.write(f"📅 {member['registration_date']}")
else:
    st.info("No members registered yet. Go to 'Register Member' page to add your first member!")

st.divider()

# Quick actions
st.subheader("⚡ Quick Actions")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("➕ Register New Member", use_container_width=True):
        st.switch_page("pages/1_Register_Member.py")

with col2:
    if st.button("🎥 Start Live Detection", use_container_width=True):
        st.switch_page("pages/2_Live_Detection.py")

with col3:
    if st.button("👥 Manage Members", use_container_width=True):
        st.switch_page("pages/3_Manage_Members.py")

# Footer
st.divider()
st.caption("Face Recognition System v1.0 | Built with Streamlit, OpenCV, and face_recognition")
