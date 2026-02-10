"""
Member Management Page
View, search, and manage registered members
"""
import streamlit as st
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from member_database import MemberDatabase
from utils.streamlit_utils import apply_custom_css

# Page configuration
st.set_page_config(
    page_title="Manage Members - Face Recognition",
    page_icon="👥",
    layout="wide"
)

apply_custom_css()

# Initialize session state
if 'database' not in st.session_state:
    st.session_state.database = MemberDatabase()

if 'confirm_delete' not in st.session_state:
    st.session_state.confirm_delete = None

# Header
st.title("👥 Manage Members")
st.write("View, search, and manage all registered members in the system.")

st.divider()

# Get member stats
stats = st.session_state.database.get_member_stats()

# Stats display
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Members", stats['total_members'])

with col2:
    st.metric("Registered Today", stats['registered_today'])

with col3:
    database_size = os.path.getsize(stats['database_file']) if os.path.exists(stats['database_file']) else 0
    st.metric("Database Size", f"{database_size/1024:.1f} KB")

st.divider()

# Check if there are members
if stats['total_members'] == 0:
    st.info("📝 No members registered yet. Go to the 'Register Member' page to add your first member!")
    if st.button("➕ Register New Member", use_container_width=True):
        st.switch_page("pages/1_Register_Member.py")
    st.stop()

# Search functionality
st.subheader("🔍 Search Members")

col1, col2 = st.columns([3, 1])

with col1:
    search_query = st.text_input(
        "Search by name",
        placeholder="Enter member name...",
        label_visibility="collapsed"
    )

with col2:
    sort_option = st.selectbox(
        "Sort by",
        ["Name (A-Z)", "Name (Z-A)", "Date (Newest)", "Date (Oldest)"],
        label_visibility="collapsed"
    )

st.divider()

# Get all members
members = st.session_state.database.get_member_details()

# Filter by search query
if search_query:
    members = [m for m in members if search_query.lower() in m['name'].lower()]

# Sort members
if sort_option == "Name (A-Z)":
    members.sort(key=lambda x: x['name'])
elif sort_option == "Name (Z-A)":
    members.sort(key=lambda x: x['name'], reverse=True)
elif sort_option == "Date (Newest)":
    members.sort(key=lambda x: x['registration_date'], reverse=True)
else:  # Date (Oldest)
    members.sort(key=lambda x: x['registration_date'])

# Display results count
if search_query:
    st.write(f"Found {len(members)} member(s) matching '{search_query}'")

# Member list
st.subheader("📋 Member List")

if not members:
    st.info("No members found matching your search criteria.")
else:
    # Display members in a grid
    for i in range(0, len(members), 2):
        cols = st.columns(2)
        
        for col_idx, col in enumerate(cols):
            member_idx = i + col_idx
            
            if member_idx < len(members):
                member = members[member_idx]
                
                with col:
                    with st.container():
                        # Member card
                        st.markdown(f"""
                            <div style="background-color: #f0f2f6; padding: 1rem; border-radius: 0.5rem; margin-bottom: 1rem;">
                                <h4 style="margin: 0 0 0.5rem 0;">👤 {member['name']}</h4>
                                <p style="margin: 0; color: #666;">📅 Registered: {member['registration_date']}</p>
                            </div>
                        """, unsafe_allow_html=True)
                        
                        # Action buttons
                        col_a, col_b = st.columns(2)
                        
                        with col_a:
                            if st.button("ℹ️ Details", key=f"details_{member['index']}", use_container_width=True):
                                st.info(f"""
                                **Name:** {member['name']}  
                                **Registration Date:** {member['registration_date']}  
                                **Database Index:** {member['index']}
                                """)
                        
                        with col_b:
                            if st.button("🗑️ Delete", key=f"delete_{member['index']}", use_container_width=True):
                                st.session_state.confirm_delete = member['name']

# Confirmation dialog for deletion
if st.session_state.confirm_delete:
    st.warning(f"⚠️ Are you sure you want to delete **{st.session_state.confirm_delete}**?")
    
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        if st.button("✅ Yes, Delete", use_container_width=True):
            success, message = st.session_state.database.delete_member(st.session_state.confirm_delete)
            
            if success:
                st.success(message)
                st.session_state.confirm_delete = None
                st.rerun()
            else:
                st.error(message)
    
    with col2:
        if st.button("❌ Cancel", use_container_width=True):
            st.session_state.confirm_delete = None
            st.rerun()

st.divider()

# Bulk actions
st.subheader("⚙️ Bulk Actions")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("📥 Export Member List", use_container_width=True):
        import pandas as pd
        
        df = pd.DataFrame(members)
        csv = df.to_csv(index=False)
        
        st.download_button(
            label="💾 Download CSV",
            data=csv,
            file_name="members_list.csv",
            mime="text/csv",
            use_container_width=True
        )

with col2:
    if st.button("🔄 Refresh Database", use_container_width=True):
        st.session_state.database.load_encodings()
        st.success("Database refreshed!")
        st.rerun()

with col3:
    st.markdown("&nbsp;")  # Spacer

# Database info
st.divider()
st.caption(f"Database Location: `{stats['database_file']}`")
