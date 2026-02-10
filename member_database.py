"""
Member Database Management
Handles loading, saving, and managing member face encodings
"""
import json
import os
import face_recognition
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import config


class MemberDatabase:
    """Manages member face encodings database"""
    
    def __init__(self, encodings_file: str = config.ENCODINGS_FILE):
        """
        Initialize the member database
        
        Args:
            encodings_file: Path to the JSON file storing encodings
        """
        self.encodings_file = encodings_file
        self.known_encodings: List[np.ndarray] = []
        self.known_names: List[str] = []
        self.registration_dates: List[str] = []
        self.load_encodings()
    
    def load_encodings(self) -> None:
        """Load member encodings from JSON file"""
        if os.path.exists(self.encodings_file):
            try:
                with open(self.encodings_file, 'r') as f:
                    data = json.load(f)
                    self.known_names = data.get('names', [])
                    # Convert encoding lists back to numpy arrays
                    encodings_data = data.get('encodings', [])
                    self.known_encodings = [np.array(enc) for enc in encodings_data]
                    self.registration_dates = data.get('registration_dates', ['Unknown'] * len(self.known_names))
                    print(f"✓ Loaded {len(self.known_names)} member(s) from database")
            except Exception as e:
                print(f"✗ Error loading encodings: {e}")
                self.known_encodings = []
                self.known_names = []
        else:
            print(f"ℹ No existing database found. Creating new database.")
            self.known_encodings = []
            self.known_names = []
    
    def save_encodings(self) -> bool:
        """
        Save member encodings to JSON file
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Convert numpy arrays to lists for JSON serialization
            data = {
                'names': self.known_names,
                'encodings': [enc.tolist() for enc in self.known_encodings],
                'registration_dates': self.registration_dates
            }
            with open(self.encodings_file, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"✓ Saved {len(self.known_names)} member(s) to database")
            return True
        except Exception as e:
            print(f"✗ Error saving encodings: {e}")
            return False
    
    def register_member(self, name: str, image_path: str) -> Tuple[bool, str]:
        """
        Register a new member from an image
        
        Args:
            name: Name of the member
            image_path: Path to the member's image
            
        Returns:
            Tuple of (success: bool, message: str)
        """
        # Check if member already exists
        if name in self.known_names:
            return False, f"Member '{name}' already exists in database"
        
        # Load the image
        try:
            image = face_recognition.load_image_file(image_path)
        except Exception as e:
            return False, f"Error loading image: {e}"
        
        # Find face encodings
        face_encodings = face_recognition.face_encodings(image)
        
        if len(face_encodings) == 0:
            return False, "No face detected in the image"
        
        if len(face_encodings) > 1:
            return False, f"Multiple faces detected ({len(face_encodings)}). Please use an image with only one face"
        
        # Add the encoding
        self.known_encodings.append(face_encodings[0])
        self.known_names.append(name)
        self.registration_dates.append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        
        # Save to database
        if self.save_encodings():
            return True, f"✓ Successfully registered member: {name}"
        else:
            # Rollback on save failure
            self.known_encodings.pop()
            self.known_names.pop()
            return False, "Failed to save to database"
    
    def delete_member(self, name: str) -> Tuple[bool, str]:
        """
        Delete a member from the database
        
        Args:
            name: Name of the member to delete
            
        Returns:
            Tuple of (success: bool, message: str)
        """
        if name not in self.known_names:
            return False, f"Member '{name}' not found in database"
        
        # Find and remove the member
        index = self.known_names.index(name)
        self.known_encodings.pop(index)
        self.known_names.pop(index)
        self.registration_dates.pop(index)
        
        # Save to database
        if self.save_encodings():
            return True, f"✓ Successfully deleted member: {name}"
        else:
            return False, "Failed to save changes to database"
    
    def get_all_members(self) -> List[str]:
        """
        Get list of all registered members
        
        Returns:
            List of member names
        """
        return self.known_names.copy()
    
    def get_member_count(self) -> int:
        """Get the number of registered members"""
        return len(self.known_names)
    
    def get_encodings(self) -> Tuple[List[np.ndarray], List[str]]:
        """
        Get all encodings and names
        
        Returns:
            Tuple of (encodings, names)
        """
        return self.known_encodings, self.known_names
    
    def get_member_details(self) -> List[Dict[str, str]]:
        """
        Get detailed information about all members
        
        Returns:
            List of dictionaries with member details
        """
        members = []
        for i, name in enumerate(self.known_names):
            members.append({
                'name': name,
                'registration_date': self.registration_dates[i] if i < len(self.registration_dates) else 'Unknown',
                'index': i
            })
        return members
    
    def get_member_stats(self) -> Dict[str, any]:
        """
        Get statistics about registered members
        
        Returns:
            Dictionary with statistics
        """
        total = len(self.known_names)
        recent = 0
        
        # Count members registered today
        today = datetime.now().strftime("%Y-%m-%d")
        for date_str in self.registration_dates:
            if date_str.startswith(today):
                recent += 1
        
        return {
            'total_members': total,
            'registered_today': recent,
            'database_file': self.encodings_file
        }
    
    def search_members(self, query: str) -> List[str]:
        """
        Search for members by name
        
        Args:
            query: Search query string
            
        Returns:
            List of matching member names
        """
        query_lower = query.lower()
        return [name for name in self.known_names if query_lower in name.lower()]
