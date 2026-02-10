"""
Face Detection and Recognition Module
Handles face detection, encoding, and recognition
"""
import face_recognition
import numpy as np
from typing import List, Tuple, Optional
import config


class FaceDetector:
    """Handles face detection and recognition"""
    
    def __init__(self, tolerance: float = config.RECOGNITION_TOLERANCE, 
                 model: str = config.FACE_DETECTION_MODEL):
        """
        Initialize the face detector
        
        Args:
            tolerance: How much distance between faces to consider a match (0.0-1.0)
                      Lower is more strict, default is 0.6
            model: 'hog' for CPU (faster) or 'cnn' for GPU (more accurate)
        """
        self.tolerance = tolerance
        self.model = model
        
    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect face locations in a frame
        
        Args:
            frame: RGB image as numpy array
            
        Returns:
            List of face locations as (top, right, bottom, left) tuples
        """
        face_locations = face_recognition.face_locations(frame, model=self.model)
        return face_locations
    
    def get_face_encodings(self, frame: np.ndarray, 
                          face_locations: List[Tuple[int, int, int, int]]) -> List[np.ndarray]:
        """
        Get face encodings for detected faces
        
        Args:
            frame: RGB image as numpy array
            face_locations: List of face locations from detect_faces()
            
        Returns:
            List of 128-dimensional face encodings
        """
        face_encodings = face_recognition.face_encodings(frame, face_locations)
        return face_encodings
    
    def recognize_faces(self, face_encodings: List[np.ndarray],
                       known_encodings: List[np.ndarray],
                       known_names: List[str]) -> List[Tuple[str, float]]:
        """
        Match face encodings against known faces
        
        Args:
            face_encodings: List of face encodings to identify
            known_encodings: List of known face encodings from database
            known_names: List of names corresponding to known encodings
            
        Returns:
            List of (name, confidence) tuples for each face encoding
            Name is "Unknown" if no match is found
        """
        results = []
        
        for face_encoding in face_encodings:
            name = "Unknown"
            confidence = 0.0
            
            if len(known_encodings) > 0:
                # Calculate distances to all known faces
                face_distances = face_recognition.face_distance(known_encodings, face_encoding)
                
                # Find the best match
                best_match_index = np.argmin(face_distances)
                best_distance = face_distances[best_match_index]
                
                # Check if the best match is within tolerance
                if best_distance <= self.tolerance:
                    name = known_names[best_match_index]
                    # Convert distance to confidence (0-1 scale, higher is better)
                    # Distance of 0 = 100% confidence, distance of 1 = 0% confidence
                    confidence = 1.0 - best_distance
            
            results.append((name, confidence))
        
        return results
    
    def process_frame(self, frame: np.ndarray, 
                     known_encodings: List[np.ndarray],
                     known_names: List[str]) -> List[Tuple[Tuple[int, int, int, int], str, float]]:
        """
        Complete face detection and recognition pipeline for a frame
        
        Args:
            frame: RGB image as numpy array
            known_encodings: List of known face encodings from database
            known_names: List of names corresponding to known encodings
            
        Returns:
            List of (location, name, confidence) tuples
            where location is (top, right, bottom, left)
        """
        # Detect faces
        face_locations = self.detect_faces(frame)
        
        if len(face_locations) == 0:
            return []
        
        # Get encodings
        face_encodings = self.get_face_encodings(frame, face_locations)
        
        # Recognize faces
        recognitions = self.recognize_faces(face_encodings, known_encodings, known_names)
        
        # Combine results
        results = []
        for location, (name, confidence) in zip(face_locations, recognitions):
            results.append((location, name, confidence))
        
        return results
