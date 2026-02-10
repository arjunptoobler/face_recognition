# Face Recognition System

A real-time face recognition system with both **Web UI** and command-line interfaces for detecting and identifying members from a live webcam feed.

## 🌐 Web Application (New!)

Launch the **Streamlit web application** for a complete graphical interface:

```bash
cd /home/toobler/Desktop/Arjun/face-detection
source venv/bin/activate
streamlit run app.py
```

**Features:**
- 📊 **Dashboard**: View statistics and recent registrations
- ➕ **Register Member**: Add members via image upload or webcam capture
- 🎥 **Live Detection**: Real-time face recognition with camera feed
- 👥 **Manage Members**: Search, view, and delete registered members
- ⚙️ **Settings**: Configure recognition parameters

## Features

- ✅ **Streamlit Web Application** with intuitive UI for all operations
- ✅ Real-time face detection from webcam
- ✅ Face recognition with confidence scoring
- ✅ Member registration from images or webcam
- ✅ Visual annotations with bounding boxes and labels
- ✅ Member management (view, search, delete)
- ✅ FPS counter for performance monitoring
- ✅ Configurable recognition thresholds
- ✅ JSON-based member database

## System Requirements

- Python 3.7+
- Webcam
- Linux/macOS/Windows

## Installation

### 1. Clone or navigate to the project directory

```bash
cd /home/toobler/Desktop/Arjun/face-detection
```

### 2. Create a virtual environment (recommended)

```bash
python3 -m venv venv
source venv/bin/activate  # On Linux/macOS
# OR
venv\Scripts\activate  # On Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

**Note**: Installing `face_recognition` may take some time as it requires dlib compilation.

## Quick Start

### Method 1: Web Application (Recommended)

```bash
cd /home/toobler/Desktop/Arjun/face-detection
source venv/bin/activate
streamlit run app.py
```

Your browser will automatically open to `http://localhost:8501` with the web interface.

### Method 2: Command Line Interface

### Step 1: Register Members

Before running the face recognition system, you need to register at least one member.

```bash
# Register a member from an image file
python register_member.py --name "John Doe" --image path/to/photo.jpg

# Short form
python register_member.py -n "Jane Smith" -i path/to/photo.jpg
```

**Tips for best results:**
- Use clear, well-lit photos
- Face should be clearly visible and not obscured
- Use images with only one face
- Front-facing photos work best

### Step 2: Run Face Recognition

```bash
python main.py
```

The system will:
1. Load registered members from the database
2. Initialize the webcam
3. Start detecting and recognizing faces in real-time

**Controls:**
- Press `q` or `ESC` to quit the application

## Configuration

Edit `config.py` to customize system behavior:

```python
# Recognition Settings
RECOGNITION_TOLERANCE = 0.6  # Lower = stricter matching (0.0-1.0)
FACE_DETECTION_MODEL = 'hog'  # 'hog' (faster) or 'cnn' (more accurate)

# Performance Settings
PROCESS_EVERY_N_FRAMES = 2  # Process every Nth frame for performance
RESIZE_FRAME_SCALE = 0.25  # Resize frame for faster processing

# Display Settings
COLOR_KNOWN_FACE = (0, 255, 0)  # Green for known faces
COLOR_UNKNOWN_FACE = (0, 0, 255)  # Red for unknown faces
```

## Project Structure

```
face-detection/
├── config.py              # Configuration settings
├── member_database.py     # Member database management
├── face_detector.py       # Face detection and recognition
├── video_handler.py       # Video capture and display
├── main.py               # Main application
├── register_member.py    # Member registration tool
├── requirements.txt      # Python dependencies
├── README.md            # This file
├── data/                # Member encodings (auto-created)
│   └── member_encodings.json
└── images/              # Member photos (optional)
    └── members/
```

## Usage Examples

### View Registered Members

```python
from member_database import MemberDatabase

db = MemberDatabase()
members = db.get_all_members()
print(f"Registered members: {members}")
print(f"Total count: {db.get_member_count()}")
```

### Delete a Member

```python
from member_database import MemberDatabase

db = MemberDatabase()
success, message = db.delete_member("John Doe")
print(message)
```

## Troubleshooting

### Camera not found
- Check that your webcam is connected and not in use by another application
- Try changing `CAMERA_INDEX` in `config.py` (try 0, 1, or 2)

### Low FPS / Slow performance
- Increase `PROCESS_EVERY_N_FRAMES` in `config.py`
- Decrease `RESIZE_FRAME_SCALE` (process smaller frames)
- Use `'hog'` model instead of `'cnn'` for face detection

### Face not recognized
- Ensure the member is registered in the database
- Adjust `RECOGNITION_TOLERANCE` (increase for more lenient matching)
- Try registering with multiple photos from different angles
- Ensure good lighting conditions

### Installation issues with face_recognition
- On Linux: Install cmake and build tools
  ```bash
  sudo apt-get install build-essential cmake
  sudo apt-get install libopenblas-dev liblapack-dev
  ```
- On macOS: Install Xcode Command Line Tools
  ```bash
  xcode-select --install
  ```

## How It Works

1. **Face Detection**: Uses the `face_recognition` library (built on dlib) to detect faces in video frames
2. **Face Encoding**: Generates 128-dimensional face encodings for each detected face
3. **Face Recognition**: Compares encodings against the database using Euclidean distance
4. **Matching**: If distance is below tolerance threshold, face is identified as a known member
5. **Display**: Draws bounding boxes and labels with confidence scores

## Performance Optimization

The system uses several techniques for real-time performance:

- **Frame Skipping**: Processes every Nth frame (configurable)
- **Frame Resizing**: Processes smaller frames for faster detection
- **Efficient Matching**: Uses numpy for fast distance calculations
- **HOG Model**: Uses HOG face detection by default (faster than CNN)

## License

This project is provided as-is for educational and personal use.

## Credits

Built with:
- [face_recognition](https://github.com/ageitgey/face_recognition) by Adam Geitgey
- [OpenCV](https://opencv.org/) for video processing
- [dlib](http://dlib.net/) for face detection and recognition

---

**Note**: This system is designed for controlled environments and educational purposes. For production use, consider additional security measures and privacy protections.
