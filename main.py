"""
Main Face Recognition System Application
Real-time face detection and recognition from webcam feed
"""
import cv2
import time
from member_database import MemberDatabase
from face_detector import FaceDetector
from video_handler import VideoHandler
import config


def main():
    """Main application loop"""
    print("=" * 60)
    print("Face Recognition System")
    print("=" * 60)
    
    # Initialize components
    print("\n[1/3] Initializing member database...")
    database = MemberDatabase()
    member_count = database.get_member_count()
    print(f"    Loaded {member_count} registered member(s)")
    
    print("\n[2/3] Initializing face detector...")
    detector = FaceDetector()
    print(f"    Using model: {config.FACE_DETECTION_MODEL}")
    print(f"    Recognition tolerance: {config.RECOGNITION_TOLERANCE}")
    
    print("\n[3/3] Initializing video capture...")
    video = VideoHandler()
    if not video.initialize_camera():
        print("\n✗ Failed to initialize camera. Exiting...")
        return
    
    print("\n" + "=" * 60)
    print("System ready! Press 'q' to quit")
    print("=" * 60 + "\n")
    
    # Get known encodings from database
    known_encodings, known_names = database.get_encodings()
    
    # Frame processing control
    frame_count = 0
    process_this_frame = True
    
    # FPS calculation
    fps_start_time = time.time()
    fps_counter = 0
    fps_display = 0.0
    
    # Main processing loop
    try:
        while True:
            # Read frame from camera
            ret, frame = video.read_frame()
            if not ret:
                break
            
            # Increment frame counter
            frame_count += 1
            process_this_frame = (frame_count % config.PROCESS_EVERY_N_FRAMES == 0)
            
            # Process frame for face recognition
            detections = []
            if process_this_frame:
                # Resize frame for faster processing
                small_frame = cv2.resize(frame, (0, 0), 
                                        fx=config.RESIZE_FRAME_SCALE,
                                        fy=config.RESIZE_FRAME_SCALE)
                
                # Convert BGR (OpenCV) to RGB (face_recognition)
                rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                
                # Detect and recognize faces
                detections = detector.process_frame(rgb_small_frame, 
                                                   known_encodings, 
                                                   known_names)
            
            # Draw annotations on original frame
            annotated_frame = video.draw_annotations(frame, detections, 
                                                     scale=config.RESIZE_FRAME_SCALE)
            
            # Calculate and draw FPS
            fps_counter += 1
            if time.time() - fps_start_time >= 1.0:
                fps_display = fps_counter / (time.time() - fps_start_time)
                fps_counter = 0
                fps_start_time = time.time()
            
            if config.SHOW_FPS:
                annotated_frame = video.draw_fps(annotated_frame, fps_display)
            
            # Draw system info
            annotated_frame = video.draw_info(annotated_frame, member_count)
            
            # Display the result
            video.display_frame(annotated_frame)
            
            # Check for quit key
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # 'q' or ESC
                print("\n✓ Quit command received")
                break
    
    except KeyboardInterrupt:
        print("\n✓ Interrupted by user")
    
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Clean up
        print("\nCleaning up...")
        video.release()
        print("\n" + "=" * 60)
        print("Face Recognition System terminated")
        print("=" * 60)


if __name__ == "__main__":
    main()
