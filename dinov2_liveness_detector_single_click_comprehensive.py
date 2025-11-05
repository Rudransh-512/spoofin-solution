import cv2
import torch
import numpy as np
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification
import time
import os
import math

# Error constants
FACE_CLOSE_TO_BORDER = 'FACE_CLOSE_TO_BORDER'
FACE_CLOSE_TO_BORDER_MESSAGE = "Your face is not within the camera's view."

FACE_TOO_CLOSE = 'FACE_TOO_CLOSE'
FACE_TOO_CLOSE_MESSAGE = 'Face is too close to the camera.'

FACE_CROPPED = 'FACE_CROPPED'
FACE_CROPPED_MESSAGE = "Your face is not within the camera's view."

FACE_IS_OCCLUDED = 'FACE_IS_OCCLUDED'
FACE_IS_OCCLUDED_MESSAGE = "Something is covering the face. Please make sure it is fully visible."

FACE_NOT_FOUND = 'FACE_NOT_FOUND'
FACE_NOT_FOUND_MESSAGE = "Face not detected"

TOO_MANY_FACES = 'TOO_MANY_FACES'
TOO_MANY_FACES_MESSAGE = "Multiple faces detected"

FACE_TOO_SMALL = 'FACE_TOO_SMALL'
FACE_TOO_SMALL_MESSAGE = "Move closer to device"

EYES_CLOSED = 'EYES_CLOSED'
EYES_CLOSED_MESSAGE = "Your eyes are closed. Please open them and try again."

FACE_ANGLE_TOO_LARGE = 'FACE_ANGLE_TOO_LARGE'
FACE_ANGLE_TOO_LARGE_MESSAGE = "Please keep your face straight"

class DINOv2LivenessDetector:
    def __init__(self, model_name="nguyenkhoa/dinov2_Liveness_detection_v2.2.2", device=None):
        """
        DINOv2-based liveness detector from HuggingFace with comprehensive calibration guidance
        Automatically detects if CUDA is available and uses GPU if possible
        """
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        print(f"Loading DINOv2 liveness detection model: {model_name}")
        print(f"Using device: {self.device}")
        
        try:
            # Load processor and model
            self.processor = AutoImageProcessor.from_pretrained(model_name)
            self.model = AutoModelForImageClassification.from_pretrained(model_name)
            
            self.model.to(self.device)
            self.model.eval()
            
            # Load face detection and eye detection models
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            self.profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
            
            # Load additional models for better face analysis
            self.smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
            
            # Print model info
            print("Model labels:", self.model.config.id2label)
            print("✓ DINOv2 liveness model loaded successfully")
            print(f"✓ Using {'GPU' if self.device.startswith('cuda') else 'CPU'} for inference")
            
        except Exception as e:
            print(f"✗ Error loading DINOv2 model: {e}")
            raise
    
    def detect_faces_improved(self, frame):
        """
        Improved face detection with distance estimation to pick the nearest face
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces with more conservative parameters to reduce false positives
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.08,    # Less aggressive scaling to avoid over-detection
            minNeighbors=6,      # Higher number of neighbors required to confirm detection
            minSize=(60, 60),   # Larger minimum size to filter out small false detections
            maxSize=(500, 500), # Added maximum face size to ignore overly large detections
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        # Format faces with size for sorting (largest first = closest)
        formatted_faces = []
        for (x, y, w, h) in faces:
            # Add face area as a proxy for distance (larger area = closer)
            face_area = w * h
            formatted_faces.append((x, y, w, h, 'frontal', face_area))
        
        # If no frontal faces detected, try profile face detection
        if len(formatted_faces) == 0:
            profile_faces = self.profile_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60),
                maxSize=(500, 500),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            # Format profile faces too
            for (x, y, w, h) in profile_faces:
                face_area = w * h
                formatted_faces.append((x, y, w, h, 'profile', face_area))
        
        return formatted_faces

    def detect_eye_status(self, frame, face_coords):
        """
        Detect if eyes are open or closed using the eye classifier
        """
        x, y, w, h = face_coords
        face_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Extract the face region
        roi_gray = face_gray[y:y+h, x:x+w]
        
        # Detect eyes
        eyes = self.eye_cascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(20, 20)
        )
        
        # If fewer than 2 eyes detected, consider eyes closed or occluded
        return len(eyes) >= 2  # True if both eyes likely visible

    def detect_face_occlusion(self, frame, face_coords):
        """
        Detect if face is occluded (e.g. by mask, hands, etc.)
        """
        x, y, w, h = face_coords
        face_roi = frame[y:y+h, x:x+w]
        
        # Convert to grayscale for easier processing
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        
        # Calculate variance of laplacian to detect blur/smoothing (possible occlusion)
        # Higher variance typically means more natural face texture
        variance_of_laplacian = cv2.Laplacian(gray_face, cv2.CV_64F).var()
        
        # If variance is too low, it might be occluded
        is_likely_occluded = variance_of_laplacian < 100
        
        # Additional check: color distribution consistency (masks often have uniform color)
        # Convert to HSV for better color analysis
        hsv_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv_face)
        
        # Check if saturation is very low (indicating a gray mask) or if there's 
        # unusual color clustering that might suggest a mask
        mean_saturation = np.mean(s)
        
        # If saturation is too low, face might be covered
        low_saturation = mean_saturation < 30  # Adjust threshold as needed
        
        return is_likely_occluded or low_saturation

    def analyze_face_angle(self, frame, face_coords):
        """
        Analyze face angle to detect if too tilted
        """
        x, y, w, h = face_coords
        
        # Extract the face region
        face_roi = frame[y:y+h, x:x+w]
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        
        # Detect eyes in the face region - this helps determine head angle
        eyes = self.eye_cascade.detectMultiScale(
            gray_face,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(15, 15)
        )
        
        if len(eyes) >= 2:
            # Sort eyes by x position to identify left and right eyes
            eyes = sorted(eyes, key=lambda eye: eye[0])
            
            if len(eyes) >= 2:
                # Calculate the angle between the eyes to detect head tilt
                left_eye = eyes[0]  # Leftmost eye
                right_eye = eyes[1]  # Rightmost eye
                
                # Calculate centers of both eyes
                left_eye_center = (int(left_eye[0] + left_eye[2] / 2), int(left_eye[1] + left_eye[3] / 2))
                right_eye_center = (int(right_eye[0] + right_eye[2] / 2), int(right_eye[1] + right_eye[3] / 2))
                
                # Calculate angle of the line connecting the eyes
                dx = right_eye_center[0] - left_eye_center[0]
                dy = right_eye_center[1] - left_eye_center[1]
                
                # Calculate angle in degrees
                angle = math.degrees(math.atan2(dy, dx))
                
                # If angle is more than 15 degrees, consider it tilted
                return abs(angle) > 15  # True if angle is too large
                
        return False  # Default to not tilted if we can't determine

    def analyze_face_position_and_size(self, frame, faces):
        """
        Comprehensive analysis of face position and size to provide detailed guidance.
        If multiple faces detected, select the nearest one based on size.
        """
        if len(faces) == 0:
            return None, FACE_NOT_FOUND, FACE_NOT_FOUND_MESSAGE, ["NO_FACE"]
        
        # If multiple faces detected, select the nearest one based on size (largest = closest)
        # Sort by face area (index 5) - largest first (closest)
        faces_sorted = sorted(faces, key=lambda f: f[5], reverse=True)
        
        # Check if we have multiple large faces that are too similar in size
        if len(faces) > 1:
            largest_area = faces_sorted[0][5]
            second_largest_area = faces_sorted[1][5]
            # If the two largest faces are within 50% size of each other, consider it ambiguous
            if largest_area / second_largest_area < 1.5:
                return None, TOO_MANY_FACES, TOO_MANY_FACES_MESSAGE, ["MULTIPLE_FACES"]
        
        # Get the selected (closest) face
        x, y, w, h, face_type, face_area = faces_sorted[0]
        
        frame_h, frame_w = frame.shape[:2]
        
        # Calculate face metrics
        face_area_ratio = (w * h) / (frame_w * frame_h)
        face_center_x = x + w/2
        face_center_y = y + h/2
        frame_center_x = frame_w / 2
        frame_center_y = frame_h / 2
        
        # Position analysis
        center_deviation_x = abs(face_center_x - frame_center_x) / frame_w
        center_deviation_y = abs(face_center_y - frame_center_y) / frame_h
        
        # Provide guidance based on current positioning
        guidance = []
        
        # Size guidance
        if face_area < 3600:  # Too small area (60x60 pixels)
            guidance.append("FACE_TOO_SMALL")
        elif face_area_ratio < 0.1:  # Too small as percentage of frame
            guidance.append("MOVE_CLOSER")
        elif face_area_ratio > 0.4:  # Too large
            guidance.append("MOVE_BACK")
        else:
            guidance.append("SIZE_GOOD")
        
        # Horizontal positioning
        border_margin = min(frame_w, frame_h) * 0.1
        if (x < border_margin or x + w > frame_w - border_margin):  # Face near left/right border
            guidance.append("FACE_NEAR_BORDER")
        elif center_deviation_x > 0.2:  # Too far left/right from center
            if face_center_x < frame_center_x:
                guidance.append("MOVE_RIGHT")
            else:
                guidance.append("MOVE_LEFT")
        else:
            guidance.append("HORIZONTALLY_CENTERED")
        
        # Vertical positioning
        if (y < border_margin or y + h > frame_h - border_margin):  # Face near top/bottom border
            guidance.append("FACE_NEAR_BORDER")  # Also considered as "cropped" when near vertical borders
        elif center_deviation_y > 0.15:  # Too far up/down from center
            if face_center_y < frame_center_y:
                guidance.append("MOVE_DOWN")
            else:
                guidance.append("MOVE_UP")
        else:
            guidance.append("VERTICALLY_CENTERED")
        
        # Additional checks for face quality
        # Check if eyes are open
        eyes_open = self.detect_eye_status(frame, (x, y, w, h))
        if not eyes_open:
            guidance.append("EYES_CLOSED")
        
        # Check if face appears occluded
        face_occluded = self.detect_face_occlusion(frame, (x, y, w, h))
        if face_occluded:
            guidance.append("FACE_OCCLUDED")
        
        # Check face angle
        face_tilted = self.analyze_face_angle(frame, (x, y, w, h))
        if face_tilted:
            guidance.append("FACE_ANGLE_TOO_LARGE")
        
        # Check distance from camera
        if face_area_ratio > 0.5:  # If face takes up more than 50% of frame
            guidance.append("FACE_TOO_CLOSE")
        
        # Determine the most critical error to return
        error_code = None
        error_message = None
        
        # Prioritize errors based on severity
        if "FACE_TOO_SMALL" in guidance:
            error_code = FACE_TOO_SMALL
            error_message = FACE_TOO_SMALL_MESSAGE
        elif "FACE_NEAR_BORDER" in guidance and "VERTICALLY_CENTERED" not in guidance and "HORIZONTALLY_CENTERED" not in guidance:
            # If face is near border and not well centered
            error_code = FACE_CLOSE_TO_BORDER
            error_message = FACE_CLOSE_TO_BORDER_MESSAGE
        elif "FACE_CROPPED" in guidance:  # This condition is now covered by "FACE_NEAR_BORDER"
            error_code = FACE_CROPPED
            error_message = FACE_CROPPED_MESSAGE
        elif "FACE_OCCLUDED" in guidance:
            error_code = FACE_IS_OCCLUDED
            error_message = FACE_IS_OCCLUDED_MESSAGE
        elif "EYES_CLOSED" in guidance:
            error_code = EYES_CLOSED
            error_message = EYES_CLOSED_MESSAGE
        elif "FACE_ANGLE_TOO_LARGE" in guidance:
            error_code = FACE_ANGLE_TOO_LARGE
            error_message = FACE_ANGLE_TOO_LARGE_MESSAGE
        elif "FACE_TOO_CLOSE" in guidance:
            error_code = FACE_TOO_CLOSE
            error_message = FACE_TOO_CLOSE_MESSAGE
        elif len(faces) > 1:
            error_code = TOO_MANY_FACES
            error_message = TOO_MANY_FACES_MESSAGE
        
        # Add padding around the face for better capture
        padding = int(min(w, h) * 0.3)  # Increased padding
        x_padded = max(0, x - padding)
        y_padded = max(0, y - padding)
        w_padded = min(frame_w - x_padded, w + 2 * padding)
        h_padded = min(frame_h - y_padded, h + 2 * padding)
        
        face_roi = frame[y_padded:y_padded+h_padded, x_padded:x_padded+w_padded]
        face_coords = (x_padded, y_padded, w_padded, h_padded)
        
        return face_roi, error_code, error_message, guidance

    def predict_liveness(self, frame):
        """
        Predict liveness using DINOv2 model with comprehensive guidance
        """
        try:
            # Detect faces with improved method
            faces = self.detect_faces_improved(frame)
            
            # Analyze face position and size
            face_roi, error_code, error_message, guidance = self.analyze_face_position_and_size(frame, faces)
            
            if face_roi is None or error_code is not None:
                # Quality check failed
                return {
                    'final_prediction': -1,  # Invalid state
                    'final_confidence': 0.0,
                    'prob_real': 0.0,
                    'prob_spoof': 0.0,
                    'predicted_label': 'invalid',
                    'predicted_class_idx': -1,
                    'error_code': error_code,
                    'error_message': error_message,
                    'guidance': guidance if isinstance(guidance, list) else ["NO_FACE"],
                    'face_coordinates': None,
                    'face_detected': len(faces) > 0
                }
            
            # Convert BGR to RGB
            rgb_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL Image
            pil_image = Image.fromarray(rgb_face)
            
            # Process image
            inputs = self.processor(pil_image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Run inference
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=-1)
                
                # Get predicted class and confidence
                predicted_class_idx = logits.argmax(-1).item()
                confidence = probabilities[0][predicted_class_idx].item()
                
                # Get class label
                predicted_label = self.model.config.id2label[predicted_class_idx]
                
                # Convert to our standard format (0=SPOOF, 1=REAL)
                if predicted_label.lower() == "bonafide":
                    final_prediction = 1  # REAL
                else:
                    final_prediction = 0  # SPOOF
                
                # Get probabilities for both classes
                prob_spoof = 0.0
                prob_real = 0.0
                
                for idx, label in self.model.config.id2label.items():
                    if label.lower() == "spoof":
                        prob_spoof = probabilities[0][idx].item()
                    elif label.lower() == "bonafide":
                        prob_real = probabilities[0][idx].item()
                
                return {
                    'final_prediction': final_prediction,
                    'final_confidence': confidence,
                    'prob_real': prob_real,
                    'prob_spoof': prob_spoof,
                    'predicted_label': predicted_label,
                    'predicted_class_idx': predicted_class_idx,
                    'error_code': None,
                    'error_message': None,
                    'guidance': guidance,
                    'face_coordinates': (0, 0, face_roi.shape[1], face_roi.shape[0]),
                    'face_detected': True
                }
                
        except Exception as e:
            print(f"Error in prediction: {e}")
            # Return safe defaults
            return {
                'final_prediction': -1,
                'final_confidence': 0.0,
                'prob_real': 0.0,
                'prob_spoof': 0.0,
                'predicted_label': 'error',
                'predicted_class_idx': -1,
                'error_code': 'INTERNAL_ERROR',
                'error_message': str(e),
                'guidance': ['ERROR'],
                'face_coordinates': None,
                'face_detected': False
            }

def get_guidance_message(guidance_list):
    """
    Convert guidance list to human-readable messages
    """
    messages = []
    
    # Size guidance
    if "FACE_TOO_SMALL" in guidance_list:
        messages.append("⚠️  Move closer to the camera")
    elif "MOVE_CLOSER" in guidance_list:
        messages.append("👉 Move closer to the camera")
    elif "MOVE_BACK" in guidance_list:
        messages.append("👉 Move back from the camera")
    elif "SIZE_GOOD" in guidance_list:
        messages.append("✅ Distance is good")
    
    # Horizontal positioning
    if "MOVE_LEFT" in guidance_list:
        messages.append("👉 Move left")
    elif "MOVE_RIGHT" in guidance_list:
        messages.append("👉 Move right")
    elif "HORIZONTALLY_CENTERED" in guidance_list:
        messages.append("✅ Horizontally centered")
    
    # Vertical positioning
    if "MOVE_UP" in guidance_list:
        messages.append("👉 Tilt your head up")
    elif "MOVE_DOWN" in guidance_list:
        messages.append("👉 Tilt your head down")
    elif "VERTICALLY_CENTERED" in guidance_list:
        messages.append("✅ Vertically centered")
    
    # Border issues
    if "FACE_NEAR_BORDER" in guidance_list:
        messages.append("⚠️  Keep your face more centered")
    
    # Eye issues
    if "EYES_CLOSED" in guidance_list:
        messages.append("👁️  Open your eyes")
    
    # Occlusion issues
    if "FACE_OCCLUDED" in guidance_list:
        messages.append("✋ Remove any covering from your face")
    
    # Face angle issues
    if "FACE_ANGLE_TOO_LARGE" in guidance_list:
        messages.append("😑 Keep your face straight")
    
    # Distance issues
    if "FACE_TOO_CLOSE" in guidance_list:
        messages.append("⚠️  Move back from the camera")
    
    return messages

def main_single_capture():
    """
    Single capture mode with comprehensive calibration guidance
    """
    print("DINOv2 Liveness Detection - Single Capture Mode with Comprehensive Calibration")
    print("=" * 80)
    print("Press 'c' to capture and analyze current frame")
    print("Press 'q' to quit")
    print("Follow on-screen guidance for best positioning")
    print("All error types will be detected and shown when applicable")
    
    # Initialize detector with automatic device detection
    detector = None
    
    try:
        detector = DINOv2LivenessDetector()
    except Exception as e:
        print(f"Error initializing detector: {e}")
        return
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Webcam initialized successfully")
    
    # Test camera resolution
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera resolution: {width}x{height}")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame from webcam")
            break
        
        # Detect faces for guidance (without processing)
        faces_data = detector.detect_faces_improved(frame)
        
        # Extract just the face coordinates for visualization
        faces = [(x, y, w, h) for x, y, w, h, face_type, face_area in faces_data]
        
        guidance_messages = []
        
        if len(faces) == 0:
            guidance_messages = ["🔍 Looking for face... Please position yourself in front of camera"]
        else:
            # Analyze face position and size without causing errors
            _, _, _, guidance = detector.analyze_face_position_and_size(frame, faces_data)
            guidance_messages = get_guidance_message(guidance)
        
        # Display guidance
        y_offset = 30
        cv2.putText(frame, "=== POSITIONING GUIDANCE ===", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        y_offset += 30
        
        for msg in guidance_messages[:5]:  # Show max 5 guidance messages
            cv2.putText(frame, msg, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            y_offset += 25
        
        # Display instructions
        cv2.putText(frame, "Press 'c' to capture, 'q' to quit", (10, frame.shape[0]-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Draw face rectangles for visualization (only for the selected face)
        if len(faces) > 0:
            # Sort faces by area (largest first)
            faces_sorted = sorted(faces_data, key=lambda f: f[5], reverse=True)  # Sort by face area
            
            # Analyze the current frame to determine face status for color coding
            _, _, _, current_guidance = detector.analyze_face_position_and_size(frame, faces_data)
            
            for i, (x, y, w, h, face_type, face_area) in enumerate(faces_sorted):
                if i == 0:  # Largest face (selected face)
                    # Use different colors based on status
                    if isinstance(current_guidance, list) and "FACE_OCCLUDED" in current_guidance:
                        color = (0, 0, 255)  # Red for occluded face
                    elif isinstance(current_guidance, list) and "EYES_CLOSED" in current_guidance:
                        color = (0, 165, 255)  # Orange for closed eyes
                    elif isinstance(current_guidance, list) and "FACE_ANGLE_TOO_LARGE" in current_guidance:
                        color = (255, 0, 255)  # Pink for tilted face
                    elif isinstance(current_guidance, list) and "FACE_TOO_CLOSE" in current_guidance:
                        color = (255, 255, 0)  # Light blue for too close
                    else:
                        color = (0, 255, 0)  # Green for good position
                    
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)  # Color-coded for status
                    cv2.putText(frame, "TARGET FACE", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                else:  # Other faces
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 1)  # Blue for other faces
                    cv2.putText(frame, "OTHER", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        
        # Display the frame
        cv2.imshow('DINOv2 Liveness Detection - Enhanced Mode', frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            # Capture and analyze current frame
            print("\n🔍 Capturing frame for analysis...")
            
            # Analyze the captured frame
            result = detector.predict_liveness(frame)
            
            # Display results
            print("=" * 50)
            if result['error_code'] is not None:
                print(f"❌ QUALITY CHECK FAILED")
                print(f"   Error: {result['error_code']}")
                print(f"   Message: {result['error_message']}")
                
                # Show specific guidance
                if result['guidance']:
                    guidance_msgs = get_guidance_message(result['guidance'])
                    if guidance_msgs:
                        print("   Guidance:")
                        for msg in guidance_msgs:
                            print(f"     {msg}")
            elif result['final_prediction'] == -1:
                print(f"❌ ANALYSIS FAILED")
                print(f"   Error: Internal processing error")
            else:
                # Successful analysis
                label = "REAL" if result['final_prediction'] == 1 else "SPOOF"
                
                print(f"✅ ANALYSIS COMPLETE")
                print(f"   Confidence: {result['final_confidence']:.4f}")
                print(f"   Model Label: {result['predicted_label']}")
                print(f"   REAL Prob: {result['prob_real']:.4f}")
                print(f"   SPOOF Prob: {result['prob_spoof']:.4f}")
                
                # Exit after successful capture
                break
            
            print("=" * 50)
        
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Single capture mode ended.")

def main():
    """
    Main function that starts the single capture mode with comprehensive face detection
    """
    print("DINOv2 Liveness Detection System - Single Click Mode (Comprehensive)")
    print("=" * 50)
    main_single_capture()

if __name__ == "__main__":
    main()