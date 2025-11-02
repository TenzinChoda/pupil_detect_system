"""
Utility functions for pupil detection
"""
import numpy as np
import cv2
from PIL import Image
from tensorflow import keras
from tensorflow.keras import losses, metrics
from django.conf import settings
import os


# Global variable to store the loaded model
_model = None


def load_model():
    """Load the CNN model once and cache it"""
    global _model
    if _model is None:
        model_path = settings.MODEL_PATH
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")
        
        # Load model with compile=False (for inference we don't need optimizer/metrics)
        # This avoids issues with deserializing metrics like MSE across different Keras versions
        # If compile=False doesn't work, we'll try with custom objects for metrics
        try:
            _model = keras.models.load_model(str(model_path), compile=False)
        except Exception as e:
            # If compile=False fails, try with custom objects to handle metric deserialization
            try:
                # Provide common metrics and losses that might be needed during deserialization
                custom_objects = {
                    'mse': metrics.MeanSquaredError(),
                    'MeanSquaredError': metrics.MeanSquaredError(),
                    'mean_squared_error': metrics.mean_squared_error,
                    'acc': metrics.accuracy,
                    'accuracy': metrics.accuracy,
                    'binary_crossentropy': losses.binary_crossentropy,
                    'categorical_crossentropy': losses.categorical_crossentropy,
                }
                _model = keras.models.load_model(str(model_path), compile=False, custom_objects=custom_objects)
            except Exception as e2:
                # Last resort: try loading normally (may still fail with the original error)
                raise Exception(
                    f"Failed to load model. Tried compile=False and custom objects. "
                    f"Original error: {str(e)}. Second error: {str(e2)}"
                )
    return _model


def preprocess_image(image, model=None):
    """
    Preprocess image for model prediction.
    Model expects: 128x128 grayscale images (1, 128, 128, 1)
    """
    # Convert PIL Image to numpy array
    if isinstance(image, Image.Image):
        img_array = np.array(image)
    else:
        img_array = image
    
    # Store original for result display
    original_img = img_array.copy()
    
    # Convert to grayscale if needed
    if len(img_array.shape) == 3:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    # Resize to 128x128 (as used in training)
    IMG_SIZE = 128
    img_resized = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
    
    # Normalize pixel values to [0, 1]
    img_normalized = img_resized.astype('float32') / 255.0
    
    # Prepare input for model: (batch_size=1, height, width, channels)
    # Shape: (1, 128, 128, 1)
    img_input = img_normalized[np.newaxis, :, :, np.newaxis]
    
    return img_input, original_img


def detect_pupil(image):
    """
    Detect pupil in the given image using the CNN model.
    Model outputs normalized coordinates (x, y) for pupil center.
    
    Args:
        image: PIL Image or numpy array
        
    Returns:
        dict with detection results including:
        - pupil_detected: bool
        - confidence: float (based on coordinate validity)
        - result_image: numpy array with bounding box annotations
    """
    try:
        model = load_model()
        
        # Preprocess image
        img_preprocessed, original_img = preprocess_image(image, model)
        
        # Make prediction - model outputs normalized coordinates (x, y)
        prediction = model.predict(img_preprocessed, verbose=0)[0]
        
        # Extract normalized coordinates
        pred_x, pred_y = float(prediction[0]), float(prediction[1])
        
        # Validate coordinates (should be between 0 and 1)
        pupil_detected = 0.0 <= pred_x <= 1.0 and 0.0 <= pred_y <= 1.0
        
        # Create result image with bounding box
        result_image = original_img.copy()
        if len(result_image.shape) == 2:
            result_image = cv2.cvtColor(result_image, cv2.COLOR_GRAY2RGB)
        
        IMG_SIZE = 128  # Model input size
        BOX_SIZE = int(0.25 * IMG_SIZE)  # Half-size of bounding box (as in training) = 32
        
        # Get original image dimensions for scaling coordinates
        orig_h, orig_w = original_img.shape[:2]
        
        # Scale coordinates from 128x128 model space to original image space
        pred_px = int(pred_x * orig_w)
        pred_py = int(pred_y * orig_h)
        
        # Scale box size to original image dimensions
        # Use the average scaling factor to maintain aspect ratio
        scale_factor = (orig_w / IMG_SIZE + orig_h / IMG_SIZE) / 2.0
        box_size_scaled = int(BOX_SIZE * scale_factor)
        
        if pupil_detected:
            # Draw bounding box centered at predicted coordinates
            box_color = (0, 255, 0)  # Green
            thickness = 3
            
            x1 = max(0, pred_px - box_size_scaled)
            y1 = max(0, pred_py - box_size_scaled)
            x2 = min(orig_w, pred_px + box_size_scaled)
            y2 = min(orig_h, pred_py + box_size_scaled)
            
            cv2.rectangle(result_image, (x1, y1), (x2, y2), box_color, thickness)
            
            # Draw label "Pupil Detected" above the bounding box
            label_text = "Pupil Detected"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.8
            (text_width, text_height), baseline = cv2.getTextSize(label_text, font, font_scale, 2)
            
            # Position label above the bounding box
            label_y = max(y1 - 10, text_height + 10)
            label_x = x1
            
            # Draw filled rectangle for text background
            cv2.rectangle(result_image, 
                         (label_x - 5, label_y - text_height - 5),
                         (label_x + text_width + 5, label_y + 5),
                         box_color, -1)
            
            # Draw label text
            cv2.putText(result_image, label_text, (label_x, label_y),
                       font, font_scale, (255, 255, 255), 2)
            
            # Confidence based on how close coordinates are to image center (optional)
            # Or simply use 1.0 if coordinates are valid
            confidence = 1.0 if pupil_detected else 0.0
        else:
            # Invalid coordinates - show message
            color = (255, 0, 0)  # Red
            text = "No Pupil Detected"
            cv2.putText(result_image, text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            confidence = 0.0
        
        return {
            'pupil_detected': pupil_detected,
            'confidence': confidence,
            'result_image': result_image
        }
    
    except Exception as e:
        raise Exception(f"Error during pupil detection: {str(e)}")


def process_video(video_path):
    """
    Process video frame by frame and detect pupils in each frame.
    
    Args:
        video_path: Path to input video file
        
    Returns:
        Path to output video file with bounding boxes drawn
    """
    import tempfile
    
    # Load model
    model = load_model()
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception("Could not open video file")
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create output video writer
    # Try web-compatible codecs (H.264 is most compatible)
    output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
    
    # Try different codecs for web compatibility
    # 'avc1' (H.264) is most web-compatible, fallback to 'XVID' or 'mp4v'
    fourccs_to_try = [
        cv2.VideoWriter_fourcc(*'avc1'),  # H.264 (most compatible)
        cv2.VideoWriter_fourcc(*'XVID'),  # Xvid MPEG-4
        cv2.VideoWriter_fourcc(*'H264'),  # H.264 alternative
        cv2.VideoWriter_fourcc(*'mp4v'),  # MPEG-4 fallback
    ]
    
    out = None
    for fourcc in fourccs_to_try:
        test_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if test_writer.isOpened():
            out = test_writer
            break
    
    if out is None:
        # Last resort: try with default codec
        out = cv2.VideoWriter(output_path, -1, fps, (width, height))
    
    if not out.isOpened():
        raise Exception("Could not initialize video writer")
    
    IMG_SIZE = 128
    BOX_SIZE = int(0.25 * IMG_SIZE)
    
    # Limit processing to 200 frames
    MAX_FRAMES = 200
    frames_to_process = min(total_frames, MAX_FRAMES)
    
    frame_count = 0
    processed_count = 0
    
    try:
        while frame_count < frames_to_process:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Convert frame to PIL Image for processing
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            
            # Detect pupil in frame
            try:
                result = detect_pupil(pil_image)
                result_frame = result['result_image']
                
                # Convert back to BGR for video writing
                result_frame_bgr = cv2.cvtColor(result_frame, cv2.COLOR_RGB2BGR)
                out.write(result_frame_bgr)
                processed_count += 1
            except Exception as e:
                # If detection fails on a frame, write original frame
                out.write(frame)
            
            # Log progress every 30 frames
            if frame_count % 30 == 0:
                print(f"Processed {frame_count}/{frames_to_process} frames...")
        
        print(f"Video processing complete: {processed_count}/{frames_to_process} frames processed (out of {total_frames} total frames)")
    
    finally:
        cap.release()
        out.release()
    
    # Verify video file was created and has content
    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        raise Exception("Video file was not created properly")
    
    return output_path
