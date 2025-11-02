from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_http_methods
from django.conf import settings
from PIL import Image
import numpy as np
from io import BytesIO
import os
import cv2
import tempfile

from .models import DetectionResult
from .utils import detect_pupil, process_video


@ensure_csrf_cookie
def index(request):
    """Main page with upload form"""
    return render(request, 'detector/index.html')


@require_http_methods(["POST"])
@ensure_csrf_cookie
def detect(request):
    """Handle image upload and perform pupil detection"""
    try:
        if 'image' not in request.FILES:
            return JsonResponse({'error': 'No image file provided'}, status=400)
        
        uploaded_file = request.FILES['image']
        
        # Validate file type
        if not uploaded_file.name.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
            return JsonResponse({'error': 'Invalid file type. Please upload an image.'}, status=400)
        
        # Open and validate image
        try:
            image = Image.open(uploaded_file)
            image = image.convert('RGB')  # Ensure RGB format
        except Exception as e:
            return JsonResponse({'error': f'Invalid image file: {str(e)}'}, status=400)
        
        # Perform detection
        result = detect_pupil(image)
        
        # Save original image
        detection_result = DetectionResult.objects.create(
            pupil_detected=result['pupil_detected'],
            confidence=result['confidence']
        )
        detection_result.image.save(uploaded_file.name, uploaded_file, save=False)
        
        # Save result image
        result_img = Image.fromarray(result['result_image'])
        result_buffer = BytesIO()
        result_img.save(result_buffer, format='PNG')
        result_buffer.seek(0)
        
        from django.core.files.base import ContentFile
        result_filename = f"result_{detection_result.id}.png"
        detection_result.result_image.save(
            result_filename,
            ContentFile(result_buffer.read()),
            save=False
        )
        detection_result.save()
        
        # Return JSON response
        return JsonResponse({
            'success': True,
            'pupil_detected': result['pupil_detected'],
            'confidence': round(result['confidence'], 4),
            'image_url': detection_result.image.url,
            'result_image_url': detection_result.result_image.url,
            'detection_id': detection_result.id
        })
    
    except Exception as e:
        return JsonResponse({'error': f'Detection failed: {str(e)}'}, status=500)


@require_http_methods(["POST"])
@ensure_csrf_cookie
def detect_video(request):
    """Handle video upload and perform pupil detection on video frames"""
    try:
        if 'video' not in request.FILES:
            return JsonResponse({'error': 'No video file provided'}, status=400)
        
        uploaded_file = request.FILES['video']
        
        # Validate file type
        if not uploaded_file.name.lower().endswith(('.mp4', '.avi', '.mov', '.webm', '.mkv')):
            return JsonResponse({'error': 'Invalid file type. Please upload a video file.'}, status=400)
        
        # Save uploaded video temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp_video:
            for chunk in uploaded_file.chunks():
                temp_video.write(chunk)
            temp_video_path = temp_video.name
        
        try:
            # Process video
            output_video_path = process_video(temp_video_path)
            
            # Create detection result
            detection_result = DetectionResult.objects.create(
                pupil_detected=True,  # Video processing always detects (processes all frames)
                confidence=1.0
            )
            
            # Save original video
            uploaded_file.seek(0)  # Reset file pointer
            detection_result.image.save(uploaded_file.name, uploaded_file, save=False)
            
            # Save processed video
            with open(output_video_path, 'rb') as processed_video:
                from django.core.files.base import ContentFile
                result_filename = f"result_video_{detection_result.id}.mp4"
                detection_result.result_image.save(
                    result_filename,
                    ContentFile(processed_video.read()),
                    save=False
                )
            
            detection_result.save()
            
            # Cleanup temp files
            os.unlink(temp_video_path)
            if os.path.exists(output_video_path):
                os.unlink(output_video_path)
            
            # Return JSON response
            return JsonResponse({
                'success': True,
                'pupil_detected': True,
                'confidence': 1.0,
                'image_url': detection_result.image.url,
                'result_video_url': detection_result.result_image.url,
                'detection_id': detection_result.id
            })
        
        except Exception as e:
            # Cleanup on error
            if os.path.exists(temp_video_path):
                os.unlink(temp_video_path)
            raise e
    
    except Exception as e:
        return JsonResponse({'error': f'Video processing failed: {str(e)}'}, status=500)
