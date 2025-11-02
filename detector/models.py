from django.db import models
from django.utils import timezone


class DetectionResult(models.Model):
    """Model to store detection results"""
    image = models.ImageField(upload_to='uploads/')
    result_image = models.ImageField(upload_to='results/', null=True, blank=True)
    confidence = models.FloatField(null=True, blank=True)
    pupil_detected = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']
