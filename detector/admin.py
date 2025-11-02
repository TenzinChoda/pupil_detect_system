from django.contrib import admin
from .models import DetectionResult


@admin.register(DetectionResult)
class DetectionResultAdmin(admin.ModelAdmin):
    list_display = ['id', 'pupil_detected', 'confidence', 'created_at']
    list_filter = ['pupil_detected', 'created_at']
    readonly_fields = ['created_at']
