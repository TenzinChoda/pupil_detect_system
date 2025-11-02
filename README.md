# Pupil Detection Web Application

A Django web application for detecting pupils in images using a CNN (Convolutional Neural Network) model.

## Features

- 📤 **Image Upload**: Drag and drop or click to upload images
- 🤖 **AI Detection**: Real-time pupil detection using a trained CNN model
- 📊 **Results Display**: View original and annotated result images with confidence scores
- 🎨 **Modern UI**: Beautiful, responsive user interface

## Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

## Installation

1. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   ```

2. **Activate the virtual environment:**
   
   On Windows:
   ```bash
   venv\Scripts\activate
   ```
   
   On Linux/Mac:
   ```bash
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Setup

1. **Run database migrations:**
   ```bash
   python manage.py makemigrations
   python manage.py migrate
   ```

2. **Create a superuser (optional, for admin access):**
   ```bash
   python manage.py createsuperuser
   ```

## Running the Application

Start the Django development server:
```bash
python manage.py runserver
```

The application will be available at `http://127.0.0.1:8000/`

## Usage

1. Open your browser and navigate to `http://127.0.0.1:8000/`
2. Click on the upload area or drag and drop an image
3. Click the "Detect Pupil" button
4. View the detection results with confidence scores

## Model Configuration

The application uses `pupil_cnn_model.h5` located in the project root. The model preprocessing expects:
- Input size: 224x224 pixels
- Grayscale or RGB images
- Normalized pixel values (0-1 range)

If your model has different input requirements, modify the `preprocess_image` function in `detector/utils.py`.

## Project Structure

```
project/
├── manage.py
├── requirements.txt
├── pupil_cnn_model.h5          # Your trained model
├── pupil_detection/             # Django project settings
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── detector/                    # Main application
│   ├── models.py               # Database models
│   ├── views.py                # View handlers
│   ├── urls.py                 # URL routing
│   ├── utils.py                # Detection utilities
│   └── templates/
│       └── detector/
│           └── index.html      # Main UI
└── media/                       # Uploaded images (auto-created)
```

## Admin Interface

Access the Django admin panel at `http://127.0.0.1:8000/admin/` to view detection history.

## Troubleshooting

### Model Loading Issues
- Ensure `pupil_cnn_model.h5` is in the project root directory
- Check that TensorFlow/Keras versions are compatible with your model

### Image Processing Errors
- Verify image formats are supported (PNG, JPG, JPEG, GIF, BMP)
- Check that images are not corrupted

### Dependencies Issues
- Make sure all packages in `requirements.txt` are installed
- Consider updating TensorFlow if you encounter version conflicts

## Notes

- The model input preprocessing may need adjustment based on how your model was trained
- For production deployment, update `SECRET_KEY` and set `DEBUG = False` in `settings.py`
- Consider adding file size limits and additional security measures for production

## License

This project is open source and available for use and modification.
