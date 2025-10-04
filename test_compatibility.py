import sys
print(f"Python version: {sys.version}")

try:
    import cv2
    print(f"✅ OpenCV version: {cv2.__version__}")
except ImportError as e:
    print(f"❌ OpenCV import failed: {e}")

try:
    import numpy as np
    print(f"✅ NumPy version: {np.__version__}")
except ImportError as e:
    print(f"❌ NumPy import failed: {e}")

try:
    import fitz
    print(f"✅ PyMuPDF version: {fitz.__version__}")
except ImportError as e:
    print(f"❌ PyMuPDF import failed: {e}")