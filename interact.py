import os
import cv2
import numpy as np
from PIL import Image
import subprocess
import time
import pytesseract

def next():
    time.sleep(5)
    # this function takes a screenshot, then find the next button (at position x=656, y=1697, w=176, h=68) with ocr, then click on it with adb
    # true when the next button is detected, false otherwise

    # Take a screenshot using adb
    subprocess.run(['adb', 'exec-out', 'screencap', '-p'], stdout=open('next.png', 'wb'))
    # Load the screenshot
    img = cv2.imread('next.png')
    # Crop the region where the next button is expected to be
    x, y, w, h = 656, 1697, 176, 68
    next_button_region = img[y:y+h, x:x+w]
    # Convert to grayscale and apply thresholding for better OCR results
    gray = cv2.cvtColor(next_button_region, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
    # Use pytesseract to perform OCR on the cropped region
    
    text = pytesseract.image_to_string(thresh, config='--psm 6')
    print(f"OCR Result for Next Button: '{text.strip()}'")
    # Check if the OCR result contains "Next" (case-insensitive)
    if "next" in text.lower():
        print("Next button detected, clicking it...")
        # Click the next button using adb
        subprocess.run(['adb', 'shell', 'input', 'tap', str(x + w//2), str(y + h//2)])
        return True
    else:
        print("Next button not detected, OCR might have failed. Please check the screenshot and OCR result.")
        return False

def reset():
    # it might happen that the nonogram is not properly solved. So we reset the game
    # Click on the option button (at position x=55, y=274, w=90, h=33) with adb
    x, y, w, h = 55, 274, 90, 33
    subprocess.run(['adb', 'shell', 'input', 'tap', str(x + w//2), str(y + h//2)])
    # sleep for 300 ms
    time.sleep(0.3)
    # Click on the reset button (at position x=52, y=530, w=100, h=35) with adb
    x, y, w, h = 52, 530, 100, 35
    subprocess.run(['adb', 'shell', 'input', 'tap', str(x + w//2), str(y + h//2)])