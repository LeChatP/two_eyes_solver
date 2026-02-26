import cv2
import numpy as np
import os

col_x, col_y, col_w, col_h = 193, 160, 874, 325
row_x, row_y, row_w, row_h = 0, 490, 190, 860

def clean_image(img):
    """Crops the image to the bounding box of non-white pixels."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
        
    # Threshold to find non-white pixels. 
    non_white_pixels = np.where(gray < 250)

    if non_white_pixels[0].size == 0 or non_white_pixels[1].size == 0:
        return None

    # Get bounding box coordinates
    min_y = np.min(non_white_pixels[0])
    max_y = np.max(non_white_pixels[0])
    min_x = np.min(non_white_pixels[1])
    max_x = np.max(non_white_pixels[1])

    return img[min_y:max_y+1, min_x:max_x+1]

def preprocess_for_ocr(image):
    """Preprocess image to binary for better segmentation"""
    # Convert to grayscale if not already
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
        
    # Apply threshold to get binary image (Otsu's binarization)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Invert if needed (we want text=0 (black), bg=255 (white) usually, 
    # but for projection we usually want text=1.
    if np.mean(thresh) < 127:  # If more black than white, invert
        thresh = 255 - thresh
    
    # Clean up noise
    kernel = np.ones((2,2), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    return cleaned

def extract_from_rows(row_region, number_of_rows=20):
    processed = preprocess_for_ocr(row_region)
    height = processed.shape[0]
    row_height = height // number_of_rows
    
    extracted_templates = []
    
    print(f"Scanning rows for templates...")
    for i in range(number_of_rows):
        y_start = i * row_height
        y_end = min(y_start + row_height - 1, height)
        
        row_crop = processed[y_start:y_end, :]
        if row_crop.shape[0] < 3: continue
        
        # Analyze horizontal spacing (vertical projection of inverted image)
        inverted = 255 - row_crop
        v_hist = np.sum(inverted, axis=0) # Sum columns
        has_text = v_hist > 0
        
        transitions = np.diff(has_text.astype(int))
        starts = np.where(transitions == 1)[0] + 1
        ends = np.where(transitions == -1)[0] + 1
        
        if len(has_text) > 0 and has_text[0]: starts = np.insert(starts, 0, 0)
        if len(has_text) > 0 and has_text[-1]: ends = np.append(ends, len(has_text))
        
        segments = list(zip(starts, ends))
        if not segments: continue
        
        # Merge close segments (digits of same number)
        # Rows split numbers with a space of 10 pixels
        # If segments are closer than 8 pixels, merge them.
        merge_threshold = 8 
        grouped_segments = []
        
        if segments:
            current_s, current_e = segments[0]
            for next_s, next_e in segments[1:]:
                if next_s - current_e < merge_threshold:
                    current_e = next_e
                else:
                    grouped_segments.append((current_s, current_e))
                    current_s, current_e = next_s, next_e
            grouped_segments.append((current_s, current_e))
            
        for s, e in grouped_segments:
            # Revert to original crop coordinates to extract clean image
            crop = row_crop[:, s:e]
            cleaned = clean_image(crop)
            if cleaned is not None:
                extracted_templates.append(cleaned)
                
    return extracted_templates

def extract_from_cols(col_region, number_of_cols=20):
    processed = preprocess_for_ocr(col_region)
    width = processed.shape[1]
    col_width = width // number_of_cols 
    
    extracted_templates = []
    
    print(f"Scanning columns for templates...")
    for i in range(number_of_cols):
        x_start = int(i * (width / number_of_cols))
        x_end = int((i + 1) * (width / number_of_cols))
        
        col_crop = processed[:, x_start:x_end]
        if col_crop.shape[1] < 3: continue
        
        # Analyze vertical spacing (horizontal projection)
        inverted = 255 - col_crop
        h_projection = np.sum(inverted, axis=1) # Sum rows
        is_text = h_projection > 0
        
        transitions = np.diff(is_text.astype(int))
        starts = np.where(transitions == 1)[0] + 1
        ends = np.where(transitions == -1)[0] + 1
        
        if len(is_text) > 0 and is_text[0]: starts = np.insert(starts, 0, 0)
        if len(is_text) > 0 and is_text[-1]: ends = np.append(ends, len(is_text))
        
        segments = list(zip(starts, ends))
        
        # Merge close segments (vertical)
        # Columns separate numbers with a space of 5 pixels vertically.
        merge_threshold = 5
        
        grouped_segments = []
        if segments:
            current_s, current_e = segments[0]
            for next_s, next_e in segments[1:]:
                if next_s - current_e < merge_threshold:
                    current_e = next_e
                else:
                    grouped_segments.append((current_s, current_e))
                    current_s, current_e = next_s, next_e
            grouped_segments.append((current_s, current_e))
            
        for s, e in grouped_segments:
            if e - s < 5: continue # Too small
            
            crop = col_crop[s:e, :]
            cleaned = clean_image(crop)
            if cleaned is not None:
                extracted_templates.append(cleaned)

    return extracted_templates

def save_unique_templates(templates, output_dir='extracted_templates'):
    os.makedirs(output_dir, exist_ok=True)
    
    unique_templates = []
    
    print(f"Filtering {len(templates)} extracted items for uniqueness...")
    
    for idx, temp in enumerate(templates):
        is_unique = True
        
        for i, existing in enumerate(unique_templates):
            # 1. Aspect ratio check
            h1, w1 = temp.shape
            h2, w2 = existing.shape
            
            if h1 == 0 or w1 == 0 or h2 == 0 or w2 == 0: continue
            
            # If shape is very different
            if abs(h1 - h2) > 5 or abs(w1 - w2) > 5:
                continue

            # 2. Template Match (normalized correlation)
            try:
                resized = cv2.resize(temp, (w2, h2))
                res = cv2.matchTemplate(resized, existing, cv2.TM_CCOEFF_NORMED)
                score = np.max(res)
                
                #if score > 0.90: # 90% similarity
                #    is_unique = False
                #    break
            except:
                pass
        
        if is_unique:
            unique_templates.append(temp)
            cv2.imwrite(f"{output_dir}/template_{len(unique_templates)}.png", temp)
            
    print(f"Saved {len(unique_templates)} unique templates to {output_dir}")

def find_template():
    """Open the screen.png image, looks for templates."""
    screen_path = 'screen.png'
    if not os.path.exists(screen_path):
        print("screen.png not found")
        return

    img = cv2.imread(screen_path)
    if img is None:
        print("Could not load screen.png")
        return
        
    height, width = img.shape[:2]
    
    if height < row_y+row_h or width < col_x+col_w:
        print("Image dimensions too small")
        return

    row_region = img[row_y:row_y+row_h, row_x:row_x+row_w]
    col_region = img[col_y:col_y+col_h, col_x:col_x+col_w]
    
    row_templates = extract_from_rows(row_region)
    col_templates = extract_from_cols(col_region)
    
    all_templates = row_templates + col_templates
    save_unique_templates(all_templates, output_dir='extracted_templates')

if __name__ == "__main__":
    find_template()
    # for i in range(1,16):
    #     try:
    #         # remove_white_strips(f'row/{i}.png') # remove_white_strips no longer standalone
    #         pass
    #     except Exception as e:
    #         print(f"Error processing row/{i}.png: {e}")