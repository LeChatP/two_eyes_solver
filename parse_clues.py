#!/usr/bin/env python3
"""
Precise OCR extraction for nonogram clues using specific coordinates
"""

import os
import sys

# CRITICAL: Block Tkinter completely before ANY imports
# This prevents PIL and other libraries from using Tkinter backend
os.environ['PILLOW_NO_DISPLAY'] = '1'
os.environ['MPLBACKEND'] = 'Agg'  # Force matplotlib to use non-GUI backend
os.environ['DISPLAY'] = ''  # Disable X11 display

# Block Tkinter import completely to prevent threading issues
class FakeTkinter:
    def __getattr__(self, name):
        raise ImportError("Tkinter is disabled to prevent threading issues")

sys.modules['tkinter'] = FakeTkinter()
sys.modules['Tkinter'] = FakeTkinter()

# Force PIL to avoid Tkinter backend BEFORE any imports
os.environ['PILLOW_NO_DISPLAY'] = '1'

import cv2
import numpy as np
import traceback
import glob
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

# Import PIL with explicit no-display configuration
import PIL.Image
PIL.Image.init()  # Initialize PIL explicitly without GUI backends
from PIL import Image

# GPU acceleration imports
try:
    import torch
    GPU_AVAILABLE = torch.cuda.is_available()
    GPU_DEVICE = "cuda" if GPU_AVAILABLE else "cpu"
except ImportError:
    GPU_AVAILABLE = False
    GPU_DEVICE = "cpu"

# ========== PROCESSOR CLASSES ==========

class TemplateProcessor:
    """Thread-safe template matching processor"""
    
    def __init__(self, templates_dir, grid_rows, grid_cols, match_threshold=0.5, opencv_gpu=False):
        self.templates_dir = templates_dir
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.match_threshold = match_threshold
        self.opencv_gpu = opencv_gpu
        
        self.template_scales = [0.8, 0.9, 1.0, 1.1, 1.2]
        self.match_methods = [
            cv2.TM_CCOEFF_NORMED,
            cv2.TM_CCORR_NORMED, 
            cv2.TM_SQDIFF_NORMED
        ]
    
    def process(self, crop_clean):
        """Thread-safe template matching"""
        max_num = max(self.grid_rows, self.grid_cols)
        
        # Collect all template paths
        all_template_data = []
        for n in range(1, max_num + 1):
            exact_pattern = os.path.join(self.templates_dir, f"{n}.png")
            variant_pattern = os.path.join(self.templates_dir, f"{n}_*.png")
            template_paths = glob.glob(exact_pattern) + glob.glob(variant_pattern)
            
            for path in template_paths:
                all_template_data.append((n, path))
        
        if not all_template_data:
            return None, -1.0
        
        best_match = None
        best_score = -1.0
        
        for n, path in all_template_data:
            try:
                template = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if template is None:
                    continue
                
                template_clean = self._normalize_for_matching(template)
                if template_clean.size == 0:
                    continue
                
                if self.opencv_gpu:
                    score = self._match_with_strategies_gpu(crop_clean, template_clean)
                else:
                    score = self._match_with_strategies_cpu(crop_clean, template_clean)
                    
                if score > best_score:
                    best_score = score
                    best_match = n
                    if score > 0.95:
                        break
            except Exception:
                continue
        
        return best_match, best_score
    
    def _normalize_for_matching(self, img):
        """Enhanced normalization for better template matching"""
        # Remove white strips
        non_white = np.where(img < 250)
        if non_white[0].size == 0:
            return img
        y1, y2 = np.min(non_white[0]), np.max(non_white[0])
        x1, x2 = np.min(non_white[1]), np.max(non_white[1])
        pad = 2
        y1 = max(0, y1 - pad)
        y2 = min(img.shape[0], y2 + 1 + pad)
        x1 = max(0, x1 - pad)
        x2 = min(img.shape[1], x2 + 1 + pad)
        img = img[y1:y2, x1:x2]
        
        if img.size == 0:
            return img
            
        # Apply morphological operations
        kernel = np.ones((2,2), np.uint8)
        img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
        img = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
        
        # Ensure binary
        _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
        
        # Standardize size if too small
        h, w = img.shape
        if h < 15 or w < 10:
            scale = max(15/h, 10/w)
            new_h, new_w = int(h * scale), int(w * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            
        return img
    
    def _match_with_strategies_cpu(self, crop, template):
        """CPU template matching strategies"""
        best_score = -1.0
        
        for scale in self.template_scales:
            scaled_h, scaled_w = int(template.shape[0] * scale), int(template.shape[1] * scale)
            if scaled_h <= 0 or scaled_w <= 0:
                continue
                
            try:
                scaled_template = cv2.resize(template, (scaled_w, scaled_h), interpolation=cv2.INTER_CUBIC)
                resized_crop = cv2.resize(crop, (scaled_w, scaled_h), interpolation=cv2.INTER_CUBIC)
                
                for method in self.match_methods:
                    res = cv2.matchTemplate(resized_crop, scaled_template, method)
                    score = float(np.max(res))
                    
                    if method == cv2.TM_SQDIFF_NORMED:
                        score = 1.0 - score
                        
                    best_score = max(best_score, score)
            except Exception:
                continue
        
        return best_score
    
    def _match_with_strategies_gpu(self, crop, template):
        """GPU template matching strategies"""
        if not self.opencv_gpu:
            return self._match_with_strategies_cpu(crop, template)
            
        best_score = -1.0
        
        try:
            crop_gpu = cv2.cuda_GpuMat()
            template_gpu = cv2.cuda_GpuMat()
            crop_gpu.upload(crop)
            template_gpu.upload(template)
            
            for scale in self.template_scales:
                scaled_h, scaled_w = int(template.shape[0] * scale), int(template.shape[1] * scale)
                if scaled_h <= 0 or scaled_w <= 0:
                    continue
                    
                try:
                    scaled_template_gpu = cv2.cuda.resize(template_gpu, (scaled_w, scaled_h))
                    resized_crop_gpu = cv2.cuda.resize(crop_gpu, (scaled_w, scaled_h))
                    
                    for method in self.match_methods:
                        if method == cv2.TM_SQDIFF_NORMED:
                            continue
                            
                        result = cv2.cuda.matchTemplate(resized_crop_gpu, scaled_template_gpu, method)
                        result_cpu = result.download()
                        score = float(np.max(result_cpu))
                        best_score = max(best_score, score)
                except Exception:
                    continue
                    
            if best_score == -1.0:
                return self._match_with_strategies_cpu(crop, template)
                
        except Exception:
            return self._match_with_strategies_cpu(crop, template)
            
        return best_score


class TesseractProcessor:
    """Thread-safe Tesseract OCR processor"""
    
    def process(self, crop):
        """Thread-safe tesseract processing"""
        if crop is None or crop.size == 0:
            return None, 0.0
            
        try:
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
                cv2.imwrite(tmp_file.name, crop)
                
                result = subprocess.run([
                    "tesseract",
                    tmp_file.name,
                    "stdout",
                    "-c", "tessedit_char_whitelist=0123456789",
                    "--psm", "6"
                ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=True)
                
                os.unlink(tmp_file.name)
                
                digits = ''.join(c for c in result.stdout if c.isdigit())
                
                if digits:
                    number = int(digits)
                    confidence = 0.9 if len(digits) <= 2 else 0.7
                    return number, confidence
                    
        except (subprocess.CalledProcessError, ValueError, OSError):
            pass
            
        return None, 0.0


class TrOCRProcessor:
    """SINGLE-CONTEXT TrOCR processor - NEVER use in threads"""
    
    _processor = None
    _model = None
    _available = False
    _loaded = False
    
    def __init__(self, device="cpu", use_gpu=False):
        self.device = device
        self.use_gpu = use_gpu
        self._ensure_loaded()
    
    @classmethod
    def _ensure_loaded(cls):
        """Ensure TrOCR model is loaded once"""
        if cls._loaded:
            return
        
        try:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            print("Loading TrOCR model...")
            cls._processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-printed')
            cls._model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-printed')
            
            if GPU_AVAILABLE:
                cls._model = cls._model.to(GPU_DEVICE)
                print(f"TrOCR model loaded on {GPU_DEVICE.upper()}!")
            else:
                print("TrOCR model loaded on CPU!")
            
            cls._available = True
        except ImportError:
            print("Warning: transformers not installed, TrOCR unavailable")
            cls._available = False
        except Exception as e:
            print(f"Warning: Failed to load TrOCR model: {e}")
            cls._available = False
        finally:
            cls._loaded = True
    
    def process_single(self, crop):
        """Process single crop - SINGLE CONTEXT ONLY"""
        if not self.__class__._available or crop is None or crop.size == 0:
            return None, 0.0
        
        try:
            # Convert to PIL (local to this call)
            if len(crop.shape) == 3:
                pil_image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            else:
                pil_image = Image.fromarray(crop).convert('RGB')
            
            # Resize if needed
            width, height = pil_image.size
            if width < 64 or height < 32:
                scale = max(64/width, 32/height, 2.0)
                new_size = (int(width * scale), int(height * scale))
                pil_image = pil_image.resize(new_size, Image.Resampling.LANCZOS)
            
            # Process
            pixel_values = self.__class__._processor(images=pil_image, return_tensors="pt").pixel_values
            
            if self.use_gpu:
                pixel_values = pixel_values.to(self.device)
            
            with torch.no_grad():
                generated_ids = self.__class__._model.generate(
                    pixel_values,
                    max_length=10,
                    num_beams=1,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=self.__class__._processor.tokenizer.pad_token_id
                )
            
            if self.use_gpu:
                generated_ids = generated_ids.cpu()
                
            generated_text = self.__class__._processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            pil_image.close()
            
            digits = ''.join(c for c in generated_text if c.isdigit())
            
            if digits and len(digits) <= 3:
                number = int(digits)
                confidence = 0.95 if len(digits) <= 2 else 0.85
                return number, confidence
                
        except Exception as e:
            print(f"TrOCR error: {e}")
            pass
            
        return None, 0.0
    
    def process_batch(self, crops):
        """Process batch of crops - SINGLE CONTEXT ONLY"""
        if not self.__class__._available or not crops:
            return [(None, 0.0)] * len(crops)
        
        try:
            # Convert all to PIL
            pil_images = []
            valid_images = []
            
            for i, crop in enumerate(crops):
                if crop is None or crop.size == 0:
                    pil_images.append(None)
                    continue
                
                if len(crop.shape) == 3:
                    pil_image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                else:
                    pil_image = Image.fromarray(crop).convert('RGB')
                
                width, height = pil_image.size
                if width < 64 or height < 32:
                    scale = max(64/width, 32/height, 2.0)
                    new_size = (int(width * scale), int(height * scale))
                    pil_image = pil_image.resize(new_size, Image.Resampling.LANCZOS)
                
                pil_images.append(pil_image)
                valid_images.append((i, pil_image))
            
            if not valid_images:
                return [(None, 0.0)] * len(crops)
            
            # Batch process
            batch_images = [img for _, img in valid_images]
            pixel_values = self.__class__._processor(images=batch_images, return_tensors="pt").pixel_values
            
            if self.use_gpu:
                pixel_values = pixel_values.to(self.device)
            
            with torch.no_grad():
                generated_ids = self.__class__._model.generate(
                    pixel_values,
                    max_length=10,
                    num_beams=1,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=self.__class__._processor.tokenizer.pad_token_id
                )
            
            if self.use_gpu:
                generated_ids = generated_ids.cpu()
            
            generated_texts = self.__class__._processor.batch_decode(generated_ids, skip_special_tokens=True)
            
            # Close images
            for img in pil_images:
                if img is not None:
                    img.close()
            
            # Map results
            results = [(None, 0.0)] * len(crops)
            for (original_idx, _), text in zip(valid_images, generated_texts):
                digits = ''.join(c for c in text if c.isdigit())
                if digits and len(digits) <= 3:
                    results[original_idx] = (int(digits), 0.95 if len(digits) <= 2 else 0.85)
                else:
                    results[original_idx] = (None, 0.0)
            
            return results
            
        except Exception as e:
            print(f"Batch TrOCR error: {e}")
            return [(None, 0.0)] * len(crops)


class ConsensusManager:
    """Manages consensus between multiple OCR methods"""
    
    def __init__(self, match_threshold=0.5, debug=False):
        self.match_threshold = match_threshold
        self.debug = debug
        
        self.method_stats = {
            'template': {'chosen': 0, 'consensus': 0, 'solo_wins': 0, 'total_confidence': 0.0, 'attempts': 0},
            'tesseract': {'chosen': 0, 'consensus': 0, 'solo_wins': 0, 'total_confidence': 0.0, 'attempts': 0},
            'trocr': {'chosen': 0, 'consensus': 0, 'solo_wins': 0, 'total_confidence': 0.0, 'attempts': 0}
        }
        self.total_matches = 0
        self.consensus_matches = 0
    
    def apply_consensus(self, template_result, tesseract_result, trocr_result, crop_idx=None, context_label=""):
        """Apply consensus logic to three method results"""
        template_match, template_score = template_result if template_result else (None, 0.0)
        tesseract_match, tesseract_confidence = tesseract_result if tesseract_result else (None, 0.0)
        trocr_match, trocr_confidence = trocr_result if trocr_result else (None, 0.0)
        
        # Track statistics
        if template_match is not None:
            self.method_stats['template']['attempts'] += 1
            self.method_stats['template']['total_confidence'] += template_score
        if tesseract_match is not None:
            self.method_stats['tesseract']['attempts'] += 1
            self.method_stats['tesseract']['total_confidence'] += tesseract_confidence
        if trocr_match is not None:
            self.method_stats['trocr']['attempts'] += 1
            self.method_stats['trocr']['total_confidence'] += trocr_confidence
        
        # Collect valid results
        results = []
        if template_match is not None:
            results.append((template_match, template_score, 'Template', 'template'))
        if tesseract_match is not None:
            results.append((tesseract_match, tesseract_confidence, 'Tesseract', 'tesseract'))
        if trocr_match is not None:
            results.append((trocr_match, trocr_confidence, 'TrOCR', 'trocr'))
        
        if not results:
            return None, 0.0
        
        self.total_matches += 1
        
        # Consensus logic
        from collections import Counter
        numbers = [r[0] for r in results]
        number_counts = Counter(numbers)
        
        # Check for consensus (2+ methods agree)
        for number, count in number_counts.items():
            if count >= 2:
                agreeing_results = [r for r in results if r[0] == number]
                best_conf = max(r[1] for r in agreeing_results)
                methods = [r[2] for r in agreeing_results]
                method_keys = [r[3] for r in agreeing_results]
                
                self.consensus_matches += 1
                for method_key in method_keys:
                    self.method_stats[method_key]['consensus'] += 1
                    self.method_stats[method_key]['chosen'] += 1
                
                final_conf = min(best_conf + 0.15, 1.0)
                if self.debug:
                    print(f"    ✓ CONSENSUS [{context_label} #{crop_idx}]: {number} from {'+'.join(methods)}, confidence: {final_conf:.2f}")
                return number, final_conf
        
        # No consensus - use highest confidence
        best_result = max(results, key=lambda x: x[1])
        best_number, best_conf, best_method, best_method_key = best_result
        
        self.method_stats[best_method_key]['solo_wins'] += 1
        self.method_stats[best_method_key]['chosen'] += 1
        
        if self.debug:
            print(f"    → {best_method} wins [{context_label} #{crop_idx}]: {best_number} (conf: {best_conf:.2f})")
        return best_number, best_conf
    
    def get_statistics(self):
        """Return current statistics"""
        return {
            'method_stats': self.method_stats,
            'total_matches': self.total_matches,
            'consensus_matches': self.consensus_matches
        }

class NonogramOCR:
    """Main OCR class using object-oriented processors for TrOCR isolation"""
    
    def __init__(self, screen_image_path='screen.png', templates_dir='templates', debug=True):
        self.screen_image_path = screen_image_path
        self.templates_dir = templates_dir
        self.debug = debug
        self.debug_dirs = {'row': 'row', 'col': 'col', 'template': 'template'}
        
        # Configuration
        self.GRID_ROWS = 20
        self.GRID_COLS = 20
        
        # (x, y, w, h)
        self.ROI_ROW_CLUES = (0, 490, 190, 870) 
        self.ROI_COL_CLUES = (196, 160, 860, 325)
        
        # Project-specific tuning
        self.COL_WIDTH = 43
        self.COL_DIGIT_HEIGHT = 23
        self.COL_DIGIT_PADDING = 5
        self.ROW_MERGE_THRESHOLD = 8
        self.MATCH_THRESHOLD = 0.5
        
        # Ensure debug directories exist
        if self.debug:
            os.makedirs(self.debug_dirs['row'], exist_ok=True)
            os.makedirs(self.debug_dirs['col'], exist_ok=True)
        
        # GPU configuration
        self.device = GPU_DEVICE
        self.use_gpu = GPU_AVAILABLE
        if self.use_gpu:
            print(f"GPU acceleration enabled: {torch.cuda.get_device_name(0)}")
        else:
            print("Using CPU (GPU not available or PyTorch not installed)")
        
        self.opencv_gpu = self._check_opencv_gpu()
        
        # Initialize processors (OOP approach)
        self.template_processor = TemplateProcessor(
            templates_dir=self.templates_dir,
            grid_rows=self.GRID_ROWS,
            grid_cols=self.GRID_COLS,
            match_threshold=self.MATCH_THRESHOLD,
            opencv_gpu=self.opencv_gpu
        )
        
        self.tesseract_processor = TesseractProcessor()
        
        # TrOCR processor - SINGLE INSTANCE, SINGLE CONTEXT
        self.trocr_processor = TrOCRProcessor(
            device=self.device,
            use_gpu=self.use_gpu
        )
        
        # Consensus manager
        self.consensus_manager = ConsensusManager(
            match_threshold=self.MATCH_THRESHOLD,
            debug=self.debug
        )
    
    def _check_opencv_gpu(self):
        """Check if OpenCV GPU acceleration is available"""
        try:
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                print(f"OpenCV GPU acceleration available: {cv2.cuda.getCudaEnabledDeviceCount()} device(s)")
                return True
        except AttributeError:
            pass
        print("OpenCV GPU acceleration not available")
        return False

    def load_image(self):
        if not os.path.exists(self.screen_image_path):
            raise FileNotFoundError(f"Could not find {self.screen_image_path}")
        return cv2.imread(self.screen_image_path)

    def run(self):
        """Main execution method"""
        image = self.load_image()
        h, w = image.shape[:2]
        print(f"Image loaded: {w}x{h}")
        
        # Extract Regions
        rx, ry, rw, rh = self.ROI_ROW_CLUES
        cx, cy, cw, ch = self.ROI_COL_CLUES
        
        row_region = image[ry:ry+rh, rx:rx+rw]
        col_region = image[cy:cy+ch, cx:cx+cw]
        
        if self.debug:
            cv2.imwrite(os.path.join(self.debug_dirs['row'], 'row_region_debug.png'), row_region)
            cv2.imwrite(os.path.join(self.debug_dirs['col'], 'col_region_debug.png'), col_region)

        # Process
        print("\n=== PROCESSING CLUES ===")
        # Process sequentially
        row_clues = self.process_row_region(row_region)
        col_clues = self.process_col_region(col_region)
        
        # Display OCR method statistics
        self._display_method_statistics()
        
        return row_clues, col_clues

    def _display_method_statistics(self):
        """Display comprehensive statistics about OCR method performance"""
        stats = self.consensus_manager.get_statistics()
        method_stats = stats['method_stats']
        total_matches = stats['total_matches']
        consensus_matches = stats['consensus_matches']
        
        print("\n" + "="*60)
        print("OCR METHOD PERFORMANCE STATISTICS")
        print("="*60)
        
        if total_matches == 0:
            print("No matches were processed.")
            return
            
        print(f"Total successful matches: {total_matches}")
        print(f"Consensus matches (2+ methods agreed): {consensus_matches} ({consensus_matches/total_matches*100:.1f}%)")
        print(f"Solo winner matches: {total_matches - consensus_matches} ({(total_matches - consensus_matches)/total_matches*100:.1f}%)")
        
        print("\nPER METHOD BREAKDOWN:")
        print("-" * 60)
        
        method_names = {
            'template': 'Template Matching',
            'tesseract': 'Tesseract OCR', 
            'trocr': 'TrOCR (Transformer)'
        }
        
        for method_key, method_name in method_names.items():
            stats_data = method_stats[method_key]
            
            print(f"\n{method_name}:")
            print(f"  Attempts: {stats_data['attempts']}")
            
            if stats_data['attempts'] > 0:
                avg_conf = stats_data['total_confidence'] / stats_data['attempts']
                print(f"  Average confidence: {avg_conf:.3f}")
            else:
                print(f"  Average confidence: N/A (no attempts)")
                
            if total_matches > 0:
                chosen_pct = stats_data['chosen'] / total_matches * 100
                consensus_pct = stats_data['consensus'] / total_matches * 100 if consensus_matches > 0 else 0
                solo_pct = stats_data['solo_wins'] / total_matches * 100
                
                print(f"  Chosen as final result: {stats_data['chosen']}/{total_matches} ({chosen_pct:.1f}%)")
                print(f"  Part of consensus: {stats_data['consensus']} ({consensus_pct:.1f}%)")
                print(f"  Solo wins: {stats_data['solo_wins']} ({solo_pct:.1f}%)")
                
                if stats_data['attempts'] > 0:
                    success_rate = stats_data['chosen'] / stats_data['attempts'] * 100
                    print(f"  Success rate: {success_rate:.1f}% (chosen/attempts)")
                else:
                    print(f"  Success rate: N/A")
            else:
                print(f"  No matches to analyze")
        
        print("\n" + "="*60)

    # --- Processing logic ---

    def process_row_region(self, region_img):
        processed = self._preprocess(region_img)
        if self.debug:
            cv2.imwrite(os.path.join(self.debug_dirs['row'], 'processed.png'), processed)

        h = processed.shape[0]
        row_height = h // self.GRID_ROWS
        print(f"Processing {self.GRID_ROWS} rows with ~{row_height}px height")

        def process_single_row(i):
            y1 = i * row_height
            y2 = min(y1 + row_height - 1, h)
            
            if y1 >= h:
                return i, []
                
            row_crop = processed[y1:y2, :]
            
            # Filter empty or too small
            if row_crop.shape[0] < 3:
                return i, []
                
            # Upscale for better recognition
            row_crop_up = self._upscale(row_crop)
            
            # Segment numbers
            numbers = self._extract_numbers_from_row(row_crop_up, row_idx=i+1)
            print(f"Row {i+1:2d}: {numbers}")
            return i, numbers

        clues = [[] for _ in range(self.GRID_ROWS)]
        
        # Parallel processing with preserved order
        with ThreadPoolExecutor(max_workers=min(4, self.GRID_ROWS)) as executor:
            future_to_row = {executor.submit(process_single_row, i): i for i in range(self.GRID_ROWS)}
            
            for future in as_completed(future_to_row):
                try:
                    row_idx, result = future.result()
                    clues[row_idx] = result
                except Exception as e:
                    row_idx = future_to_row[future]
                    print(f"Error processing row {row_idx+1}: {e}")
                    clues[row_idx] = []
        return clues

    def process_col_region(self, region_img):
        processed = self._preprocess(region_img)
        if self.debug:
            cv2.imwrite(os.path.join(self.debug_dirs['col'], 'processed.png'), processed)
            
        w = processed.shape[1]
        
        def process_single_col(i):
            x1 = i * self.COL_WIDTH
            x2 = min(x1 + self.COL_WIDTH, w)
            
            if x1 >= w:
                return i, []
                
            col_crop = processed[:, x1:x2]
            if col_crop.shape[1] < 3:
                return i, []
            
            # Upscale for better recognition (same as rows)
            col_crop_up = self._upscale(col_crop)
            
            # Segment numbers vertically
            numbers = self._extract_numbers_from_col(col_crop_up, col_idx=i+1)
            print(f"Col {i+1:2d}: {numbers}")
            return i, numbers

        # Parallel processing with preserved order
        clues = [[] for _ in range(self.GRID_COLS)]
        
        with ThreadPoolExecutor(max_workers=min(4, self.GRID_COLS)) as executor:
            future_to_col = {executor.submit(process_single_col, i): i for i in range(self.GRID_COLS)}
            
            for future in as_completed(future_to_col):
                try:
                    col_idx, result = future.result()
                    clues[col_idx] = result
                except Exception as e:
                    col_idx = future_to_col[future]
                    print(f"Error processing col {col_idx+1}: {e}")
                    clues[col_idx] = []
            
        return clues
    
    # --- Segmentation logic ---

    def _extract_numbers_from_row(self, image, row_idx):
        """Finds horizontal runs of text (digits) in a row"""
        splits = self._find_horizontal_splits(image, min_gap=self.ROW_MERGE_THRESHOLD)
        if not splits:
            return []

        # Prepare crops for matching
        crops = []
        for s, e in splits:
            crop = image[:, s:e]
            crop = self._remove_white_strips(crop)
            crops.append(crop)
            
        return self._sequential_match(crops, f"row_{row_idx}", crop_type='row', x=row_idx)

    def _extract_numbers_from_col(self, image, col_idx):
        """Finds vertical runs of text in a column"""
        
        segments = self._y_split(image, col_idx=col_idx)

        return self._sequential_match(segments, f"col_{col_idx}", crop_type='col', x=col_idx)
    
    def _y_split(self, image, col_idx=None):
        """Find vertical segments of text"""
        inverted = 255 - image
        h_hist = np.sum(inverted, axis=1)
        has_text = h_hist > 0
        
        raw_segments = self._test_runs(has_text)
        if not raw_segments:
            return []
            
        # Merge close segments
        grouped = []
        if not raw_segments: return []
        
        curr_s, curr_e = raw_segments[0]
        for s, e in raw_segments[1:]:
            if s - curr_e < self.COL_DIGIT_PADDING:
                curr_e = e
            else:
                grouped.append((curr_s, curr_e))
                curr_s, curr_e = s, e
        grouped.append((curr_s, curr_e))
        
        # Extract crops
        crops = []
        if self.debug and col_idx:
            print(f"    Col {col_idx}: Found {len(grouped)} segments from {len(raw_segments)} raw segments")
            
        for i, (s, e) in enumerate(grouped):
            crop = image[s:e, :]
            original_height = e - s
            crop = self._remove_white_strips(crop)
            final_height = crop.shape[0] if crop.size > 0 else 0
            crops.append(crop)
        
        return crops

    def _find_horizontal_splits(self, image, min_gap=8):
        """Find horizontal segments of text"""
        inverted = 255 - image
        v_hist = np.sum(inverted, axis=0)
        has_text = v_hist > 0
        
        raw_segments = self._test_runs(has_text)
        if not raw_segments:
            return []
            
        # Merge close segments
        grouped = []
        if not raw_segments: return []
        
        curr_s, curr_e = raw_segments[0]
        for s, e in raw_segments[1:]:
            if s - curr_e < min_gap:
                curr_e = e
            else:
                grouped.append((curr_s, curr_e))
                curr_s, curr_e = s, e
        grouped.append((curr_s, curr_e))
        return grouped

    def _test_runs(self, bool_array):
        """Return list of (start, end) indices where bool_array is True"""
        transitions = np.diff(bool_array.astype(int))
        starts = np.where(transitions == 1)[0] + 1
        ends = np.where(transitions == -1)[0] + 1
        
        if bool_array[0]: starts = np.insert(starts, 0, 0)
        if bool_array[-1]: ends = np.append(ends, len(bool_array))
        
        return list(zip(starts, ends))

    # --- Matcher logic ---
    
    def _sequential_match(self, crops, context_label, crop_type=None, x=None):
        """Process crops using OOP processors with strict TrOCR isolation"""
        if not crops:
            return []
        
        if self.debug:
            print(f"    Processing {len(crops)} crops with OOP processors...")
        
        # Phase 1: Parallel Template + Tesseract processing
        parallel_results = self._process_parallel_safe(crops, context_label, crop_type, x)
        
        # Phase 2: Single-context TrOCR processing (NEVER in threads)
        trocr_results = self._process_trocr_isolated(crops)
        
        # Phase 3: Apply consensus
        final_numbers = []
        
        for i, (parallel_result, trocr_result) in enumerate(zip(parallel_results, trocr_results)):
            template_result, tesseract_result = parallel_result
            
            # Apply consensus using the manager
            final_result = self.consensus_manager.apply_consensus(
                template_result, tesseract_result, trocr_result,
                crop_idx=i, context_label=context_label
            )
            
            if final_result is not None and final_result[1] > self.MATCH_THRESHOLD:
                final_numbers.append(final_result[0])
                if self.debug:
                    print(f"    Final [{context_label} #{i}]: {final_result[0]} (conf: {final_result[1]:.2f})")
            elif self.debug:
                best_val = final_result[0] if final_result else "None"
                best_conf = final_result[1] if final_result else 0.0
                print(f"    Low confidence [{context_label} #{i}]: {best_val} (conf: {best_conf:.2f})")
        
        return final_numbers
    
    def _process_parallel_safe(self, crops, context_label, crop_type=None, x=None):
        """Parallel processing of Template + Tesseract (thread-safe)"""
        results = [None] * len(crops)
        
        def process_single_crop(i, crop):
            """Thread-safe processing of one crop"""
            try:
                if crop is None or crop.size == 0:
                    return i, ((None, 0.0), (None, 0.0))
                
                # Normalize crop for both processors
                crop_clean = self._normalize_for_matching(crop)
                if crop_clean.size == 0:
                    return i, ((None, 0.0), (None, 0.0))
                
                # Debug save
                if self.debug:
                    debug_dir = self.debug_dirs.get(crop_type[:3], '.')
                    idx_name = f"CLEAN_{crop_type}_{x}_{i}.png" if x is not None else f"CLEAN_{crop_type}_{i}.png"
                    cv2.imwrite(os.path.join(debug_dir, idx_name), crop_clean)
                
                # Process with both thread-safe processors
                template_result = self.template_processor.process(crop_clean)
                tesseract_result = self.tesseract_processor.process(crop_clean)
                
                return i, (template_result, tesseract_result)
                
            except Exception as e:
                print(f"    Error in parallel processing [{context_label} #{i}]: {e}")
                return i, ((None, 0.0), (None, 0.0))
        
        # Parallel execution
        with ThreadPoolExecutor(max_workers=min(4, len(crops))) as executor:
            future_to_idx = {executor.submit(process_single_crop, i, crop): i for i, crop in enumerate(crops)}
            
            for future in as_completed(future_to_idx):
                try:
                    crop_idx, result = future.result()
                    results[crop_idx] = result
                except Exception as e:
                    crop_idx = future_to_idx[future]
                    print(f"    Error in parallel worker [{context_label} #{crop_idx}]: {e}")
                    results[crop_idx] = ((None, 0.0), (None, 0.0))
        
        return results
    
    def _process_trocr_isolated(self, crops):
        """TrOCR processing in single context (NEVER threaded)"""
        if self.debug:
            print(f"    Processing TrOCR in single context for {len(crops)} crops...")
        
        # Use batch processing if multiple crops (more efficient)
        if len(crops) > 1:
            return self.trocr_processor.process_batch(crops)
        else:
            # Single crop processing
            return [self.trocr_processor.process_single(crop) for crop in crops]





    def _display_method_statistics(self):
        """Display comprehensive statistics about OCR method performance"""
        print("\n" + "="*60)
        print("OCR METHOD PERFORMANCE STATISTICS")
        print("="*60)
        
        # Get statistics from ConsensusManager
        stats_data = self.consensus_manager.get_statistics()
        method_stats = stats_data['method_stats']
        total_matches = stats_data['total_matches']
        consensus_matches = stats_data['consensus_matches']
        
        if total_matches == 0:
            print("No matches were processed.")
            return
            
        print(f"Total successful matches: {total_matches}")
        print(f"Consensus matches (2+ methods agreed): {consensus_matches} ({consensus_matches/total_matches*100:.1f}%)")
        print(f"Solo winner matches: {total_matches - consensus_matches} ({(total_matches - consensus_matches)/total_matches*100:.1f}%)")
        
        print("\nPER METHOD BREAKDOWN:")
        print("-" * 60)
        
        method_names = {
            'template': 'Template Matching',
            'tesseract': 'Tesseract OCR', 
            'trocr': 'TrOCR (Transformer)'
        }
        
        for method_key, method_name in method_names.items():
            stats = method_stats[method_key]
            
            print(f"\n{method_name}:")
            print(f"  Attempts: {stats['attempts']}")
            
            if stats['attempts'] > 0:
                avg_conf = stats['total_confidence'] / stats['attempts']
                print(f"  Average confidence: {avg_conf:.3f}")
            else:
                print(f"  Average confidence: N/A (no attempts)")
                
            if total_matches > 0:
                chosen_pct = stats['chosen'] / total_matches * 100
                consensus_pct = stats['consensus'] / total_matches * 100 if consensus_matches > 0 else 0
                solo_pct = stats['solo_wins'] / total_matches * 100
                
                print(f"  Chosen as final result: {stats['chosen']}/{total_matches} ({chosen_pct:.1f}%)")
                print(f"  Part of consensus: {stats['consensus']} ({consensus_pct:.1f}%)")
                print(f"  Solo wins: {stats['solo_wins']} ({solo_pct:.1f}%)")
                
                # Calculate success rate (chosen / attempts)
                if stats['attempts'] > 0:
                    success_rate = stats['chosen'] / stats['attempts'] * 100
                    print(f"  Success rate: {success_rate:.1f}% (chosen/attempts)")
                else:
                    print(f"  Success rate: N/A")
            else:
                print(f"  No matches to analyze")
        
        print("\nRECOMMENDATIONS:")
        print("-" * 60)
        
        # Analyze which methods might be redundant
        methods_by_success = [(k, v['chosen'], v['attempts']) for k, v in method_stats.items() if v['attempts'] > 0]
        methods_by_success.sort(key=lambda x: x[1], reverse=True)  # Sort by times chosen
        
        if len(methods_by_success) >= 2:
            best_method = methods_by_success[0]
            worst_method = methods_by_success[-1]
            
            if worst_method[1] == 0:  # Never chosen
                print(f"• {method_names[worst_method[0]]} was never chosen as final result")
                print(f"  Consider removing it to improve performance")
            elif worst_method[1] / total_matches < 0.1:  # Less than 10% chosen
                print(f"• {method_names[worst_method[0]]} was chosen only {worst_method[1]}/{total_matches} times ({worst_method[1]/total_matches*100:.1f}%)")
                print(f"  Consider removing it unless it provides unique value")
                
            print(f"• {method_names[best_method[0]]} performed best with {best_method[1]}/{total_matches} selections ({best_method[1]/total_matches*100:.1f}%)")
            
        if consensus_matches / total_matches > 0.8:  # High consensus
            print(f"• High consensus rate ({consensus_matches/total_matches*100:.1f}%) suggests methods are redundant")
            print(f"  You could potentially use fewer methods")
        elif consensus_matches / total_matches < 0.3:  # Low consensus
            print(f"• Low consensus rate ({consensus_matches/total_matches*100:.1f}%) suggests methods complement each other well")
            print(f"  Keep all methods for better coverage")
            
        print("\n" + "="*60)

    # --- Helpers ---

    def _preprocess(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(thresh) < 127:
            thresh = 255 - thresh
        
        # Close gaps
        kernel = np.ones((2,2), np.uint8)
        return cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    def _upscale(self, image, factor=None):
        if factor is None:
            factor = max(2, 20 // (image.shape[0] or 1))
        h, w = image.shape
        return cv2.resize(image, (w*factor, h*factor), interpolation=cv2.INTER_CUBIC)

    def _remove_white_strips(self, img):
        # Assumes 255 is background
        non_white = np.where(img < 250)
        if non_white[0].size == 0:
            return img
        y1, y2 = np.min(non_white[0]), np.max(non_white[0])
        x1, x2 = np.min(non_white[1]), np.max(non_white[1])
        pad = 2
        y1 = max(0, y1 - pad)
        y2 = min(img.shape[0], y2 + 1 + pad)
        x1 = max(0, x1 - pad)
        x2 = min(img.shape[1], x2 + 1 + pad)
        return img[y1:y2, x1:x2]
    
    def _normalize_for_matching(self, img):
        """Enhanced normalization for better template matching"""
        # Remove white strips
        img = self._remove_white_strips(img)
        if img.size == 0:
            return img
            
        # Apply morphological operations to clean up
        kernel = np.ones((2,2), np.uint8)
        img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
        img = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
        
        # Ensure binary
        _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
        
        # Standardize size if too small
        h, w = img.shape
        if h < 15 or w < 10:
            scale = max(15/h, 10/w)
            new_h, new_w = int(h * scale), int(w * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            
        return img
    

    

    


if __name__ == "__main__":
    try:
        # Default usage
        ocr = NonogramOCR(debug=True)
        ocr.run()
        print("Done. Results in 'extracted_clues.py' and 'parsed_clues.txt'")
    except Exception as e:
        traceback.print_exc()