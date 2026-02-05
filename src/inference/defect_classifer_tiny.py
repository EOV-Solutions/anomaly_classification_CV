#!/usr/bin/env python3
"""
Anomaly Classification using ONNX model (ConvNeXt Tiny)
Input: RGB image (3 channels) cropped from polygon, resized to 512x512
No PyTorch dependency - uses only ONNX Runtime and NumPy
"""
import os
import sys
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from glob import glob
import json
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.crop_image import crop_image_512

# Add project root to Python path for imports
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

CLASSES = [
    "00_Potholes",
    "01_Transverse Cracking",
    "02_Alligator Cracking",
    "03_Raveling",
    "04_Rutting",
    "05_Longitudinal Cracking",
    "06_Water Ponding",
    "07_Delamination",
    "08_Manhole",
    "09_Wrong Low Anomaly",
    "10_Falling Material",
    "11_Other",
]

try:
    import onnxruntime as ort
except ImportError:
    raise ImportError("Please install onnxruntime: pip install onnxruntime or pip install onnxruntime-gpu")

class AnomalyClassifier(object):
    """ONNX-based anomaly classifier using ConvNeXt Tiny with 3-channel RGB input"""
    
    __instance = None

    @staticmethod
    def getInstance():
        """Get singleton instance of AnomalyClassifier"""
        if AnomalyClassifier.__instance is None:
            AnomalyClassifier()
        return AnomalyClassifier.__instance
    
    def __init__(self):
        """Initialize singleton instance"""
        if AnomalyClassifier.__instance is not None:
            raise Exception("This class is a singleton! Use getInstance() instead.")
        else:
            self.load_model()
            AnomalyClassifier.__instance = self
            
    def load_model(self):
        """Load ONNX model for anomaly classification"""
        print("Loading AnomalyClassifier ONNX model...")
        
        # Model configuration
        self.target_size = (512, 512)  # ConvNeXt Tiny input size
        
        # Try multiple possible model paths
        possible_paths = [
            Path(__file__).parent / "convnext_tiny.onnx",
            Path(__file__).parent.parent / "models" / "anomaly" / "convnext_tiny.onnx",
            Path("convnext_tiny.onnx")
        ]
        
        model_path = None
        for path in possible_paths:
            if path.exists():
                model_path = path
                break
        
        if model_path is None:
            print("Warning: No model found. Tried:")
            for path in possible_paths:
                print(f"   - {path}")
            raise FileNotFoundError("ONNX model not found. Please check model path.")
        
        print(f"✓ Found model at: {model_path}")
        
        # Create ONNX Runtime session with GPU support if available
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        try:
            self.session = ort.InferenceSession(str(model_path), providers=providers)
        except Exception as e:
            print(f"GPU provider not available, using CPU: {e}")
            self.session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
        
        # Get model info
        self.input_names = [input.name for input in self.session.get_inputs()]
        self.output_names = [output.name for output in self.session.get_outputs()]
        
        # Get input shape
        input_shape = self.session.get_inputs()[0].shape
        print(f"Input shape: {input_shape}")
        
        print("ONNX model loaded successfully")
        print(f"Providers: {self.session.get_providers()}")
        print(f"Inputs: {self.input_names}")
        print(f"Outputs: {self.output_names}")
        
        # Class configurations - 11 anomaly classes
        self.anomaly_classes = CLASSES
        
        self.num_classes = len(self.anomaly_classes)
        
        # ImageNet normalization parameters
        self.mean = np.array([0.485, 0.456, 0.406]).reshape(1, 1, 3).astype(np.float32)
        self.std = np.array([0.229, 0.224, 0.225]).reshape(1, 1, 3).astype(np.float32)
        
        print(f"✓ AnomalyClassifier loaded successfully with {self.num_classes} classes")
    
    def preprocess_image(self, image_rgb, target_size=(512, 512)):
        """
        Preprocess RGB image for model input
        
        Args:
            image_rgb: RGB image as numpy array (HWC format)
            target_size: Target size (height, width), default (512, 512)
            
        Returns:
            Preprocessed tensor as numpy array (NCHW format, float32)
        """
        # Resize using PIL for better quality
        image_pil = Image.fromarray(image_rgb)
        image_pil = image_pil.resize((target_size[1], target_size[0]), Image.BILINEAR)
        
        # Convert to numpy and normalize to [0, 1]
        image_np = np.array(image_pil).astype(np.float32) / 255.0
        
        # Normalize with ImageNet stats
        image_np = (image_np - self.mean) / self.std
        
        # Convert to CHW format (HWC -> CHW)
        image_tensor = np.transpose(image_np, (2, 0, 1))
        
        # Add batch dimension (CHW -> NCHW)
        image_tensor = np.expand_dims(image_tensor, axis=0)
        
        return image_tensor.astype(np.float32)
    
    # 
    
    def crop_and_resize(self, image, polygon_points):
        """
        Crop image using polygon bounding box and resize to target size
        """
        img_h, img_w = image.shape[:2]

        cropped_image, adjusted_points = crop_image_512(image, polygon_points, crop_type='bbox')

        # Resize from 512x512 to 224x224
        resized_image = cv2.resize(cropped_image, self.target_size, interpolation=cv2.INTER_LINEAR)

        return cropped_image, resized_image

    def softmax(self, logits):
        """
        Compute softmax probabilities from logits
        
        Args:
            logits: Model output logits (numpy array)
            
        Returns:
            Probability distribution (numpy array)
        """
        # Numerical stability: subtract max
        exp_logits = np.exp(logits - np.max(logits))
        return exp_logits / np.sum(exp_logits)
    
    def predict(self, image, polygon_points):
        """
        Predict anomaly class using ONNX model
        
        Args:
            image: Input image (BGR format from cv2.imread or RGB numpy array)
            polygon_points: Polygon coordinates (normalized 0-1 or absolute pixels)
        
        Returns:
            Dictionary with:
                - predicted_class: Class index (0-10)
                - predicted_class_name: Class name string
                - confidence: Confidence score
                - probabilities: Dict of class names to probabilities
        """
        try:
            # Handle different image input formats
            if isinstance(image, str):
                image = cv2.imread(image)
                if image is None:
                    print(f"Warning: Could not load image from {image}")
                    return self._default_result()
            
            if image is None:
                print("Warning: Image is None")
                return self._default_result()
            
            # Convert BGR to RGB if image has 3 channels
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            
            # Crop and resize image
            cropped_image, resized_image = self.crop_and_resize(image_rgb, polygon_points)
                
            # Preprocess image
            input_tensor = self.preprocess_image(cropped_image, self.target_size)
            
            # Prepare ONNX inputs
            onnx_inputs = {self.input_names[0]: input_tensor}
            
            # Run inference
            onnx_outputs = self.session.run(self.output_names, onnx_inputs)
            logits = onnx_outputs[0][0]  # Remove batch dimension
            
            # Apply softmax
            probabilities = self.softmax(logits)
            
            # Get prediction from model output
            model_predicted_class = int(np.argmax(probabilities))
            confidence = float(probabilities[model_predicted_class])
            
            # Remap probabilities to actual classes
            remapped_probabilities = {}
            for model_class_id, prob in enumerate(probabilities):
                if 0 <= model_class_id < self.num_classes:
                    remapped_probabilities[self.anomaly_classes[model_class_id]] = float(prob)

            return {
                'predicted_class': model_predicted_class,
                'predicted_class_name': self.anomaly_classes[model_predicted_class],
                'confidence': confidence,
                'probabilities': remapped_probabilities
            }
            
        except Exception as e:
            print(f"Error in anomaly prediction: {e}")
            import traceback
            traceback.print_exc()
            return self._default_result()
    
    def _default_result(self):
        """Return default result when prediction fails"""
        return {
            'predicted_class': 0,
            'predicted_class_name': self.anomaly_classes[0],
            'confidence': 0.0,
            'probabilities': {
                cls: 0.0 for cls in self.anomaly_classes
            }
        }
    
    def get_class_name(self, class_id):
        """
        Get class name from class ID
        
        Args:
            class_id: Class index (0-10)
            
        Returns:
            Class name string
        """
        if 0 <= class_id < self.num_classes:
            return self.anomaly_classes[class_id]
        return "Unknown"
    
    def get_class_id(self, class_name):
        """
        Get class ID from class name
        
        Args:
            class_name: Class name string
            
        Returns:
            Class index (0-10) or -1 if not found
        """
        for i, name in enumerate(self.anomaly_classes):
            if name == class_name or name.lower() == class_name.lower():
                return i
        return -1


def validate_dataset_predictions(images_dir, labels_dir, show_mismatches=False, max_display=50):
    """
    Validate predictions against YOLO segmentation labels
    
    Args:
        images_dir: Path to images directory
        labels_dir: Path to labels directory
        show_mismatches: Whether to display mismatched predictions with cv2.imshow
        max_display: Maximum number of mismatches to display
    
    Returns:
        Dictionary with validation statistics
    """
    from glob import glob
    
    print("Starting dataset validation...")
    classifier = AnomalyClassifier.getInstance()
    
    # Get all label files
    label_files = glob(os.path.join(labels_dir, "*.txt"))
    print(f"Found {len(label_files)} label files")
    
    stats = {
        'total': 0,
        'correct': 0,
        'incorrect': 0,
        'class_stats': {},
        'confusion_matrix': {}
    }
    
    mismatches = []
    
    for label_file in label_files:
        # Get corresponding image file
        base_name = os.path.basename(label_file).replace('.txt', '')
        image_file = os.path.join(images_dir, base_name + '.jpg')
        
        if not os.path.exists(image_file):
            print(f"Image not found: {image_file}")
            continue
        
        # Read label file (YOLO segmentation format)
        with open(label_file, 'r') as f:
            lines = f.readlines()
        
        # Load image
        image = cv2.imread(image_file)
        if image is None:
            print(f"Cannot read image: {image_file}")
            continue
        
        img_h, img_w = image.shape[:2]
        
        # Process each annotation in the label file
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            
            # Parse YOLO format: class_id x1 y1 x2 y2 ... xn yn
            true_class_id = int(parts[0])
            polygon_coords = list(map(float, parts[1:]))
            
            # Convert to list of [x, y] pairs
            polygon_points = [[polygon_coords[i], polygon_coords[i+1]] 
                            for i in range(0, len(polygon_coords), 2)]
            
            # Predict
            result = classifier.predict(image, polygon_points)
            pred_class_id = result['predicted_class']
            pred_class_name = result['predicted_class_name']
            confidence = result['confidence']
            
            # Update statistics
            stats['total'] += 1
            
            if pred_class_id == true_class_id:
                stats['correct'] += 1
            else:
                stats['incorrect'] += 1
                mismatches.append({
                    'image_file': image_file,
                    'image': image.copy(),
                    'polygon': polygon_points,
                    'true_class': true_class_id,
                    'true_class_name': classifier.get_class_name(true_class_id),
                    'pred_class': pred_class_id,
                    'pred_class_name': pred_class_name,
                    'confidence': confidence
                })
            
            # Update class statistics
            true_class_name = classifier.get_class_name(true_class_id)
            if true_class_name not in stats['class_stats']:
                stats['class_stats'][true_class_name] = {'correct': 0, 'total': 0}
            
            stats['class_stats'][true_class_name]['total'] += 1
            if pred_class_id == true_class_id:
                stats['class_stats'][true_class_name]['correct'] += 1
            
            # Update confusion matrix
            if true_class_name not in stats['confusion_matrix']:
                stats['confusion_matrix'][true_class_name] = {}
            if pred_class_name not in stats['confusion_matrix'][true_class_name]:
                stats['confusion_matrix'][true_class_name][pred_class_name] = 0
            stats['confusion_matrix'][true_class_name][pred_class_name] += 1
    
    # Print statistics
    print("\n" + "="*80)
    print("VALIDATION RESULTS")
    print("="*80)
    print(f"Total samples: {stats['total']}")
    print(f"Correct predictions: {stats['correct']} ({stats['correct']/stats['total']*100:.2f}%)")
    print(f"Incorrect predictions: {stats['incorrect']} ({stats['incorrect']/stats['total']*100:.2f}%)")
    print(f"\nAccuracy: {stats['correct']/stats['total']*100:.2f}%")
    
    print("\n" + "-"*80)
    print("PER-CLASS ACCURACY")
    print("-"*80)
    for class_name, class_stat in sorted(stats['class_stats'].items()):
        accuracy = class_stat['correct'] / class_stat['total'] * 100
        print(f"{class_name:20s}: {class_stat['correct']:4d}/{class_stat['total']:4d} ({accuracy:6.2f}%)")
    
    # Display mismatches
    if show_mismatches and mismatches:
        print(f"\n🔍 Displaying {min(len(mismatches), max_display)} mismatches...")
        
        for idx, mismatch in enumerate(mismatches[:max_display]):
            image_vis = mismatch['image'].copy()
            polygon = mismatch['polygon']
            
            # Convert normalized polygon to pixel coordinates
            img_h, img_w = image_vis.shape[:2]
            polygon_px = np.array([[int(x * img_w), int(y * img_h)] for x, y in polygon], dtype=np.int32)
            
            # Draw polygon
            cv2.polylines(image_vis, [polygon_px], isClosed=True, color=(0, 255, 0), thickness=2)
            
            # Add text
            text_true = f"True: {mismatch['true_class_name']}"
            text_pred = f"Pred: {mismatch['pred_class_name']} ({mismatch['confidence']:.2f})"
            
            cv2.putText(image_vis, text_true, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (0, 255, 0), 2)
            cv2.putText(image_vis, text_pred, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (0, 0, 255), 2)
            
            # Show image
            window_name = f"Mismatch {idx+1}/{len(mismatches)} - {os.path.basename(mismatch['image_file'])}"
            cv2.imshow(window_name, image_vis)
            
            print(f"\n[{idx+1}/{len(mismatches)}] {os.path.basename(mismatch['image_file'])}")
            print(f"  True: {mismatch['true_class_name']} (ID: {mismatch['true_class']})")
            print(f"  Pred: {mismatch['pred_class_name']} (ID: {mismatch['pred_class']}) - Confidence: {mismatch['confidence']:.4f}")
            
            # Wait for key press
            key = cv2.waitKey(0)
            cv2.destroyWindow(window_name)
            
            # Press 'q' to quit early
            if key == ord('q'):
                print("\nStopped by user")
                break
    
    return stats

def draw_polygon_with_labels(image, polygon_points, yolo_cls, tiny_cls, confidence,color):
    img = image.copy()

    h, w = img.shape[:2]
    pts = []
    for x, y in polygon_points:
        pts.append([int(x * w), int(y * h)])

    pts = np.array(pts, np.int32).reshape((-1, 1, 2))

    cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)

    label = f"YOLO: {yolo_cls} | TINY: {tiny_cls} ({confidence:.2f})"
    cv2.putText(img,label,(10, 30),cv2.FONT_HERSHEY_SIMPLEX,0.8,color,2,cv2.LINE_AA)

    return img

def audit_yolo_with_tiny(images_dir, labels_dir, output_dir="audit_output", conf_threshold=0.8):
    """
    Use TINY classifier to audit & clean YOLO output labels

    - Fix wrong defect labels
    - Remove non-defect instances

    Args:
        images_dir: folder chứa ảnh
        labels_dir: folder chứa YOLO segmentation labels (.txt)
        conf_threshold: confidence threshold để quyết định sửa / xóa

    Returns:
        stats dict
    """

    print("Auditing YOLO outputs with TINY classifier...")

    classifier = AnomalyClassifier.getInstance()

    fixed_dir = os.path.join(output_dir, "fixed_tiny")
    removed_dir = os.path.join(output_dir, "removed_tiny")
    os.makedirs(fixed_dir, exist_ok=True)
    os.makedirs(removed_dir, exist_ok=True)

    # ===== JSON records =====
    json_records = []

    label_files = glob(os.path.join(labels_dir, "*.txt"))
    print(f"Found {len(label_files)} label files")

    stats = {
        "total_instances": 0,
        "kept": 0,
        "fixed": 0,
        "removed": 0,
        "low_confidence_skipped": 0,
        "fixed_details": {},
    }

    for label_file in tqdm(label_files, desc="Auditing labels (Tiny)"):
        base_name = os.path.basename(label_file).replace(".txt", "")
        image_path = os.path.join(images_dir, base_name + ".jpg")

        if not os.path.exists(image_path):
            continue

        image = cv2.imread(image_path)
        if image is None:
            continue

        with open(label_file, "r") as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            if len(parts) < 3:
                continue

            yolo_class = int(parts[0])
            polygon_coords = list(map(float, parts[1:]))

            polygon_points = [
                [polygon_coords[i], polygon_coords[i + 1]]
                for i in range(0, len(polygon_coords), 2)
            ]

            stats["total_instances"] += 1

            # ===== Tiny prediction =====
            result = classifier.predict(image, polygon_points)
            pred_class = result["predicted_class"]
            confidence = float(result["confidence"])

            # ===== Decision =====
            action = "keep"
            final_class_id = yolo_class

            if confidence < conf_threshold:
                action = "skip_low_conf"
                final_class_id = None
                stats["low_confidence_skipped"] += 1

            elif pred_class >= 8:
                action = "remove"
                final_class_id = None
                stats["removed"] += 1

                vis = draw_polygon_with_labels(
                    image,
                    polygon_points,
                    yolo_class,
                    pred_class,
                    confidence,
                    color=(0, 0, 255)
                )

                cv2.imwrite(
                    os.path.join(
                        removed_dir,
                        f"{base_name}.jpg"
                    ),
                    vis
                )

            elif pred_class != yolo_class:
                action = "fix"
                final_class_id = pred_class
                stats["fixed"] += 1
                stats["fixed_details"].setdefault(yolo_class, {})
                stats["fixed_details"][yolo_class].setdefault(pred_class, 0)
                stats["fixed_details"][yolo_class][pred_class] += 1

                vis = draw_polygon_with_labels(
                    image,
                    polygon_points,
                    yolo_class,
                    pred_class,
                    confidence,
                    color=(255, 0, 0)
                )

                cv2.imwrite(
                    os.path.join(
                        fixed_dir,
                        f"{base_name}.jpg"
                    ),
                    vis
                )

            else:
                stats["kept"] += 1

            # ===== JSON record =====
            record = {
                "image_path": image_path,
                "image_name": base_name + ".jpg",

                "yolo": {
                    "class_id": yolo_class,
                    "polygon": polygon_points
                },

                "model": {
                    "name": "tiny",
                    "pred_class_id": pred_class,
                    "confidence": confidence,
                    "confidence_margin": confidence - conf_threshold
                },

                "decision": {
                    "action": action,
                    "final_class_id": final_class_id
                },

                "meta": {
                    "conf_threshold": conf_threshold,
                    "timestamp": datetime.now().isoformat()
                }
            }

            json_records.append(record)

    # ===== Save JSON =====
    json_path = os.path.join(output_dir, "audit_tiny_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_records, f, indent=2)

    print(f"\nSaved Tiny audit results to: {json_path}")

    # ================= SUMMARY =================
    print("\n" + "=" * 80)
    print("YOLO LABEL AUDIT SUMMARY (USING TINY)")
    print("=" * 80)

    total = stats["total_instances"]
    kept = stats["kept"]
    fixed = stats["fixed"]
    removed = stats["removed"]
    skipped = stats["low_confidence_skipped"]

    def pct(x):
        return 0.0 if total == 0 else (x / total * 100)

    print(f"Total instances processed : {total}")

    print(
        f"Kept (unchanged)          : {kept:6d} "
        f"({pct(kept):6.2f}%)"
    )
    print(
        f"Fixed labels (0–7)        : {fixed:6d} "
        f"({pct(fixed):6.2f}%)"
    )
    print(
        f"Removed (8–11)            : {removed:6d} "
        f"({pct(removed):6.2f}%)"
    )
    print(
        f"Skipped (low confidence)  : {skipped:6d} "
        f"({pct(skipped):6.2f}%)"
    )

    print("\n" + "-" * 80)
    print("LABEL FIX DETAILS (YOLO → TINY)")
    print("-" * 80)

    for old_cls, mapping in stats["fixed_details"].items():
        for new_cls, count in mapping.items():
            print(
                f"Class {old_cls:2d} → {new_cls:2d} : "
                f"{count:4d} ({count / fixed * 100:6.2f}%)"
                if fixed > 0 else
                f"Class {old_cls:2d} → {new_cls:2d} : {count:4d}"
            )
    return stats

if __name__ == '__main__':
    # Test the classifier
    try:
        classifier = AnomalyClassifier.getInstance()
        
        # Test with a sample image and polygon
        test_image_path = '/mnt/toshiba/data/road/data_train/data_11_25/data_11_25/train/images/88_task_461_job_20241128_093140_EF_frame_840_id-000177.jpg'  # Replace with actual test image path
        test_polygon = [[0.431969, 0.781824], [0.434885, 0.760278], [0.438703, 0.741926], [0.446557, 0.731944], [0.447677, 0.723565], [0.452167, 0.713991], [0.460250, 0.711194], [0.467208, 0.706407], [0.472146, 0.697231], [0.481349, 0.697630], [0.485167, 0.699620], [0.494370, 0.703611], [0.498854, 0.706806], [0.513000, 0.713593], [0.524448, 0.716787], [0.533198, 0.720778], [0.543974, 0.718778], [0.551828, 0.717981], [0.557193, 0.708528], [0.562849, 0.716667], [0.571469, 0.733426], [0.582516, 0.722407], [0.595443, 0.732944], [0.597599, 0.736296], [0.612682, 0.732944], [0.619417, 0.731509], [0.619417, 0.731509], [0.625344, 0.732944], [0.632615, 0.748750], [0.635844, 0.763593], [0.637464, 0.767898], [0.642578, 0.782269], [0.648505, 0.806685], [0.644734, 0.815306], [0.639078, 0.818185], [0.629922, 0.818185], [0.617531, 0.821056], [0.605677, 0.820574], [0.595714, 0.816269], [0.590057, 0.801417], [0.584667, 0.791361], [0.583859, 0.790889], [0.579281, 0.790889], [0.569854, 0.798546], [0.560964, 0.809565], [0.556656, 0.816741], [0.541031, 0.815306], [0.466958, 0.815306], [0.440563, 0.809083]]
        # Check if test image exists
        if os.path.exists(test_image_path):
            result = classifier.predict(
                image=test_image_path,
                polygon_points=test_polygon
            )
            
            print("\nAnomaly Classification Test:")
            print(f"Predict class: {result['predicted_class']} ({result['predicted_class_name']})")
            print(f"Predicted Class: {result['predicted_class_name']}")
            print(f"Confidence: {result['confidence']:.4f}")
            print(f"Top 3 Classes:")
            
            # Sort by probability
            sorted_probs = sorted(result['probabilities'].items(), key=lambda x: x[1], reverse=True)
            for i, (cls, prob) in enumerate(sorted_probs[:3]):
                print(f"   {i+1}. {cls}: {prob:.4f}")
            
            print("Test completed successfully!")
        else:
            print(f"Test image not found: {test_image_path}")
            print("Testing model loading only...")
            
            # Create a dummy image for testing
            dummy_image = np.random.randint(0, 255, (640, 480, 3), dtype=np.uint8)
            result = classifier.predict(
                image=dummy_image,
                polygon_points=test_polygon
            )
            
            print(f"Dummy prediction: {result['predicted_class_name']}")
            print("Model loading test completed!")
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()