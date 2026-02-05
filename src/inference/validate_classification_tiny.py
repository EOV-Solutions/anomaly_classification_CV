#!/usr/bin/env python3
"""
Script to validate anomaly classification against YOLO segmentation labels
"""
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from inference.defect_classifer_tiny import validate_dataset_predictions, audit_yolo_with_tiny

if __name__ == '__main__':
    # Configuration
    IMAGES_DIR = 'output_ThaiNguyen/2025_06_23_11_13_IMG_0067/source_image'
    LABELS_DIR = 'output_ThaiNguyen/2025_06_23_11_13_IMG_0067/labels_output'

    # Run validation
    # stats = validate_dataset_predictions(
    #     images_dir=IMAGES_DIR,
    #     labels_dir=LABELS_DIR,
    #     show_mismatches=False,  # Set to False to skip cv2.imshow
    #     max_display=50         # Maximum number of mismatches to display
    # )

    stats = audit_yolo_with_tiny(
        images_dir=IMAGES_DIR,
        labels_dir=LABELS_DIR,
        output_dir='output_ThaiNguyen/2025_06_23_11_13_IMG_0067',
        conf_threshold=0.8
    )
    
    print("\nValidation completed!")