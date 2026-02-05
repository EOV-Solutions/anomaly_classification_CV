import cv2
import numpy as np

def crop_image_512(image, polygon_points, crop_type='bbox'):
    """
    Crop image theo bounding box của polygon với kích thước 512x512
    """
    img_h, img_w = image.shape[:2]
    
    # Chuyển normalized coordinates về pixel coordinates
    pixel_points = []
    for point in polygon_points:
        x_pixel = point[0] * img_w
        y_pixel = point[1] * img_h
        pixel_points.append([x_pixel, y_pixel])
    
    # Tính bounding box từ pixel coordinates
    xs = [p[0] for p in pixel_points]
    ys = [p[1] for p in pixel_points]
    x_min, x_max = max(0, int(min(xs))), min(img_w, int(max(xs)))
    y_min, y_max = max(0, int(min(ys))), min(img_h, int(max(ys)))

    # Xác định vùng crop ban đầu (crop_x1, crop_x2, crop_y1, crop_y2)
    if x_max - x_min > 512 and y_max - y_min > 512:
        crop_x1, crop_x2 = x_min, x_max
        crop_y1, crop_y2 = y_min, y_max
    elif x_max - x_min > 512 and y_max - y_min <= 512:
        h_mid = (y_min + y_max) // 2
        crop_y1 = max(0, h_mid - 256)
        crop_y2 = min(img_h, h_mid + 256)
        crop_x1, crop_x2 = x_min, x_max
    elif x_max - x_min <= 512 and y_max - y_min > 512:
        w_mid = (x_min + x_max) // 2
        crop_x1 = max(0, w_mid - 256)   
        crop_x2 = min(img_w, w_mid + 256)
        crop_y1, crop_y2 = y_min, y_max
    else:
        cx = (x_min + x_max) // 2
        cy = (y_min + y_max) // 2
        crop_x1 = max(0, cx - 256)
        crop_y1 = max(0, cy - 256)
        crop_x2 = min(img_w, cx + 256)
        crop_y2 = min(img_h, cy + 256)

    # Crop và resize
    cropped = image[crop_y1:crop_y2, crop_x1:crop_x2]
    resized = cv2.resize(cropped, (512, 512), interpolation=cv2.INTER_LINEAR)

    # Tính scale giữa vùng crop gốc và ảnh đích 512x512
    scale_x = 512.0 / (crop_x2 - crop_x1)
    scale_y = 512.0 / (crop_y2 - crop_y1)
    
    # Chuyển polygon về tọa độ resized cho mask
    adjusted_points = []
    for x, y in pixel_points:
        adj_x = (x - crop_x1) * scale_x
        adj_y = (y - crop_y1) * scale_y
        # Giữ trong miền [0,511]
        adj_x = np.clip(adj_x, 0, 511)
        adj_y = np.clip(adj_y, 0, 511)
        adjusted_points.append([adj_x, adj_y])

    # Nếu cần mask segment hoặc bbox
    if crop_type == 'segment':
        # Tạo mask từ polygon đã scale
        mask = np.zeros((512, 512), dtype=np.uint8)
        scaled_poly = np.array([adjusted_points], dtype=np.int32)
        # Fill vùng object
        cv2.fillPoly(mask, scaled_poly, 255)
        # Áp mask lên ảnh resized
        masked = cv2.bitwise_and(resized, resized, mask=mask)
        resized = masked
    elif crop_type == 'bbox':
        # Tạo mask từ bounding box đã scale  
        mask = np.zeros((512, 512), dtype=np.uint8)
        bbox_points = [
            [x_min - 20, y_min - 20],
            [x_max + 20, y_min - 20],
            [x_max + 20, y_max + 20],
            [x_min - 20, y_max + 20]
        ]
        scaled_bbox = []
        for x, y in bbox_points:
            sx = (x - crop_x1) * scale_x
            sy = (y - crop_y1) * scale_y
            # Giữ trong miền [0,511]
            sx = np.clip(sx, 0, 511)
            sy = np.clip(sy, 0, 511)
            scaled_bbox.append([sx, sy])
        # Chuyển danh sách điểm thành numpy array 1xNx2 cho cv2.fillPoly
        scaled_bbox = np.array([scaled_bbox], dtype=np.int32)
        # Fill vùng object
        cv2.fillPoly(mask, scaled_bbox, 255)
        # Áp mask lên ảnh resized
        masked = cv2.bitwise_and(resized, resized, mask=mask)
        resized = masked

    return resized, adjusted_points