import os
import random
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# Thư mục ảnh gốc và mask
ORIG_DIR = "data_classification"
MASK_DIR = "data_classification_mask_png"

# Các tập dữ liệu
SUBSETS = ["train"]

# Số ảnh đại diện mỗi lớp
NUM_SAMPLE = 3

def get_classes(folder):
    """Lấy danh sách lớp trong thư mục con."""
    return sorted([d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))])

def sample_images(orig_subset_dir, mask_subset_dir, num_sample=3):
    classes = get_classes(orig_subset_dir)
    
    for cls in classes:
        orig_cls_dir = os.path.join(orig_subset_dir, cls)
        mask_cls_dir = os.path.join(mask_subset_dir, cls)
        
        orig_images = [f for f in os.listdir(orig_cls_dir) if f.lower().endswith(('.png','.jpg','.jpeg'))]
        mask_images = [f for f in os.listdir(mask_cls_dir) if f.lower().endswith('.png')]
        
        orig_basenames = {os.path.splitext(f)[0]: f for f in orig_images}
        mask_basenames = {os.path.splitext(f)[0]: f for f in mask_images}
        
        common_basenames = list(set(orig_basenames.keys()) & set(mask_basenames.keys()))
        if not common_basenames:
            print(f"No common images for class {cls}")
            continue
        
        sampled_basenames = random.sample(common_basenames, min(num_sample, len(common_basenames)))
        
        for base in sampled_basenames:
            orig_path = os.path.join(orig_cls_dir, orig_basenames[base])
            mask_path = os.path.join(mask_cls_dir, mask_basenames[base])
            
            orig_img = mpimg.imread(orig_path)
            mask_img = mpimg.imread(mask_path)
            
            if orig_img is None or mask_img is None:
                print(f"Failed to read {base}")
                continue
            
            # Hiển thị bằng matplotlib
            fig, axes = plt.subplots(1, 2, figsize=(10,5))
            axes[0].imshow(orig_img)
            axes[0].set_title(f"Original: {cls}/{orig_basenames[base]}")
            axes[0].axis('off')
            
            axes[1].imshow(mask_img)
            axes[1].set_title("Mask")
            axes[1].axis('off')
            
            plt.show()  # Chờ user đóng ảnh để sang ảnh tiếp theo

if __name__ == "__main__":
    for subset in SUBSETS:
        print(f"=== SUBSET: {subset} ===")
        orig_subset_dir = os.path.join(ORIG_DIR, subset)
        mask_subset_dir = os.path.join(MASK_DIR, subset)
        sample_images(orig_subset_dir, mask_subset_dir, NUM_SAMPLE)