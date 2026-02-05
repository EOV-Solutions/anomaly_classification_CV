# Road Surface Defect Classification
Repository này phục vụ cho bài toán phân loại khiếm khuyết mặt đường dựa trên ảnh, sử dụng hai mô hình Convnext_tiny và Swin-Transformer.

## 1. Cài đặt môi trường
- Bước 1: Cài đặt môi trường ảo (virtual environment)
```bash
conda create -n myenv python=3.10
```
- Bước 2: Activate môi trường vừa cài đặt:
```bash
conda activate cv_env
```
- Bước 3: Cài đặt các thư viện cần dùng: 
```bash
pip install -r requirements.txt
```

## 2. Chuẩn bị dữ liệu
Dữ liệu gồm 2 phần chính:
- Phần 1: Dữ liệu **object_data_11_25**: ảnh khiếm khuyết bao gồm 8 khiếm khuyết: ổ gà, nứt ngang, nứt mạng lưới, bong tróc, lún, nứt dọc, vũng nước đọng và bong tách lớp (chú ý: lớp **nắp cống** là lớp không phải khiếm khuyết nhưng có trong thư mục này). Thư mục này có hai thư mục con **image** chứa ảnh gốc kích thước 1920x1080 và **labels** chứa nhãn ở dạng YOLO .txt (id + polygon). Đầu tiên download và lưu thư mục **object_data_11_25** vào trong thư mục **data**, sau đó chạy lệnh sau để xử lý dữ liệu ảnh khiếm khuyết:
```bash
python src/data/create_data_classification_anomaly.py
```

- Phần 2: Dữ liệu **data_sorted**: ảnh không phải khiếm khuyết (dữ liệu background) bao gồm 3 lớp: nhầm với khiếm khuyết nhẹ, vật liệu rơi vải, còn lại. Vì dữ liệu lọc bằng tay chỉ chứa ảnh nên để lấy polygon vùng object thì cần phải chạy lại 2 mô hình YOLO đã huấn luyện là **yolo_02_22_11n_epoch250.pt** và **yolo_04_30_11n_rmMapillary_e170** (cần phải tải về và lưu vào project). Ảnh gốc thì được lưu ở hai thư mục **c_high_confidence** hoặc **train_high_confidence** download về và lưu vào thư mục **data**, sau đó chạy lệnh sau để xử lý dữ liệu ảnh không phải khiếm khuyết:
```bash
python src/data/create_data_classification_anomaly.py
```

### Chia dữ liệu huấn luyện 
- Với tiny, chạy:
```bash
python src/data/split_data_tiny.py
```
- Với swin, chạy:
```bash
python src/data/spliy_data_swin.py
```

## 3. Mô hình
- Mô hình ConvNeXt-Tiny được load trực tiếp từ các implementation chính thức đã được tối ưu thông qua thư viện **torchvision**.
- Mô hình Swin Transformer V2 được sử dụng dựa trên source code chính thức từ Microsoft:
👉 https://github.com/microsoft/Swin-Transformer
Trọng số pretrained sử dụng: Pretrained Swin-V2 Models ImageNet1K **swinv2_tiny_patch4_window8_256.pth**


## 3. Huấn luyện mô hình
- Đối với mô hình Convnext-Tiny để huấn luyện chạy:
```bash
python src/training/train_tiny.py
```

- Đối với mô hình Swin-Transformer để huấn luyện chạy:
```bash
python src/training/train_swin.py
```

## 4. Inference
Mô hình sau khi huấn luyện chuyển sang dạng onnx để inference, sử dụng:
```bash
python src/utils/export_swinv2_onnx.py
python src/utils/export_tiny_onnx.py
```

## 5. Cấu trúc project
```css
├── data/
│   ├── raw/                
│   ├── interim/            
│   └── processed/          
│
├── src/
│   ├── configs/            
│   ├── data/               
│   ├── evaluation/         
│   ├── inference/          
│   ├── models/             
│   ├── training/           
│   └── utils/              
│
├── README.md               # Tài liệu mô tả project
└── requirements.txt        # Danh sách thư viện cần cài đặt
```