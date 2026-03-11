from PIL import Image, ImageTk
import numpy as np
import matplotlib
# Sử dụng backend không cần GUI để tránh lỗi khi chạy trong môi trường không có display
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Optional, Tuple, Callable
import os
from scipy import ndimage
import cv2
from openai import OpenAI
import base64
import io
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import platform
import threading
import json
import sqlite3

def detect_and_crop_paper(image_path, output_path=None, show_result=False):
    """
    Nhận diện và crop trang sách từ ảnh - sử dụng phân tích vùng sáng và Canny edges
    
    Args:
        image_path: Đường dẫn đến file ảnh
        output_path: Đường dẫn để lưu ảnh đã crop (None nếu không lưu)
        show_result: Hiển thị kết quả nếu True
    
    Returns:
        cropped_image: Ảnh đã được crop (PIL Image)
        bbox: Tọa độ bounding box (x, y, w, h)
    """
    # Đọc ảnh
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Không thể đọc ảnh từ {image_path}")
    
    original = img.copy()
    height, width = img.shape[:2]
    
    # Chuyển sang grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Áp dụng Gaussian blur để giảm noise
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    
    # Sử dụng Otsu threshold để tự động tìm ngưỡng tốt nhất
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Kiểm tra xem vùng trung tâm (trang sách) có sáng hơn không
    center_region = thresh[height//3:2*height//3, width//3:2*width//3]
    if np.mean(center_region) < 127:
        thresh = cv2.bitwise_not(thresh)
    
    # Tìm các điểm sáng (trang sách) - tìm bounding box của vùng sáng lớn nhất
    # Sử dụng connected components để tìm các vùng riêng biệt
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    
    # Tìm vùng có diện tích lớn nhất (bỏ qua background - label 0)
    max_area = 0
    best_label = 0
    
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area > max_area:
            max_area = area
            best_label = label
    
    if best_label == 0 or max_area < height * width * 0.1:
        print("Khong tim thay vung trang sach, su dung toan bo anh")
        cropped = original
        bbox = (0, 0, width, height)
        mask = thresh
    else:
        # Tạo mask cho vùng trang sách
        mask = (labels == best_label).astype(np.uint8) * 255
        
        # Tìm bounding box của vùng này
        coords = np.column_stack(np.where(mask > 0))
        if len(coords) == 0:
            cropped = original
            bbox = (0, 0, width, height)
        else:
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)
            
            # Thêm padding
            padding = 15
            x = max(0, x_min - padding)
            y = max(0, y_min - padding)
            w = min(width - x, x_max - x_min + 2 * padding)
            h = min(height - y, y_max - y_min + 2 * padding)
            
            # Crop ảnh
            cropped = original[y:y+h, x:x+w]
            bbox = (x, y, w, h)
    
    # Hiển thị kết quả
    if show_result:
        try:
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            
            # Ảnh gốc với bounding box
            img_with_box = original.copy()
            cv2.rectangle(img_with_box, (bbox[0], bbox[1]), 
                         (bbox[0] + bbox[2], bbox[1] + bbox[3]), 
                         (0, 255, 0), 3)
            axes[0].imshow(cv2.cvtColor(img_with_box, cv2.COLOR_BGR2RGB))
            axes[0].set_title('Ảnh gốc với bounding box')
            axes[0].axis('off')
            
            # Mask vùng trang sách
            axes[1].imshow(mask, cmap='gray')
            axes[1].set_title('Mask vùng trang sách')
            axes[1].axis('off')
            
            # Ảnh đã crop
            axes[2].imshow(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
            axes[2].set_title('Trang sách đã crop')
            axes[2].axis('off')
            
            plt.tight_layout()
            
            # Lưu hình ảnh
            if output_path:
                root, ext = os.path.splitext(output_path)
                comparison_path = f"{root}_comparison.png"
                plt.savefig(comparison_path, dpi=120, bbox_inches='tight')
                print(f"Da luu hinh so sanh crop vao: {comparison_path}")
            
            # Thử hiển thị nếu có GUI
            if matplotlib.get_backend() != 'Agg':
                try:
                    plt.show()
                except Exception:
                    pass
            else:
                plt.close()  # Đóng figure để giải phóng memory
        except Exception as e:
            print(f"[!] Khong the hien thi ket qua crop: {e}")
    
    # Lưu ảnh nếu có output_path
    if output_path:
        cv2.imwrite(output_path, cropped)
        print(f"Da luu anh da crop vao: {output_path}")
    
    # Chuyển sang PIL Image
    cropped_pil = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
    
    return cropped_pil, bbox


def resize_with_aspect_ratio(image, max_size=1536):
    """
    Resize ảnh giữ nguyên tỷ lệ khung hình sao cho tất cả các cạnh <= max_size.
    
    Args:
        image: PIL Image hoặc numpy array
        max_size: Kích thước tối đa cho mỗi cạnh (mặc định 1536)
    
    Returns:
        resized_image: PIL Image đã được resize
    """
    if isinstance(image, np.ndarray):
        # Nếu là numpy array, chuyển sang PIL Image
        if len(image.shape) == 3 and image.shape[2] == 3:
            # BGR to RGB nếu cần
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            image = Image.fromarray(image)
    
    width, height = image.size
    
    # Tính tỷ lệ resize
    if width <= max_size and height <= max_size:
        # Ảnh đã nhỏ hơn max_size, không cần resize
        return image
    
    # Tính scale factor để đảm bảo cả width và height <= max_size
    scale = min(max_size / width, max_size / height)
    
    new_width = int(width * scale)
    new_height = int(height * scale)
    
    # Resize với LANCZOS để giữ chất lượng
    resized = image.resize((new_width, new_height), Image.LANCZOS)
    
    return resized

def sharpen_image(
    image: Image.Image,
    strength: float = 0.5,
    radius: float = 1.0,
    threshold: int = 3
) -> Image.Image:
    """
    Làm nét ảnh văn bản sử dụng Laplacian Sharpening để tăng độ nét khi zoom.
    Laplacian operator tốt cho edge detection và làm nét các chi tiết nhỏ.
    
    Args:
        image: PIL Image cần làm nét
        strength: Độ mạnh của việc làm nét (0.1-2.0, mặc định 0.5)
        radius: Không dùng trong Laplacian (giữ lại để tương thích)
        threshold: Ngưỡng để áp dụng làm nét (0-10, mặc định 3)
    
    Returns:
        PIL Image đã được làm nét
    """
    # Đảm bảo ảnh ở mode RGB
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Chuyển sang numpy array
    img_array = np.array(image, dtype=np.float32)
    
    # Chuyển sang OpenCV format (BGR)
    img_cv = cv2.cvtColor(img_array.astype(np.uint8), cv2.COLOR_RGB2BGR)
    
    # Áp dụng Laplacian operator cho từng channel
    # Laplacian phát hiện edges (gradient bậc 2)
    result_channels = []
    for channel in range(3):  # B, G, R
        channel_data = img_cv[:, :, channel].astype(np.float64)
        
        # Tính Laplacian (ksize=3 cho kernel 3x3)
        laplacian = cv2.Laplacian(channel_data, cv2.CV_64F, ksize=3)
        
        # Laplacian có giá trị dương ở vùng tối và âm ở vùng sáng
        # Để làm nét: trừ Laplacian từ ảnh gốc (hoặc cộng tùy vào dấu)
        # Công thức: sharpened = original - strength * laplacian
        sharpened = channel_data - strength * laplacian
        
        result_channels.append(sharpened)
    
    # Kết hợp các channels
    result = np.stack(result_channels, axis=2)
    
    # Áp dụng threshold để chỉ làm nét ở các vùng có edge mạnh
    # Chuyển sang grayscale để tính độ mạnh của edge
    gray_original = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    laplacian_gray = cv2.Laplacian(gray_original.astype(np.float64), cv2.CV_64F, ksize=3)
    edge_strength = np.abs(laplacian_gray)
    
    # Normalize edge strength về 0-255
    if edge_strength.max() > 0:
        edge_strength = (edge_strength / edge_strength.max() * 255).astype(np.float32)
    
    # Tạo mask cho các vùng có edge mạnh hơn threshold
    mask = (edge_strength > threshold).astype(np.float32)
    mask_3d = np.stack([mask, mask, mask], axis=2)
    
    # Kết hợp: giữ nguyên ở vùng không có edge, làm nét ở vùng có edge
    result = img_cv.astype(np.float32) * (1 - mask_3d) + result.astype(np.float32) * mask_3d
    
    # Đảm bảo giá trị trong khoảng 0-255
    result = np.clip(result, 0, 255).astype(np.uint8)
    
    # Chuyển lại sang RGB và PIL Image
    result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    return Image.fromarray(result_rgb)

def boost_gray_to_black(
    input_path: str,
    output_path: Optional[str] = None,
    threshold: int = 128,
    strength: float = 2.0,
) -> str:
    """
    Tăng cường các vùng màu xám đen thành màu đen thuần.
    
    - Phân tích các pixel xám đen (dưới ngưỡng threshold)
    - Đẩy mạnh các pixel này về màu đen (0) dựa trên strength
    - Giữ nguyên các vùng sáng (nền giấy)
    
    Args:
        input_path: Đường dẫn file ảnh đầu vào
        output_path: Đường dẫn file ảnh đầu ra (None = tự động tạo tên)
        threshold: Ngưỡng để xác định vùng xám đen (0-255, mặc định 128)
        strength: Độ mạnh của việc đẩy về đen (1.0-5.0, mặc định 2.0)
    """
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Không tìm thấy file ảnh: {input_path}")

    # Tạo tên file output mặc định
    if output_path is None:
        root, ext = os.path.splitext(input_path)
        output_path = f"{root}_black_boosted{ext or '.png'}"

    # Mở ảnh và chuyển sang RGB nếu cần
    img = Image.open(input_path)
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Chuyển sang numpy array để xử lý
    img_array = np.array(img, dtype=np.float32)

    # Chuyển sang grayscale để tính toán
    # Công thức: 0.299*R + 0.587*G + 0.114*B
    gray = (
        0.299 * img_array[:, :, 0]
        + 0.587 * img_array[:, :, 1]
        + 0.114 * img_array[:, :, 2]
    )

    # Tạo mask cho các vùng xám đen (dưới threshold)
    dark_mask = gray < threshold

    # Tạo mask cho các vùng sáng (nền giấy) - giữ nguyên
    light_mask = gray >= threshold

    # Tạo ảnh output
    result = img_array.copy()

    # Xử lý các vùng xám đen: đẩy về đen dựa trên độ tối
    # Pixel càng tối thì càng đẩy mạnh về đen
    for channel in range(3):  # R, G, B
        channel_data = result[:, :, channel]
        
        # Với các pixel xám đen: giảm giá trị dựa trên độ tối và strength
        dark_pixels = channel_data[dark_mask]
        gray_values = gray[dark_mask]
        
        # Tính hệ số giảm: pixel càng tối (giá trị gray nhỏ) thì giảm càng nhiều
        # Normalize gray_values về 0-1 (0 = đen nhất, 1 = sáng nhất trong vùng tối)
        normalized_gray = gray_values / threshold
        
        # Đẩy về đen: pixel tối hơn sẽ giảm nhiều hơn
        # Công thức: new_value = old_value * (normalized_gray ^ strength)
        # Khi strength > 1, các pixel tối sẽ bị đẩy mạnh về 0
        reduction_factor = np.power(normalized_gray, strength)
        dark_pixels_new = dark_pixels * reduction_factor
        
        # Đảm bảo giá trị không âm
        dark_pixels_new = np.clip(dark_pixels_new, 0, 255)
        
        # Cập nhật lại vào ảnh
        channel_data[dark_mask] = dark_pixels_new
        result[:, :, channel] = channel_data

    # Chuyển lại sang PIL Image và lưu
    result_img = Image.fromarray(result.astype(np.uint8))
    result_img.save(output_path, quality=95)
    
    return output_path, result_img

def upscale_and_enhance_text_image(
    input_path: str, output_path: Optional[str] = None, scale: int = 4
):
    """
    Upscale ảnh chữ viết tay (Hán / Nôm / cổ văn) theo hướng stroke-aware:
    - KHÔNG bịa nét
    - KHÔNG xoá khuyên / móc
    - Chỉ nối và tăng cường nét mực đã tồn tại
    """

    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Không tìm thấy file ảnh: {input_path}")

    if output_path is None:
        root, ext = os.path.splitext(input_path)
        output_path = f"{root}_x{scale}_enhanced{ext or '.png'}"

    # === 1️⃣ Load ảnh gốc (giữ nguyên màu) ===
    img = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Không thể đọc ảnh")

    h, w = img.shape[:2]

    # === 2️⃣ Upscale bằng Lanczos (bắt buộc) ===
    img_up = cv2.resize(
        img,
        (w * scale, h * scale),
        interpolation=cv2.INTER_LANCZOS4
    )

    # === 3️⃣ Chuyển grayscale để phân tích nét bút ===
    gray = cv2.cvtColor(img_up, cv2.COLOR_BGR2GRAY)

    # === 4️⃣ Phát hiện biên nét (stroke edges) ===
    edges = cv2.Canny(gray, threshold1=50, threshold2=150)

    # === 5️⃣ Nối nét đứt RẤT NHẸ (không phình chữ) ===
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    # === 6️⃣ Tạo mask vùng nét mực ===
    mask = cv2.GaussianBlur(edges, (3, 3), 0)
    mask = cv2.normalize(mask.astype(np.float32), None, 0.0, 1.0, cv2.NORM_MINMAX)

    # === 7️⃣ Tăng cường nét bút có kiểm soát ===
    enhanced = img_up.astype(np.float32)

    # chỉ tăng rất nhẹ → tránh bịa nét
    strength = 18.0  # có thể chỉnh 12–25 tuỳ ảnh
    for c in range(3):
        enhanced[:, :, c] += mask * strength

    enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)

    # === 8️⃣ Lưu ảnh ===
    cv2.imwrite(output_path, enhanced)

    # trả về giống hàm cũ của bạn
    return output_path, Image.fromarray(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB))


def detect_edges_and_fill_strokes(
    input_path: str,
    output_path: Optional[str] = None,
    edge_threshold: int = 50,
    fill_strength: float = 0.8,
) -> tuple:
    """
    Nhận diện các góc cạnh của chữ và fill đầy nét bằng cách đẩy các giá trị về 0.
    
    - Sử dụng Sobel edge detection để tìm các cạnh của chữ
    - Ở các vùng cạnh và xung quanh, đẩy giá trị pixel về 0 (màu đen) để fill nét
    - Giữ nguyên các vùng nền sáng
    
    Args:
        input_path: Đường dẫn file ảnh đầu vào
        output_path: Đường dẫn file ảnh đầu ra (None = tự động tạo tên)
        edge_threshold: Ngưỡng để xác định cạnh (0-255, mặc định 50)
        fill_strength: Độ mạnh của việc fill nét (0.0-1.0, mặc định 0.8)
    """
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Không tìm thấy file ảnh: {input_path}")

    # Tạo tên file output mặc định
    if output_path is None:
        root, ext = os.path.splitext(input_path)
        output_path = f"{root}_edges_filled{ext or '.png'}"

    # Mở ảnh và chuyển sang RGB nếu cần
    img = Image.open(input_path)
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Chuyển sang numpy array để xử lý
    img_array = np.array(img, dtype=np.float32)

    # Chuyển sang grayscale để detect edges
    gray = (
        0.299 * img_array[:, :, 0]
        + 0.587 * img_array[:, :, 1]
        + 0.114 * img_array[:, :, 2]
    )

    # Tính gradient bằng Sobel operator
    sobel_x = ndimage.sobel(gray, axis=1)
    sobel_y = ndimage.sobel(gray, axis=0)
    
    # Tính độ lớn gradient (edge strength)
    edge_magnitude = np.hypot(sobel_x, sobel_y)
    
    # Normalize về 0-255
    edge_magnitude = (edge_magnitude / edge_magnitude.max() * 255) if edge_magnitude.max() > 0 else edge_magnitude
    
    # Tạo mask cho các vùng có cạnh (edge) và các vùng tối (chữ)
    edge_mask = edge_magnitude > edge_threshold
    dark_mask = gray < 180  # Vùng tối (chữ)
    
    # Kết hợp: vùng có edge VÀ vùng tối (để chỉ fill nét chữ, không fill nền)
    stroke_mask = edge_mask & dark_mask
    
    # Mở rộng mask một chút để fill các nét liền nhau
    # Dilation để làm dày nét
    kernel_size = 3
    dilated_mask = ndimage.binary_dilation(stroke_mask, structure=np.ones((kernel_size, kernel_size)))
    
    # Tạo ảnh output
    result = img_array.copy()

    # Fill nét: đẩy giá trị về 0 ở các vùng cạnh và vùng tối
    for channel in range(3):  # R, G, B
        channel_data = result[:, :, channel].copy()
        
        # Ở các vùng có cạnh: đẩy về 0 với độ mạnh fill_strength
        pixels_to_fill = channel_data[dilated_mask]
        
        # Đẩy về 0: new_value = old_value * (1 - fill_strength)
        # Khi fill_strength = 1.0 → new_value = 0 (đen hoàn toàn)
        # Khi fill_strength = 0.8 → new_value = old_value * 0.2
        filled_pixels = pixels_to_fill * (1 - fill_strength)
        
        # Đảm bảo giá trị trong khoảng 0-255
        filled_pixels = np.clip(filled_pixels, 0, 255)
        
        # Cập nhật lại vào ảnh
        channel_data[dilated_mask] = filled_pixels
        result[:, :, channel] = channel_data

    # Chuyển lại sang PIL Image và lưu
    result_img = Image.fromarray(result.astype(np.uint8))
    result_img.save(output_path, quality=95)
    
    return output_path, result_img

def extract_text_multistage_pipeline(
    input_path: str,
    output_path: Optional[str] = None,
    stages: Optional[list] = None
) -> tuple:
    """
    Pipeline xử lý nhiều giai đoạn để tách chữ từ giấy cũ bị ố màu.
    Thay thế cho bước enhance với AI.
    
    Args:
        input_path: Đường dẫn ảnh đầu vào
        output_path: Đường dẫn ảnh đầu ra (None = tự động tạo tên)
        stages: Danh sách các giai đoạn xử lý (None = dùng mặc định)
    
    Returns:
        output_path, processed_image (PIL Image)
    """
    if output_path is None:
        root, ext = os.path.splitext(input_path)
        output_path = f"{root}_multistage{ext or '.png'}"
    
    if stages is None:
        stages = [
            ("color_correction", {}),
            ("denoise", {}),
            ("contrast_enhance", {}),
            ("morphological", {}),
            ("post_process", {})
        ]
    
    # Đọc ảnh
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError(f"Không thể đọc ảnh: {input_path}")
    
    current = img.copy()
    
    for stage_name, params in stages:
        if stage_name == "color_correction":
            # Loại bỏ màu ố bằng LAB và làm nền trắng
            lab = cv2.cvtColor(current, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            # CLAHE để cân bằng độ sáng
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            
            # Loại bỏ màu đỏ/nâu: đưa a và b về trung tính (128)
            # a: xanh-đỏ (128 = trung tính), giảm đỏ
            a = cv2.addWeighted(a, 0.3, np.ones_like(a) * 128, 0.7, 0)
            # b: vàng-xanh (128 = trung tính), giảm vàng/nâu
            b = cv2.addWeighted(b, 0.2, np.ones_like(b) * 128, 0.8, 0)
            
            lab_enhanced = cv2.merge([l, a, b])
            current = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
            
            # Làm nền trắng: tìm vùng sáng nhất và normalize
            gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
            # Tìm giá trị sáng nhất (nền giấy)
            max_brightness = np.percentile(gray, 95)  # Top 5% sáng nhất
            
            # Normalize để nền trắng (255)
            if max_brightness > 0:
                scale_factor = 255.0 / max_brightness
                # Áp dụng cho từng kênh màu
                for c in range(3):
                    current[:, :, c] = np.clip(current[:, :, c].astype(np.float32) * scale_factor, 0, 255).astype(np.uint8)
            
        elif stage_name == "denoise":
            # Khử noise - giữ nguyên màu
            current = cv2.fastNlMeansDenoisingColored(
                current, None, 
                h=params.get("h", 10),
                hColor=params.get("hColor", 10),
                templateWindowSize=7, 
                searchWindowSize=21
            )
            
        elif stage_name == "contrast_enhance":
            # Tăng cường tương phản cho từng kênh màu
            for c in range(3):
                current[:, :, c] = cv2.convertScaleAbs(
                    current[:, :, c],
                    alpha=params.get("alpha", 1.3),
                    beta=params.get("beta", 5)
                )
                
        elif stage_name == "morphological":
            # Morphological operations để tăng cường nét chữ
            gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (params.get("kernel_size", 3), params.get("kernel_size", 3))
            )
            tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
            blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
            enhanced_gray = cv2.add(gray, tophat)
            enhanced_gray = cv2.subtract(enhanced_gray, blackhat)
            
            # Áp dụng lại vào ảnh màu
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced_gray = clahe.apply(enhanced_gray)
            
            # Tăng cường các kênh màu dựa trên grayscale đã enhance
            for c in range(3):
                ratio = enhanced_gray.astype(np.float32) / (gray.astype(np.float32) + 1e-6)
                current[:, :, c] = np.clip(current[:, :, c].astype(np.float32) * ratio, 0, 255).astype(np.uint8)
            
        elif stage_name == "post_process":
            # Làm mịn nhẹ để giảm noise nhưng giữ nét chữ
            current = cv2.bilateralFilter(current, 9, 75, 75)
            
            # Đảm bảo nền trắng: các pixel sáng > 200 thì đẩy về 255
            gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
            bright_mask = gray > 200
            for c in range(3):
                current[:, :, c][bright_mask] = 255
    
    # Đảm bảo ảnh là BGR (3 channels)
    if len(current.shape) == 2:
        current = cv2.cvtColor(current, cv2.COLOR_GRAY2BGR)
    
    # Lưu ảnh
    cv2.imwrite(output_path, current)
    result_img = Image.fromarray(cv2.cvtColor(current, cv2.COLOR_BGR2RGB))
    
    return output_path, result_img

def enhance_with_gemini(
    input_path: str,
    output_path: Optional[str] = None,
    api_key: Optional[str] = None,
    model: str = "enterprise/gemini-3.1-image-1k",
    prompt_override: Optional[str] = None,
) -> tuple:
    """
    Sử dụng Gemini (qua OpenAI-compatible API tại vertex-key.com) để tăng cường ảnh chữ Hán cổ.

    Args:
        input_path: Đường dẫn file ảnh đầu vào
        output_path: Đường dẫn file ảnh đầu ra (None = dùng "imagehan24_enhanced.png")
        api_key: API key cho vertex-key.com (None = dùng key mặc định)
        model: Tên model (mặc định: "enterprise/gemini-3.1-image-1k")

    Returns:
        Tuple (output_path, result_img) với result_img là PIL Image
    """
    if api_key is None:
        # Load .env manually if available
        if os.path.exists(".env"):
            with open(".env", "r") as f:
                for line in f:
                    if "=" in line and not line.strip().startswith("#"):
                        k, v = line.strip().split("=", 1)
                        os.environ[k.strip()] = v.strip()
        api_key = os.environ.get("GEMINI_API_KEY")
        
    if not api_key:
        raise ValueError("API key không được thiết lập. Vui lòng đặt GEMINI_API_KEY trong file .env hoặc biến môi trường.")

    client = OpenAI(
        api_key=api_key,
        base_url="https://vertex-key.com/api/v1"
    )

    # Load the image and convert to base64
    input_image = Image.open(input_path)
    buffered = io.BytesIO()
    input_image.save(buffered, format="PNG")
    img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

    # Prompt to enhance the image: prioritize stroke reconnection with clear criteria
    base_prompt = (
        "GOAL: Restore page structure (borders + vertical/horizontal separators), reconnect ink strokes, "
        "and clean the paper background while preserving all characters.\n\n"

        "PRIORITY 1 - PAGE STRUCTURE: BORDERS + SEPARATORS (MANDATORY):\n"
        "- Identify the page outer border/frame and all straight vertical/horizontal separators (column lines).\n"
        "- Make these lines continuous and uniformly dark by filling gaps and extending across missing segments.\n"
        "- For borders/separators ONLY, you MAY bridge long gaps even if one endpoint is weak/missing, "
        "as long as the intended line is clearly straight/geometric, axis-aligned (vertical/horizontal), "
        "and consistent with nearby fragments.\n"
        "- Keep lines perfectly straight, aligned, and with consistent thickness; do not bend or warp them.\n"
        "- Do NOT create new separators; only restore ones that already exist as fragments.\n\n"

        "PRIORITY 2 - CHARACTER STROKES: RECONNECTION (MANDATORY):\n"
        "- Reconnect faint/broken/discontinuous ink strokes inside EXISTING characters ONLY when BOTH endpoints "
        "or visible fragments exist.\n"
        "- Bridge gaps following local stroke direction; keep original stroke width and curvature.\n"
        "- Never invent missing character strokes. If no clear endpoints/fragments, leave unchanged.\n"
        "- Preserve ALL closed loops (small circles/rings/enclosures) and hooks; do not remove or open them.\n\n"

        "PRIORITY 3 - BACKGROUND CLEANING AND REFRESH:\n"
        "- Remove stains, dirt, dust spots, smudges, and background noise from the paper.\n"
        "- Smooth and clean the paper background so it appears fresh and visually uniform.\n"
        "- Reduce yellowing, dark patches, and discoloration while keeping a natural paper look.\n"
        "- Preserve subtle paper texture but eliminate distracting artifacts and stains.\n"
        "- Ensure background cleaning NEVER affects ink strokes or page structure.\n\n"

        "PRIORITY 4 - UNIFORM INK DARKENING:\n"
        "- Darken ONLY existing ink + the minimal bridge pixels you added so strokes become smoothly continuous "
        "and uniformly dark.\n"
        "- Do NOT shift positions, reshape strokes, or modify character structure.\n\n"

        "ABSOLUTE RULES:\n"
        "- Never modify, add, remove, or infer characters.\n"
        "- Do NOT erase faint ink or treat it as noise.\n"
        "- Background cleaning must strictly exclude all ink strokes and page structure lines.\n"
    )
    if prompt_override:
        prompt = prompt_override + "\n\n---\n" + base_prompt
    else:
        prompt = base_prompt

    # Send the image and prompt via OpenAI-compatible API
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{img_base64}"
                        }
                    }
                ]
            }
        ],
        max_tokens=4096,
    )

    # Set default output path if not specified
    if output_path is None:
        output_path = "imagehan24_enhanced.png"

    # Extract image from response
    result_img = None
    import re
    import urllib.request

    def _try_download_url(url, save_path):
        """Download anh tu URL va tra ve PIL Image, hoac None neu loi."""
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as resp:
                img_bytes = resp.read()
            img = Image.open(io.BytesIO(img_bytes))
            img.save(save_path)
            print(f"Anh da duoc xu ly va luu vao {save_path}")
            return img
        except Exception as e:
            print(f"[!] Khong the tai anh tu URL {url}: {e}")
            return None

    if response.choices and len(response.choices) > 0:
        choice = response.choices[0]
        if hasattr(choice.message, 'content') and choice.message.content:
            content = choice.message.content

            if isinstance(content, str):
                print(content)
                # Tim URL anh dang markdown: ![...](url)
                md_img_urls = re.findall(r'!\[.*?\]\((https?://[^\s\)]+)\)', content)
                # Hoac URL anh truc tiep
                plain_urls = re.findall(r'(?<!\()https?://\S+\.(?:png|jpg|jpeg|webp|gif)(?:\?[^\s\)]*)?', content)
                all_urls = md_img_urls + [u for u in plain_urls if u not in md_img_urls]
                for url in all_urls:
                    result_img = _try_download_url(url, output_path)
                    if result_img:
                        break

            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "text":
                            txt = part["text"]
                            print(txt)
                            md_img_urls = re.findall(r'!\[.*?\]\((https?://[^\s\)]+)\)', txt)
                            plain_urls = re.findall(r'(?<!\()https?://\S+\.(?:png|jpg|jpeg|webp|gif)(?:\?[^\s\)]*)?', txt)
                            for url in md_img_urls + [u for u in plain_urls if u not in md_img_urls]:
                                result_img = _try_download_url(url, output_path)
                                if result_img:
                                    break
                        elif part.get("type") == "image_url":
                            img_data = part["image_url"]["url"]
                            if img_data.startswith("data:"):
                                b64_data = img_data.split(",", 1)[1]
                                img_bytes = base64.b64decode(b64_data)
                                result_img = Image.open(io.BytesIO(img_bytes))
                                result_img.save(output_path)
                                print(f"Anh da duoc xu ly va luu vao {output_path}")
                            elif img_data.startswith("http"):
                                result_img = _try_download_url(img_data, output_path)
                    if result_img:
                        break

    # Fallback: kiem tra truong data (images API style)
    if result_img is None and hasattr(response, 'data') and response.data:
        for item in response.data:
            if hasattr(item, 'b64_json') and item.b64_json:
                img_bytes = base64.b64decode(item.b64_json)
                result_img = Image.open(io.BytesIO(img_bytes))
                result_img.save(output_path)
                print(f"Anh da duoc xu ly va luu vao {output_path}")
                break
            elif hasattr(item, 'url') and item.url:
                result_img = _try_download_url(item.url, output_path)
                if result_img:
                    break

    if result_img is None:
        raise ValueError("Không nhận được ảnh từ Gemini API (qua vertex-key.com)")

    return output_path, result_img

def combined_confidence_fusion(
    input_path: str,
    api_key: str = "vai-9sZ94gfXTPAFYr9GTZuoXuyAyPWNEE8ORM0Cj1YoHBLGABGW",
    model: str = "enterprise/gemini-3.1-image-1k",
    status_callback: Optional[Callable[[str], None]] = None,
    edge_threshold: int = 60,
    fill_strength: float = 0.2,
    boost_threshold: int = 160,
    boost_strength: float = 1.0,
    sharpen_strength: float = 0.5,
    should_stop_callback: Optional[Callable[[], bool]] = None,
    custom_enhance_prompt: Optional[str] = None,
) -> Tuple[Optional[Image.Image], Optional[Image.Image], Optional[str], Optional[str], Optional[Image.Image], Optional[str], list]:
    """
    Kết hợp dựa trên độ tin cậy của từng phương pháp (theo extract_text_confidence_fusion từ test.ipynb)
    
    Args:
        input_path: Đường dẫn đến ảnh gốc
        api_key: API key cho Google Gemini (không dùng)
        model: Model Gemini để sử dụng (không dùng)
        status_callback: Callback để cập nhật trạng thái
        edge_threshold: Ngưỡng edge detection (không dùng)
        fill_strength: Độ mạnh fill strokes (không dùng)
        boost_threshold: Ngưỡng boost gray to black (không dùng)
        boost_strength: Độ mạnh boost (không dùng)
        sharpen_strength: Độ mạnh sharpen (không dùng)
        should_stop_callback: Callback để kiểm tra có nên dừng không
        custom_enhance_prompt: Prompt tùy chỉnh cho Gemini (không dùng)
    
    Returns:
        Tuple (original_img, processed_img, processed_path, gemini_path, boosted_img, boosted_path, temp_files)
    """
    temp_files = []
    try:
        if status_callback:
            status_callback("Dang xu ly voi Confidence Fusion...")
        print("[*] Dang xu ly: Combined Confidence Fusion...")
        
        if should_stop_callback and should_stop_callback():
            return None, None, None, None, None, None, temp_files
        
        # Đọc ảnh gốc
        original = Image.open(input_path)
        img = cv2.imread(input_path)
        if img is None:
            raise ValueError(f"Không thể đọc ảnh: {input_path}")
        
        # Chuyển sang grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Áp dụng CLAHE để chuẩn hóa
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        
        if status_callback:
            status_callback("Dang tinh confidence cho cac phuong phap...")
        
        # Tính confidence map cho mỗi phương pháp
        # Confidence = độ tương phản cục bộ
        
        # Adaptive
        adaptive = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, blockSize=11, C=2
        )
        adaptive_confidence = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Otsu
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        otsu_confidence = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Morphological
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        morph_gray = cv2.add(gray, tophat)
        morph_gray = cv2.subtract(morph_gray, blackhat)
        _, morphological = cv2.threshold(morph_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        morph_confidence = cv2.Laplacian(morph_gray, cv2.CV_64F).var()
        
        # Normalize confidence
        confidences = np.array([adaptive_confidence, otsu_confidence, morph_confidence])
        confidences = confidences / (confidences.sum() + 1e-6)
        
        if status_callback:
            status_callback("Dang ket hop ket qua voi confidence fusion...")
        
        # Weighted combination
        final = (
            adaptive.astype(np.float32) * confidences[0] +
            otsu.astype(np.float32) * confidences[1] +
            morphological.astype(np.float32) * confidences[2]
        )
        final = (final > 127).astype(np.uint8) * 255
        final = cv2.bitwise_not(final)
        
        # Làm sạch
        kernel_clean = np.ones((2, 2), np.uint8)
        final = cv2.morphologyEx(final, cv2.MORPH_OPEN, kernel_clean)
        
        # Chuyển sang RGB để tương thích với PIL
        final_rgb = cv2.cvtColor(final, cv2.COLOR_GRAY2RGB)
        
        # Lưu ảnh đã xử lý
        root, ext = os.path.splitext(input_path)
        fused_path = f"{root}_combined_confidence_fusion{ext or '.png'}"
        fused_img = Image.fromarray(final_rgb)
        fused_img.save(fused_path, quality=95)
        temp_files.append(fused_path)
        print(f"[+] Da luu anh: {fused_path}")
        
        return original, fused_img, fused_path, None, None, None, temp_files
        
    except Exception as e:
        print(f"[-] Loi khi xu ly combined confidence fusion: {e}")
        print("[DEBUG] combined_confidence_fusion: CO LOI - Khong the hoan thanh fusion")
        import traceback
        traceback.print_exc()
        return None, None, None, None, None, None, temp_files

def combined_ensemble_voting_majority(
    input_path: str,
    api_key: str = "vai-9sZ94gfXTPAFYr9GTZuoXuyAyPWNEE8ORM0Cj1YoHBLGABGW",
    model: str = "enterprise/gemini-3.1-image-1k",
    status_callback: Optional[Callable[[str], None]] = None,
    edge_threshold: int = 60,
    fill_strength: float = 0.2,
    boost_threshold: int = 160,
    boost_strength: float = 1.0,
    sharpen_strength: float = 0.5,
    should_stop_callback: Optional[Callable[[], bool]] = None,
    custom_enhance_prompt: Optional[str] = None,
) -> Tuple[Optional[Image.Image], Optional[Image.Image], Optional[str], Optional[str], Optional[Image.Image], Optional[str], list]:
    """
    Kết hợp nhiều phương pháp bằng cách voting majority (theo extract_text_ensemble_voting từ test.ipynb)
    
    Hàm này KHÔNG sử dụng AI (Gemini), chỉ dùng các phương pháp xử lý ảnh truyền thống:
    - Adaptive Threshold
    - Otsu Threshold  
    - Sauvola Threshold (nếu có skimage)
    - Morphological Enhancement + Otsu
    
    Voting majority: Lấy pixel được >= 50% phương pháp đồng ý là chữ.
    
    Args:
        input_path: Đường dẫn đến ảnh gốc
        api_key: API key (không dùng, giữ để tương thích interface)
        model: Model (không dùng, giữ để tương thích interface)
        status_callback: Callback để cập nhật trạng thái
        edge_threshold: Không dùng (giữ để tương thích interface)
        fill_strength: Không dùng (giữ để tương thích interface)
        boost_threshold: Không dùng (giữ để tương thích interface)
        boost_strength: Không dùng (giữ để tương thích interface)
        sharpen_strength: Không dùng (giữ để tương thích interface)
        should_stop_callback: Callback để kiểm tra có nên dừng không
        custom_enhance_prompt: Không dùng (giữ để tương thích interface)
    
    Returns:
        Tuple (original_img, processed_img, processed_path, gemini_path, boosted_img, boosted_path, temp_files)
        Note: gemini_path, boosted_img, boosted_path luôn là None vì không dùng AI
    """
    temp_files = []
    try:
        if status_callback:
            status_callback("Dang xu ly voi Ensemble Voting (Majority)...")
        print("[*] Dang xu ly: Combined Ensemble Voting (Majority)...")
        
        if should_stop_callback and should_stop_callback():
            return None, None, None, None, None, None, temp_files
        
        # Đọc ảnh gốc
        original = Image.open(input_path)
        img = cv2.imread(input_path)
        if img is None:
            raise ValueError(f"Không thể đọc ảnh: {input_path}")
        
        if status_callback:
            status_callback("Dang tinh toan voi cac phuong phap...")
        
        # Xử lý với các phương pháp khác nhau (theo test.ipynb)
        results = []
        methods = ["adaptive", "otsu", "sauvola", "morphological"]
        
        for method_name in methods:
            try:
                if method_name == "adaptive":
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    gray = clahe.apply(gray)
                    binary = cv2.adaptiveThreshold(
                        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                        cv2.THRESH_BINARY_INV, blockSize=11, C=2
                    )
                    results.append(binary)
                    
                elif method_name == "otsu":
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    gray = clahe.apply(gray)
                    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                    results.append(binary)
                    
                elif method_name == "sauvola":
                    try:
                        from skimage.filters import threshold_sauvola
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                        gray = clahe.apply(gray)
                        threshold = threshold_sauvola(gray, window_size=25, k=0.2)
                        binary = ((gray > threshold).astype(np.uint8) * 255)
                        results.append(binary)
                    except ImportError:
                        pass  # Bỏ qua nếu không có skimage
                    
                elif method_name == "morphological":
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
                    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
                    enhanced = cv2.add(gray, tophat)
                    enhanced = cv2.subtract(enhanced, blackhat)
                    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                    enhanced = clahe.apply(enhanced)
                    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                    results.append(binary)
                    
            except Exception as e:
                print(f"[!] Loi khi xu ly phuong phap {method_name}: {e}")
                continue
        
        if len(results) == 0:
            raise ValueError("Không có phương pháp nào thành công")
        
        if status_callback:
            status_callback("Dang ket hop ket qua voi majority voting...")
        
        # Voting majority: Đếm số phương pháp đồng ý mỗi pixel là chữ
        votes = np.zeros_like(results[0], dtype=np.float32)
        for r in results:
            votes += (r > 127).astype(np.float32)
        
        # Lấy pixel được >= 50% phương pháp đồng ý
        threshold_votes = len(results) / 2.0
        final = (votes >= threshold_votes).astype(np.uint8) * 255
        
        # Đảo ngược (chữ đen trên nền trắng)
        final = cv2.bitwise_not(final)
        
        # Làm sạch
        kernel_clean = np.ones((2, 2), np.uint8)
        final = cv2.morphologyEx(final, cv2.MORPH_OPEN, kernel_clean)
        
        # Chuyển sang RGB để tương thích với PIL
        final_rgb = cv2.cvtColor(final, cv2.COLOR_GRAY2RGB)
        
        # Lưu ảnh đã xử lý
        root, ext = os.path.splitext(input_path)
        fused_path = f"{root}_combined_ensemble_voting_(majority){ext or '.png'}"
        fused_img = Image.fromarray(final_rgb)
        fused_img.save(fused_path, quality=95)
        temp_files.append(fused_path)
        print(f"[+] Da luu anh: {fused_path}")
        
        return original, fused_img, fused_path, None, None, None, temp_files
        
    except Exception as e:
        print(f"[-] Loi khi xu ly combined ensemble voting majority: {e}")
        print("[DEBUG] combined_ensemble_voting_majority: CO LOI - Khong the hoan thanh voting")
        import traceback
        traceback.print_exc()
        return None, None, None, None, None, None, temp_files

def ancient_text_background_removal(
    input_path: str,
    api_key: str = "vai-9sZ94gfXTPAFYr9GTZuoXuyAyPWNEE8ORM0Cj1YoHBLGABGW",
    model: str = "enterprise/gemini-3.1-image-1k",
    status_callback: Optional[Callable[[str], None]] = None,
    edge_threshold: int = 60,
    fill_strength: float = 0.2,
    boost_threshold: int = 160,
    boost_strength: float = 1.0,
    sharpen_strength: float = 0.5,
    should_stop_callback: Optional[Callable[[], bool]] = None,
    custom_enhance_prompt: Optional[str] = None,
) -> Tuple[Optional[Image.Image], Optional[Image.Image], Optional[str], Optional[str], Optional[Image.Image], Optional[str], list]:
    """
    Xử lý ảnh sách cổ - Tách nền giữ nguyên nét chữ (theo testteachnen.py)
    
    Hàm này sử dụng quy trình từ testteachnen.py để tách nền giấy gió cổ khỏi chữ viết tay/in cổ:
    1. Tạo background bằng Gaussian blur
    2. Tính hiệu số giữa background và ảnh gốc
    3. Tạo ảnh nhị phân bằng Otsu threshold
    4. Làm sạch bằng morphological closing
    5. Làm đậm bằng dilation và kết hợp với erode để tạo safe_bold
    6. Tạo kết quả cuối cùng: nền trắng, chữ đen
    
    KHÔNG sử dụng AI, chỉ dùng xử lý ảnh thuần túy (OpenCV).
    
    Args:
        input_path: Đường dẫn đến ảnh gốc
        api_key: API key (không dùng, giữ để tương thích interface)
        model: Model (không dùng, giữ để tương thích interface)
        status_callback: Callback để cập nhật trạng thái
        edge_threshold: Không dùng (giữ để tương thích interface)
        fill_strength: Không dùng (giữ để tương thích interface)
        boost_threshold: Không dùng (giữ để tương thích interface)
        boost_strength: Không dùng (giữ để tương thích interface)
        sharpen_strength: Không dùng (giữ để tương thích interface)
        should_stop_callback: Callback để kiểm tra có nên dừng không
        custom_enhance_prompt: Không dùng (giữ để tương thích interface)
    
    Returns:
        Tuple (original_img, processed_img, processed_path, gemini_path, boosted_img, boosted_path, temp_files)
        Note: gemini_path, boosted_img, boosted_path luôn là None vì không dùng AI
    """
    temp_files = []
    try:
        if status_callback:
            status_callback("Đang xử lý với Ancient Text Background Removal...")
        print("[*] Đang xử lý: Ancient Text Background Removal (theo testteachnen.py)...")
        
        if should_stop_callback and should_stop_callback():
            return None, None, None, None, None, None, temp_files
        
        # Đọc ảnh gốc
        original = Image.open(input_path)
        img = cv2.imread(input_path)
        if img is None:
            raise ValueError(f"Không thể đọc ảnh: {input_path}")
        
        if status_callback:
            status_callback("Đang chuyển sang grayscale...")
        
        # Bước 1: Đọc ảnh và chuyển sang grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        if should_stop_callback and should_stop_callback():
            return None, None, None, None, None, None, temp_files
        
        if status_callback:
            status_callback("Đang tạo background bằng Gaussian blur...")
        
        # Bước 2: Tạo background bằng Gaussian blur
        background = cv2.GaussianBlur(
            gray,
            (0, 0),
            sigmaX=40,
            sigmaY=40
        )
        
        if should_stop_callback and should_stop_callback():
            return None, None, None, None, None, None, temp_files
        
        if status_callback:
            status_callback("Đang tính hiệu số giữa background và ảnh gốc...")
        
        # Bước 3: Tính hiệu số giữa background và gray
        diff = cv2.subtract(background, gray)
        # Kéo tương phản cho dễ nhìn
        diff = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
        
        if should_stop_callback and should_stop_callback():
            return None, None, None, None, None, None, temp_files
        
        if status_callback:
            status_callback("Đang tạo ảnh nhị phân...")
        
        # Bước 4: Tạo ảnh nhị phân
        _, binary = cv2.threshold(
            diff,
            0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        
        if should_stop_callback and should_stop_callback():
            return None, None, None, None, None, None, temp_files
        
        if status_callback:
            status_callback("Đang làm sạch ảnh nhị phân...")
        
        # Bước 5: Làm sạch ảnh nhị phân bằng morphological closing
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (3, 3)
        )
        binary_clean = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel
        )
        
        if should_stop_callback and should_stop_callback():
            return None, None, None, None, None, None, temp_files
        
        if status_callback:
            status_callback("Đang làm đậm nét chữ...")
        
        # Bước 6: Làm đậm bằng dilation
        bold = cv2.dilate(
            binary_clean,
            kernel,
            iterations=1
        )
        
        if should_stop_callback and should_stop_callback():
            return None, None, None, None, None, None, temp_files
        
        if status_callback:
            status_callback("Đang tạo safe_bold...")
        
        # Bước 7: Tạo safe_bold bằng cách kết hợp bold và thin
        thin = cv2.erode(
            binary_clean,
            kernel,
            iterations=1
        )
        safe_bold = cv2.bitwise_or(bold, thin)
        
        if should_stop_callback and should_stop_callback():
            return None, None, None, None, None, None, temp_files
        
        if status_callback:
            status_callback("Đang tạo kết quả cuối cùng...")
        
        # Bước 8: Tạo kết quả cuối cùng (nền trắng, chữ đen)
        final = np.ones_like(gray) * 255
        final[safe_bold == 255] = 0
        
        # Chuyển sang RGB để tương thích với PIL
        final_rgb = cv2.cvtColor(final, cv2.COLOR_GRAY2RGB)
        
        # Tạo đường dẫn output
        root, ext = os.path.splitext(input_path)
        output_path = f"{root}_ancient_text_removed{ext or '.png'}"
        
        # Chuyển numpy array sang PIL Image
        processed_img = Image.fromarray(final_rgb)
        
        # Lưu file
        processed_img.save(output_path, quality=95)
        temp_files.append(output_path)
        print(f"[+] Đã lưu ảnh: {output_path}")
        
        return original, processed_img, output_path, None, None, None, temp_files
        
    except Exception as e:
        print(f"[-] Lỗi khi xử lý ancient text background removal: {e}")
        print("[DEBUG] ancient_text_background_removal: CÓ LỖI - Không thể hoàn thành xử lý")
        import traceback
        traceback.print_exc()
        return None, None, None, None, None, None, temp_files

def process_image(original_input_path: str, api_key: str = "vai-9sZ94gfXTPAFYr9GTZuoXuyAyPWNEE8ORM0Cj1YoHBLGABGW", 
                  model: str = "enterprise/gemini-3.1-image-1k",
                  status_callback: Optional[Callable[[str], None]] = None,
                  edge_threshold: int = 60,
                  fill_strength: float = 0.2,
                  boost_threshold: int = 160,
                  boost_strength: float = 1.0,
                  sharpen_strength: float = 0.5,
                  gemini_enhanced_path: Optional[str] = None,
                  should_stop_callback: Optional[Callable[[], bool]] = None,
                  custom_enhance_prompt: Optional[str] = None,
                  use_ai_enhance: bool = True,
                  is_mask_region: bool = False) -> Tuple[Optional[Image.Image], Optional[Image.Image], Optional[str], Optional[str], Optional[Image.Image], Optional[str], list]:
    """
    Xử lý ảnh từ đầu đến cuối và trả về ảnh gốc và ảnh đã xử lý.
    
    Args:
        original_input_path: Đường dẫn đến ảnh gốc
        api_key: API key cho Google Gemini
        model: Model Gemini để sử dụng
    
    Returns:
        Tuple (original_img, processed_img, processed_path) hoặc (None, None, None) nếu lỗi
    """
    temp_files = []
    try:
        # Kiểm tra nếu đã có ảnh đã được Gemini enhance (dùng cho re-render)
        if gemini_enhanced_path and os.path.exists(gemini_enhanced_path):
            # Bỏ qua các bước crop, resize và enhance với Gemini
            # Sử dụng trực tiếp ảnh đã enhance
            print("[*] Su dung anh da duoc Gemini enhance truoc do, bo qua crop/resize/enhance...")
            if status_callback:
                status_callback("Su dung anh da enhance...")
            
            gemini_enhanced_saved_path = gemini_enhanced_path
            input_image_path = gemini_enhanced_path
            
            # Kiểm tra có nên dừng không
            if should_stop_callback and should_stop_callback():
                return None, None, None, None, None, None
        else:
            # Bước -1 (tiền xử lý đầu tiên): Detect và crop trang sách
            if not os.path.exists(original_input_path):
                print(f"[!] Canh bao: Khong tim thay file {original_input_path}")
                return None, None, None, None
            
            if is_mask_region:
                # Nếu đang xử lý vùng mask, không crop nữa vì đã được crop rôi
                print("[*] Bo qua detect_and_crop_paper do day la mask region")
                cropped_img = Image.open(original_input_path)
            else:
                if status_callback:
                    status_callback("Dang detect va crop trang sach...")
                print("[*] Dang xu ly: Detect va crop trang sach...")
                # Tạo tên file output cho ảnh đã crop
                root, ext = os.path.splitext(original_input_path)
                cropped_path = f"{root}_cropped{ext or '.jpg'}"
                
                # Gọi hàm detect_and_crop_paper
                cropped_img, bbox = detect_and_crop_paper(
                    image_path=original_input_path,
                    output_path=cropped_path,
                    show_result=False
                )
                temp_files.append(cropped_path)
                print(f"[+] Da crop trang sach: {cropped_path}")
                
                # Kiểm tra có nên dừng không
                if should_stop_callback and should_stop_callback():
                    return None, None, None, None, None, None
            
            # Bước -0.5: Resize ảnh đã crop về kích thước <= 1536
            if status_callback:
                status_callback("Dang resize anh ve kich thuoc <= 1536...")
            print("[*] Dang xu ly: Resize anh ve kich thuoc <= 1536...")
            resized_img = resize_with_aspect_ratio(cropped_img, max_size=1536)
            
            # Lưu ảnh đã resize
            resized_path = f"{root}_resized{ext or '.png'}"
            resized_img.save(resized_path, quality=95)
            temp_files.append(resized_path)
            print(f"[+] Da resize anh: {resized_path}")
            
            # Kiểm tra có nên dừng không
            if should_stop_callback and should_stop_callback():
                return None, None, None, None, None, None
            
            # Bước 0: Tăng cường ảnh - chọn giữa AI hoặc Multi-stage Pipeline
            if use_ai_enhance:
                # Sử dụng Google Gemini
                try:
                    if status_callback:
                        status_callback("Dang enhance voi Google Gemini (co the mat nhieu thoi gian)...")
                    print("[*] Dang xu ly: Enhance voi Google Gemini...")
                    gemini_enhanced_path, gemini_enhanced_img = enhance_with_gemini(
                        input_path=resized_path,
                        api_key=api_key,
                        model=model,
                        prompt_override=custom_enhance_prompt or None,
                    )
                    temp_files.append(gemini_enhanced_path)
                    print(f"[+] Da luu anh enhanced: {gemini_enhanced_path}")
                    
                    # Kiểm tra có nên dừng không
                    if should_stop_callback and should_stop_callback():
                        return None, None, None, None, None, None
                    
                    # Lưu đường dẫn ảnh đã enhance để dùng cho re-render
                    gemini_enhanced_saved_path = gemini_enhanced_path
                    
                    # Load ảnh để tiếp tục xử lý
                    input_image_path = gemini_enhanced_path if gemini_enhanced_path and os.path.exists(gemini_enhanced_path) else resized_path
                except Exception as gemini_error:
                    # Kiểm tra nếu là lỗi quota (429 RESOURCE_EXHAUSTED)
                    error_str = str(gemini_error)
                    if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str or "quota" in error_str.lower():
                        error_msg = "Quá hạn mức API Gemini, vui lòng kiểm tra"
                        print(f"[!] {error_msg}")
                        if status_callback:
                            status_callback("Lỗi: Gemini API hết quota!")
                        # Ném lại exception với thông báo rõ ràng hơn
                        raise Exception(error_msg) from gemini_error
                    else:
                        # Lỗi khác, ném lại để xử lý ở ngoài
                        raise
            else:
                # Sử dụng Multi-stage Pipeline
                if status_callback:
                    status_callback("Dang xu ly voi Multi-stage Pipeline...")
                print("[*] Dang xu ly: Multi-stage Pipeline...")
                pipeline_path, pipeline_img = extract_text_multistage_pipeline(
                    input_path=resized_path
                )
                temp_files.append(pipeline_path)
                print(f"[+] Da luu anh pipeline: {pipeline_path}")
                
                # Kiểm tra có nên dừng không
                if should_stop_callback and should_stop_callback():
                    return None, None, None, None, None, None
                
                # Không có gemini_enhanced_path khi dùng pipeline
                gemini_enhanced_saved_path = None
                
                # Load ảnh để tiếp tục xử lý
                input_image_path = pipeline_path if pipeline_path and os.path.exists(pipeline_path) else resized_path
        
        # Đã lược bỏ bước Upscale, Fill edges, Boost black, Sharpen ở đây
        # Các bước này được di chuyển sang hàm 'accept_image' (khi ấn Lưu) để việc xem trước nhanh hơn.
        
        # --- QUAN TRỌNG: ĐỒNG BỘ TỌA ĐỘ ---
        # Nếu có crop, ta trả về ảnh đã crop làm "original" mới.
        # Điều này giúp panel trái (Original) và panel phải (Processed) đồng bộ tọa độ "Trang sách",
        # giúp việc masking sau đó cực kỳ chính xác.
        if 'cropped_img' in locals() and cropped_img is not None:
            # Dùng luôn cropped_img (đã resize nếu cần)
            final_original = cropped_img
        else:
            final_original = Image.open(original_input_path)
            
        if status_callback:
            status_callback("Hoan thanh AI!")
        
        final_img = Image.open(input_image_path)
        
        return final_original, final_img, input_image_path, gemini_enhanced_saved_path, None, None, temp_files
        
    except Exception as e:
        print(f"[-] Loi khi xu ly anh: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None, None, None, temp_files

class ImageViewer:
    """Widget để hiển thị ảnh với khả năng zoom và scroll"""
    def __init__(self, parent, title=""):
        self.frame = tk.LabelFrame(parent, text=title, font=("Arial", 12, "bold"))
        # Nếu parent là PanedWindow, không pack (sẽ dùng add)
        # Nếu không, pack như bình thường
        if not isinstance(parent, tk.PanedWindow):
            self.frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        # Biến lưu trữ
        self.image = None
        self.photo = None
        self.zoom_level = 1.0
        self.min_zoom = 0.05
        self.max_zoom = 1.0
        self.zoom_step = 0.1
        
        # Tạo frame chứa canvas và scrollbar
        canvas_frame = tk.Frame(self.frame)
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Canvas với scrollbar
        self.canvas = tk.Canvas(canvas_frame, bg="lightgray", highlightthickness=0)
        self.v_scrollbar = tk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        self.h_scrollbar = tk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=self.v_scrollbar.set, xscrollcommand=self.h_scrollbar.set)
        
        # Grid layout
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.v_scrollbar.grid(row=0, column=1, sticky="ns")
        self.h_scrollbar.grid(row=1, column=0, sticky="ew")
        canvas_frame.grid_rowconfigure(0, weight=1)
        canvas_frame.grid_columnconfigure(0, weight=1)
        
        # Frame chứa nút điều khiển
        control_frame = tk.Frame(self.frame)
        control_frame.pack(fill=tk.X, padx=5, pady=5)
        
        btn_rotate_left = tk.Button(
            control_frame,
            text="⟲",
            command=lambda: self.rotate(-90),
            font=("Arial", 12, "bold"),
            width=3,
            bg="#e0e0e0",
        )
        btn_rotate_left.pack(side=tk.LEFT, padx=2)

        btn_rotate_right = tk.Button(
            control_frame,
            text="⟳",
            command=lambda: self.rotate(90),
            font=("Arial", 12, "bold"),
            width=3,
            bg="#e0e0e0",
        )
        btn_rotate_right.pack(side=tk.LEFT, padx=2)

        # Slider zoom (thay thế nút + / -)
        self.zoom_slider = ttk.Scale(
            control_frame, 
            from_=self.min_zoom, 
            to=self.max_zoom, 
            orient=tk.HORIZONTAL,
            length=120,
            command=self._on_zoom_slider_change
        )
        self.zoom_slider.set(self.zoom_level)
        self.zoom_slider.pack(side=tk.LEFT, padx=5)
        self.zoom_slider.bind("<ButtonRelease-1>", self._on_zoom_slider_release)
        self.zoom_slider.bind("<Leave>", self._hide_zoom_tooltip)
        
        btn_reset = tk.Button(control_frame, text="Reset", command=self.reset_zoom,
                             font=("Arial", 9), width=8, bg="#e0e0e0")
        btn_reset.pack(side=tk.LEFT, padx=5)
        
        # Nút fullscreen
        btn_fullscreen = tk.Button(control_frame, text="⛶", command=self.show_fullscreen,
                                   font=("Arial", 12, "bold"), width=4, bg="#2196F3", fg="white")
        btn_fullscreen.pack(side=tk.LEFT, padx=5)
        
        # Biến lưu cửa sổ fullscreen
        self.fullscreen_window = None
        self.fullscreen_canvas = None
        self.fullscreen_zoom = 1.0  # Zoom level cho fullscreen
        self.fullscreen_min_zoom = 0.1
        self.fullscreen_max_zoom = 5.0
        self.fullscreen_zoom_step = 0.1
        self.fullscreen_image_id = None  # ID của ảnh trên canvas
        self.fullscreen_start_x = None
        self.fullscreen_start_y = None
        self.fullscreen_image_x = 0  # Vị trí x của ảnh
        self.fullscreen_image_y = 0  # Vị trí y của ảnh
        
        # Bind mouse wheel để zoom
        self.canvas.bind("<MouseWheel>", self.on_mousewheel)  # Windows
        self.canvas.bind("<Button-4>", self.on_mousewheel)  # Linux
        self.canvas.bind("<Button-5>", self.on_mousewheel)  # Linux
        self.canvas.bind("<ButtonPress-1>", self.on_button_press)
        self.canvas.bind("<B1-Motion>", self.on_move_press)
        self.canvas.bind("<ButtonRelease-1>", self.on_button_release)
        
        # Bind mouse wheel cho frame cha (để zoom khi hover vào frame)
        self.frame.bind("<MouseWheel>", self.on_mousewheel)
        self.frame.bind("<Button-4>", self.on_mousewheel)
        self.frame.bind("<Button-5>", self.on_mousewheel)
        
        # Flag để theo dõi xem đã fit lần đầu chưa
        self.initial_fit_done = False
        
        self.canvas.focus_set()  # Để nhận sự kiện keyboard
        
        # Biến cho drag
        self.start_x = None
        self.start_y = None
        
        # Biến cho draw mask
        self.draw_mode = False
        self.mask_img = None
        self.mask_draw = None
        self.brush_size = 20
        self.last_draw_x = None
        self.last_draw_y = None

        # Nút Draw Mask
        self.btn_draw = tk.Button(control_frame, text="🖌 Vẽ vùng",
                                  command=self.toggle_draw_mode, font=("Arial", 9))
        self.btn_draw.pack(side=tk.LEFT, padx=2)

        self.btn_clear_mask = tk.Button(control_frame, text="Xóa vùng",
                                        command=self.clear_mask, font=("Arial", 9))
        self.btn_clear_mask.pack(side=tk.LEFT, padx=2)

        # Dropdown chọn cỡ brush
        tk.Label(control_frame, text="Cỡ:", font=("Arial", 9)).pack(side=tk.LEFT, padx=(6, 1))
        self._brush_var = tk.StringVar(value=str(self.brush_size))
        self._brush_menu = ttk.Combobox(
            control_frame, textvariable=self._brush_var,
            values=["5", "10", "15", "20", "30", "40", "60", "80", "100"],
            width=4, state="readonly"
        )
        self._brush_menu.pack(side=tk.LEFT, padx=2)
        self._brush_menu.bind("<<ComboboxSelected>>", self._on_brush_size_changed)

        # Cursor circle + motion events
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", self._on_canvas_leave)

    
    def _on_brush_size_changed(self, event=None):
        try:
            self.brush_size = int(self._brush_var.get())
        except ValueError:
            pass

    def _on_canvas_motion(self, event):
        """Hiển thị vòng tròn cursor khi draw_mode - dùng canvas coords để không bị lệch khi scroll"""
        if not self.draw_mode:
            self.canvas.delete("cursor_circle")
            return
        r = self.brush_size // 2
        cx = self.canvas.canvasx(event.x)
        cy = self.canvas.canvasy(event.y)
        self.canvas.delete("cursor_circle")
        self.canvas.create_oval(
            cx - r, cy - r, cx + r, cy + r,
            outline="black", width=2, tags="cursor_circle"
        )

    def _on_canvas_leave(self, event):
        self.canvas.delete("cursor_circle")

    def toggle_draw_mode(self):
        self.draw_mode = not self.draw_mode
        if self.draw_mode:
            self.btn_draw.config(text="✓ Đang vẽ")
            self.canvas.config(cursor="none")
            if self.mask_img is None and self.image is not None:
                from PIL import ImageDraw
                self.mask_img = Image.new("L", self.image.size, 0)
                self.mask_draw = ImageDraw.Draw(self.mask_img)
        else:
            self.btn_draw.config(text="🖌 Vẽ vùng")
            self.canvas.config(cursor="")
            self.canvas.delete("cursor_circle")

    def clear_mask(self):
        if self.image is not None:
            from PIL import ImageDraw
            self.mask_img = Image.new("L", self.image.size, 0)
            self.mask_draw = ImageDraw.Draw(self.mask_img)
            self.update_image()
        # Nếu đang trong chế độ vẽ mask, thoát khỏi chế độ vẽ và trả lại cursor
        if getattr(self, 'draw_mode', False):
            self.draw_mode = False
            self.btn_draw.config(text="🖌 Vẽ vùng")
            self.canvas.config(cursor="")
            self.canvas.delete("cursor_circle")

    def get_mask(self):
        return self.mask_img

    def on_mousewheel(self, event):
        """Zoom bằng mouse wheel"""
        if event.delta > 0 or event.num == 4:
            self.zoom_in()
        else:
            self.zoom_out()
    
    def _draw_mask_dot(self, ix, iy):
        """Vẽ một chấm tròn trên mask PIL tại tọa độ ảnh (ix, iy)"""
        r = max(1, int(self.brush_size / self.zoom_level)) // 2
        self.mask_draw.ellipse([(ix - r, iy - r), (ix + r, iy + r)], fill=255)

    def _draw_canvas_dot(self, cx, cy):
        """Vẽ chấm tròn preview trên canvas tại tọa độ canvas (cx, cy)"""
        r = self.brush_size // 2
        self.canvas.create_oval(
            cx - r, cy - r, cx + r, cy + r,
            fill="red", outline="", stipple="gray50", tags="mask_overlay"
        )

    def on_button_press(self, event):
        """Bắt đầu drag hoặc vẽ mask"""
        if self.draw_mode and self.image is not None:
            cx = self.canvas.canvasx(event.x)
            cy = self.canvas.canvasy(event.y)
            ix = cx / self.zoom_level
            iy = cy / self.zoom_level
            self.last_draw_x = ix
            self.last_draw_y = iy
            # Vẽ chấm tại điểm bắt đầu
            self._draw_mask_dot(ix, iy)
            self._draw_canvas_dot(cx, cy)
            return
        self.canvas.scan_mark(event.x, event.y)
        self.start_x = event.x
        self.start_y = event.y
    
    def on_move_press(self, event):
        """Drag canvas hoặc vẽ mask"""
        if self.draw_mode and self.image is not None:
            cx = self.canvas.canvasx(event.x)
            cy = self.canvas.canvasy(event.y)
            ix = cx / self.zoom_level
            iy = cy / self.zoom_level
            if self.last_draw_x is not None:
                r = max(1, int(self.brush_size / self.zoom_level)) // 2
                # Nối line trong PIL mask
                self.mask_draw.line(
                    [(self.last_draw_x, self.last_draw_y), (ix, iy)],
                    fill=255,
                    width=max(1, r * 2)
                )
                # Vẽ thêm chấm tròn tại điểm hiện tại để tránh đứt đoạn khi di nhanh
                self._draw_mask_dot(ix, iy)
                # Preview trên canvas: line + dot
                self.canvas.create_line(
                    self.last_draw_x * self.zoom_level,
                    self.last_draw_y * self.zoom_level,
                    cx, cy,
                    fill="red", width=self.brush_size,
                    capstyle=tk.ROUND, joinstyle=tk.ROUND,
                    tags="mask_overlay"
                )
                self._draw_canvas_dot(cx, cy)
            self.last_draw_x = ix
            self.last_draw_y = iy
            # Cập nhật cursor circle theo vị trí chuột
            self.canvas.delete("cursor_circle")
            r_px = self.brush_size // 2
            self.canvas.create_oval(
                cx - r_px, cy - r_px,
                cx + r_px, cy + r_px,
                outline="black", width=2, tags="cursor_circle"
            )
            return
        self.canvas.scan_dragto(event.x, event.y, gain=1)
    
    def on_button_release(self, event):
        """Kết thúc drag hoặc vẽ"""
        if self.draw_mode:
            self.last_draw_x = None
            self.last_draw_y = None
            # Xóa toàn bộ preview tạm và render lại từ mask PIL (chính xác nhất)
            self.canvas.delete("mask_overlay")
            self.update_image()
            return
        self.start_x = None
        self.start_y = None
    
    def zoom_in(self):
        """Phóng to ảnh - tăng 2%"""
        new_zoom = self.zoom_level * 1.05  # Tăng 5%
        if new_zoom <= self.max_zoom:
            self.zoom_level = new_zoom
            self.update_image()
    
    def zoom_out(self):
        """Thu nhỏ ảnh - giảm 2%"""
        new_zoom = self.zoom_level * 0.95  # Giảm 5% (chia cho 1.05)
        if new_zoom >= self.min_zoom:
            self.zoom_level = new_zoom
            self.update_image()

    def _hide_zoom_tooltip(self, event=None):
        """Ẩn tooltip zoom"""
        if hasattr(self, 'zoom_tooltip') and self.zoom_tooltip.winfo_exists():
            self.zoom_tooltip.withdraw()

    def _on_zoom_slider_change(self, value):
        """Xử lý khi kéo slider zoom (chỉ hiển thị tooltip %, không render lại ảnh)"""
        new_zoom = float(value)
        
        # Khởi tạo tooltip nếu chưa có hoặc đã bị destroy
        if getattr(self, 'zoom_tooltip', None) is None or not self.zoom_tooltip.winfo_exists():
            parent = self.frame.winfo_toplevel()
            self.zoom_tooltip = tk.Toplevel(parent)
            self.zoom_tooltip.wm_overrideredirect(True)
            self.zoom_tooltip.wm_attributes("-topmost", True)
            self.tooltip_label = tk.Label(self.zoom_tooltip, background="#ffffe0", relief="solid", borderwidth=1, font=("Arial", 9), padx=2, pady=1)
            self.tooltip_label.pack(ipadx=2, ipady=1)
            self.zoom_tooltip.withdraw()

        # Cập nhật số %
        if getattr(self, 'tooltip_label', None) and self.tooltip_label.winfo_exists():
            self.tooltip_label.config(text=f"{int(new_zoom * 100)}%")
        
        # Cập nhật vị trí tooltip theo cục chạy của slider
        try:
            # Lấy vị trí của widget slider trên màn hình
            slider_root_x = self.zoom_slider.winfo_rootx()
            slider_root_y = self.zoom_slider.winfo_rooty()
            slider_width = self.zoom_slider.winfo_width()
            
            # Tính phần trăm của vị trí hiện tại so với thanh trượt
            # slider đi từ min_zoom đến max_zoom
            pct = (new_zoom - self.min_zoom) / (self.max_zoom - self.min_zoom)
            
            # Ước lượng vị trí x của con chạy (thumb) trên màn hình
            # Padding hai bên tâm thumb cho ttk.Scale thường ở mức ~10-15px
            padding = 10
            thumb_offset = padding + int(pct * (slider_width - 2 * padding))
            
            x = slider_root_x + thumb_offset - 15  # -15px bù nửa chiều rộng nhãn % để căn giữa
            y = slider_root_y - 25  # nổi lên trên thanh slider 25px
            
            self.zoom_tooltip.wm_geometry(f"+{x}+{y}")
            self.zoom_tooltip.deiconify()
        except tk.TclError:
            pass

    def _on_zoom_slider_release(self, event):
        """Cập nhật ảnh thật sau khi thả chuột khỏi slider"""
        self._hide_zoom_tooltip()
        new_zoom = self.zoom_slider.get()
        if abs(self.zoom_level - new_zoom) > 0.01:
            self.zoom_level = new_zoom
            self.update_image()


    def rotate(self, degrees: int):
        """Xoay ảnh ở chế độ cửa sổ chính."""
        if self.image is None:
            return
        self.image = self.image.rotate(degrees, expand=True)
        # Sau xoay, fit lại để tránh ảnh vượt canvas
        self.zoom_level = self.calculate_fit_zoom()
        self.update_image()
    
    def calculate_fit_zoom(self):
        """Tính toán zoom level để ảnh vừa với canvas"""
        if self.image is None:
            return 1.0
        
        # Lấy kích thước canvas
        self.canvas.update_idletasks()
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        # Nếu canvas chưa được render, dùng kích thước mặc định
        if canvas_width <= 1:
            canvas_width = 400
        if canvas_height <= 1:
            canvas_height = 300
        
        # Lấy kích thước ảnh gốc
        img_width, img_height = self.image.size
        
        # Tính tỷ lệ để fit vào canvas (giữ nguyên tỷ lệ khung hình)
        # Trừ đi một chút padding (10px mỗi bên)
        padding = 20
        available_width = canvas_width - padding
        available_height = canvas_height - padding
        
        if available_width <= 0:
            available_width = canvas_width
        if available_height <= 0:
            available_height = canvas_height
        
        # Tính scale factor
        scale_x = available_width / img_width
        scale_y = available_height / img_height
        
        # Chọn scale nhỏ hơn để đảm bảo ảnh vừa cả chiều rộng và chiều cao
        fit_zoom = min(scale_x, scale_y, 1.0)  # Không phóng to quá 100%
        
        return fit_zoom
    
    def reset_zoom(self):
        """Reset về zoom vừa cửa sổ"""
        self.zoom_level = self.calculate_fit_zoom()
        self.update_image()
    
    def show_fullscreen(self):
        """Hiển thị ảnh ở chế độ toàn màn hình"""
        if self.image is None:
            return
        
        # Nếu đã có cửa sổ fullscreen, chỉ cập nhật ảnh
        if self.fullscreen_window is not None:
            try:
                if self.fullscreen_window.winfo_exists():
                    # Cập nhật ảnh trong cửa sổ hiện có
                    self._update_fullscreen_image()
                    return
            except:
                pass
        
        # Tạo cửa sổ fullscreen mới
        self.fullscreen_window = tk.Toplevel()
        self.fullscreen_window.title("Xem toàn màn hình")
        self.fullscreen_window.attributes('-fullscreen', True)
        self.fullscreen_window.configure(bg='black')
        
        # Canvas để hiển thị ảnh
        fullscreen_canvas = tk.Canvas(self.fullscreen_window, bg='black', highlightthickness=0)
        fullscreen_canvas.pack(fill=tk.BOTH, expand=True)
        
        # Lưu canvas vào instance để có thể cập nhật
        self.fullscreen_canvas = fullscreen_canvas
        
        # Tính toán kích thước màn hình
        screen_width = self.fullscreen_window.winfo_screenwidth()
        screen_height = self.fullscreen_window.winfo_screenheight()
        
        # Tính zoom để fit vào màn hình (khởi tạo)
        img_width, img_height = self.image.size
        zoom_x = (screen_width - 40) / img_width
        zoom_y = (screen_height - 40) / img_height
        fit_zoom = min(zoom_x, zoom_y, 1.0)  # Không phóng to quá 100%
        self.fullscreen_zoom = fit_zoom
        
        # Khởi tạo vị trí ảnh ở giữa màn hình
        self.fullscreen_image_x = screen_width // 2
        self.fullscreen_image_y = screen_height // 2
        
        # Frame chứa nút điều khiển (ở góc trên bên phải, đẩy sang trái 20px)
        control_frame = tk.Frame(self.fullscreen_window, bg='black')
        control_frame.place(x=screen_width - 480, y=10)
        
        # Nút zoom out
        btn_zoom_out = tk.Button(control_frame, text="−", 
                                command=self.fullscreen_zoom_out,
                                font=("Arial", 16, "bold"), width=3, 
                                bg="#4CAF50", fg="white")
        btn_zoom_out.pack(side=tk.LEFT, padx=2)
        
        # Label hiển thị zoom level
        self.fullscreen_zoom_label = tk.Label(control_frame, text=f"{int(fit_zoom * 100)}%", 
                                             font=("Arial", 10, "bold"), 
                                             bg="black", fg="white", width=6)
        self.fullscreen_zoom_label.pack(side=tk.LEFT, padx=5)
        
        # Nút zoom in
        btn_zoom_in = tk.Button(control_frame, text="+", 
                               command=self.fullscreen_zoom_in,
                               font=("Arial", 16, "bold"), width=3,
                               bg="#4CAF50", fg="white")
        btn_zoom_in.pack(side=tk.LEFT, padx=2)

        btn_rotate_left_fs = tk.Button(
            control_frame,
            text="⟲",
            command=lambda: self.fullscreen_rotate(-90),
            font=("Arial", 14, "bold"),
            width=3,
            bg="#607D8B",
            fg="white",
        )
        btn_rotate_left_fs.pack(side=tk.LEFT, padx=4)

        btn_rotate_right_fs = tk.Button(
            control_frame,
            text="⟳",
            command=lambda: self.fullscreen_rotate(90),
            font=("Arial", 14, "bold"),
            width=3,
            bg="#607D8B",
            fg="white",
        )
        btn_rotate_right_fs.pack(side=tk.LEFT, padx=4)
        
        # Nút reset zoom
        btn_reset = tk.Button(control_frame, text="Reset", 
                             command=self.fullscreen_reset_zoom,
                             font=("Arial", 10, "bold"), width=6,
                             bg="#FF9800", fg="white")
        btn_reset.pack(side=tk.LEFT, padx=5)
        
        # Nút đóng
        close_btn = tk.Button(control_frame, text="✕ Đóng (ESC)", 
                             command=self.close_fullscreen,
                             font=("Arial", 10, "bold"), bg="#f44336", fg="white",
                             padx=10, pady=5)
        close_btn.pack(side=tk.LEFT, padx=5)

        # ---- Mask toolbar ----
        separator = tk.Frame(control_frame, bg="#555", width=2)
        separator.pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=4)

        # Trạng thái draw riêng cho fullscreen, nhưng chia sẻ mask_img với panel chính
        self._fs_draw_mode = False
        self._fs_last_x = None
        self._fs_last_y = None

        btn_fs_draw = tk.Button(
            control_frame, text="Ve vung",
            font=("Arial", 10), bg="#795548", fg="white", padx=8
        )
        btn_fs_draw.pack(side=tk.LEFT, padx=2)

        tk.Button(
            control_frame, text="Xoa vung",
            font=("Arial", 10), bg="#9E9E9E", fg="white", padx=8,
            command=self._fs_clear_mask
        ).pack(side=tk.LEFT, padx=2)

        tk.Label(control_frame, text="Co:", font=("Arial", 10), bg="black", fg="white"
                 ).pack(side=tk.LEFT, padx=(8, 2))
        fs_brush_var = tk.StringVar(value=str(self.brush_size))
        fs_brush_menu = ttk.Combobox(
            control_frame, textvariable=fs_brush_var,
            values=["5", "10", "15", "20", "30", "40", "60", "80", "100"],
            width=4, state="readonly"
        )
        fs_brush_menu.pack(side=tk.LEFT, padx=2)

        def _on_fs_brush_changed(event=None):
            try:
                self.brush_size = int(fs_brush_var.get())
                if hasattr(self, '_brush_var'):
                    self._brush_var.set(fs_brush_var.get())
            except ValueError:
                pass
        fs_brush_menu.bind("<<ComboboxSelected>>", _on_fs_brush_changed)

        def _fs_toggle_draw():
            self._fs_draw_mode = not self._fs_draw_mode
            if self._fs_draw_mode:
                btn_fs_draw.config(text="Dang ve", bg="#E91E63")
                fullscreen_canvas.config(cursor="none")
                if self.mask_img is None and self.image is not None:
                    from PIL import ImageDraw
                    self.mask_img = Image.new("L", self.image.size, 0)
                    self.mask_draw = ImageDraw.Draw(self.mask_img)
            else:
                btn_fs_draw.config(text="Ve vung", bg="#795548")
                fullscreen_canvas.config(cursor="")
                fullscreen_canvas.delete("fs_cursor")
        btn_fs_draw.config(command=_fs_toggle_draw)

        # Helper: chuyển toạ độ canvas fullscreen -> tọa độ pixel ảnh gốc
        def _fs_img_coords(ex, ey):
            ix = (ex - self.fullscreen_image_x) / self.fullscreen_zoom + self.image.size[0] / 2
            iy = (ey - self.fullscreen_image_y) / self.fullscreen_zoom + self.image.size[1] / 2
            return ix, iy

        def _fs_canvas_coords(ix, iy):
            ex = (ix - self.image.size[0] / 2) * self.fullscreen_zoom + self.fullscreen_image_x
            ey = (iy - self.image.size[1] / 2) * self.fullscreen_zoom + self.fullscreen_image_y
            return ex, ey

        def _fs_dot_pil(ix, iy):
            if self.mask_draw is None:
                return
            r = max(1, int(self.brush_size / self.fullscreen_zoom)) // 2
            self.mask_draw.ellipse([(ix - r, iy - r), (ix + r, iy + r)], fill=255)

        def _fs_dot_canvas(ex, ey):
            r = self.brush_size // 2
            fullscreen_canvas.create_oval(
                ex - r, ey - r, ex + r, ey + r,
                fill="red", outline="", stipple="gray50", tags="fs_mask_overlay"
            )

        def on_fs_motion(event):
            fullscreen_canvas.delete("fs_cursor")
            if self._fs_draw_mode:
                r = self.brush_size // 2
                fullscreen_canvas.create_oval(
                    event.x - r, event.y - r, event.x + r, event.y + r,
                    outline="black", width=2, tags="fs_cursor"
                )

        def on_fs_leave(event):
            fullscreen_canvas.delete("fs_cursor")

        # Bind mouse wheel để zoom
        def on_fullscreen_mousewheel(event):
            if hasattr(event, 'delta'):
                # Windows
                if event.delta > 0:
                    self.fullscreen_zoom_in()
                else:
                    self.fullscreen_zoom_out()
            elif event.num == 4:
                self.fullscreen_zoom_in()
            elif event.num == 5:
                self.fullscreen_zoom_out()
        
        fullscreen_canvas.bind("<MouseWheel>", on_fullscreen_mousewheel)
        fullscreen_canvas.bind("<Button-4>", on_fullscreen_mousewheel)
        fullscreen_canvas.bind("<Button-5>", on_fullscreen_mousewheel)
        
        # Bind drag để di chuyển ảnh
        def on_fullscreen_button_press(event):
            self.fullscreen_start_x = event.x
            self.fullscreen_start_y = event.y
        
        def on_fullscreen_move(event):
            if self.fullscreen_start_x is not None and self.fullscreen_start_y is not None:
                dx = event.x - self.fullscreen_start_x
                dy = event.y - self.fullscreen_start_y
                self.fullscreen_image_x += dx
                self.fullscreen_image_y += dy
                self.fullscreen_start_x = event.x
                self.fullscreen_start_y = event.y
                self._update_fullscreen_image()
        
        def on_fullscreen_button_release(event):
            self.fullscreen_start_x = None
            self.fullscreen_start_y = None
        
        def on_fs_press(event):
            if self._fs_draw_mode and self.image is not None and self.mask_draw is not None:
                ix, iy = _fs_img_coords(event.x, event.y)
                self._fs_last_x = ix
                self._fs_last_y = iy
                _fs_dot_pil(ix, iy)
                _fs_dot_canvas(event.x, event.y)
            else:
                on_fullscreen_button_press(event)

        def on_fs_move(event):
            fullscreen_canvas.delete("fs_cursor")
            if self._fs_draw_mode and self.image is not None and self.mask_draw is not None:
                ix, iy = _fs_img_coords(event.x, event.y)
                if self._fs_last_x is not None:
                    r = max(1, int(self.brush_size / self.fullscreen_zoom)) // 2
                    self.mask_draw.line(
                        [(self._fs_last_x, self._fs_last_y), (ix, iy)],
                        fill=255, width=max(1, r * 2)
                    )
                    _fs_dot_pil(ix, iy)
                    px0, py0 = _fs_canvas_coords(self._fs_last_x, self._fs_last_y)
                    fullscreen_canvas.create_line(
                        px0, py0, event.x, event.y,
                        fill="red", width=self.brush_size,
                        capstyle=tk.ROUND, joinstyle=tk.ROUND,
                        tags="fs_mask_overlay"
                    )
                    _fs_dot_canvas(event.x, event.y)
                self._fs_last_x = ix
                self._fs_last_y = iy
                # cursor circle
                r = self.brush_size // 2
                fullscreen_canvas.create_oval(
                    event.x - r, event.y - r, event.x + r, event.y + r,
                    outline="black", width=2, tags="fs_cursor"
                )
            else:
                on_fullscreen_move(event)

        def on_fs_release(event):
            if self._fs_draw_mode:
                self._fs_last_x = None
                self._fs_last_y = None
                fullscreen_canvas.delete("fs_mask_overlay")
                # Render lại ảnh với mask overlay
                self._update_fullscreen_image()
                # Cập nhật panel chính
                self.update_image()
            else:
                on_fullscreen_button_release(event)

        fullscreen_canvas.bind("<Motion>", on_fs_motion)
        fullscreen_canvas.bind("<Leave>", on_fs_leave)
        fullscreen_canvas.bind("<ButtonPress-1>", on_fs_press)
        fullscreen_canvas.bind("<B1-Motion>", on_fs_move)
        fullscreen_canvas.bind("<ButtonRelease-1>", on_fs_release)

        # Bind phím ESC để đóng
        self.fullscreen_window.bind('<Escape>', lambda e: self.close_fullscreen())
        self.fullscreen_window.bind('<KeyPress-Escape>', lambda e: self.close_fullscreen())
        
        # Cập nhật ảnh lần đầu
        self._update_fullscreen_image()
        
        # Focus vào cửa sổ để nhận sự kiện keyboard
        self.fullscreen_window.focus_set()
    
    def _update_fullscreen_image(self):
        """Cập nhật ảnh trong cửa sổ fullscreen"""
        if self.fullscreen_canvas is None or self.image is None:
            return
        
        # Tính toán lại kích thước
        screen_width = self.fullscreen_window.winfo_screenwidth()
        screen_height = self.fullscreen_window.winfo_screenheight()
        
        img_width, img_height = self.image.size
        
        # Tính kích thước ảnh với zoom hiện tại
        new_width = int(img_width * self.fullscreen_zoom)
        new_height = int(img_height * self.fullscreen_zoom)

        # Áp dụng mask overlay nếu có (giống panel chính)
        display_img = self.image.copy()
        if self.mask_img is not None and self.mask_img.getbbox() is not None:
            red_layer = Image.new("RGB", display_img.size, (220, 0, 0))
            overlay_mask = self.mask_img.point(lambda p: int(p * 0.4))
            display_img.paste(red_layer, (0, 0), overlay_mask)

        resized_img = display_img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        photo = ImageTk.PhotoImage(resized_img)
        
        # Xóa canvas cũ và vẽ lại
        self.fullscreen_canvas.delete("all")
        
        # Hiển thị ảnh ở vị trí hiện tại (có thể đã được di chuyển)
        self.fullscreen_image_id = self.fullscreen_canvas.create_image(
            self.fullscreen_image_x, self.fullscreen_image_y, 
            anchor=tk.CENTER, image=photo
        )
        self.fullscreen_canvas.image = photo
    
    def fullscreen_zoom_in(self):
        """Zoom in trong cửa sổ fullscreen - tăng 4%"""
        new_zoom = self.fullscreen_zoom * 1.05  # Tăng 5%
        if new_zoom <= self.fullscreen_max_zoom:
            self.fullscreen_zoom = new_zoom
            self._update_fullscreen_image()
            if hasattr(self, 'fullscreen_zoom_label'):
                self.fullscreen_zoom_label.config(text=f"{int(self.fullscreen_zoom * 100)}%")
    
    def fullscreen_zoom_out(self):
        """Zoom out trong cửa sổ fullscreen - giảm 4%"""
        new_zoom = self.fullscreen_zoom * 0.95  # Giảm 5% (chia cho 1.05)
        if new_zoom >= self.fullscreen_min_zoom:
            self.fullscreen_zoom = new_zoom
            self._update_fullscreen_image()
            if hasattr(self, 'fullscreen_zoom_label'):
                self.fullscreen_zoom_label.config(text=f"{int(self.fullscreen_zoom * 100)}%")

    def fullscreen_rotate(self, degrees: int):
        """Xoay ảnh và cập nhật fullscreen."""
        if self.image is None:
            return
        self.image = self.image.rotate(degrees, expand=True)
        # Fit lại sau xoay
        screen_width = self.fullscreen_window.winfo_screenwidth() if self.fullscreen_window else 0
        screen_height = self.fullscreen_window.winfo_screenheight() if self.fullscreen_window else 0
        if screen_width and screen_height:
            zoom_x = (screen_width - 40) / self.image.size[0]
            zoom_y = (screen_height - 40) / self.image.size[1]
            self.fullscreen_zoom = min(zoom_x, zoom_y, 1.0)
        else:
            self.fullscreen_zoom = 1.0
        self.fullscreen_image_x = screen_width // 2 if screen_width else 0
        self.fullscreen_image_y = screen_height // 2 if screen_height else 0
        self._update_fullscreen_image()
        if hasattr(self, 'fullscreen_zoom_label'):
            self.fullscreen_zoom_label.config(text=f"{int(self.fullscreen_zoom * 100)}%")
    
    def fullscreen_reset_zoom(self):
        """Reset zoom về fit trong cửa sổ fullscreen"""
        if self.fullscreen_window is None or self.image is None:
            return
        
        screen_width = self.fullscreen_window.winfo_screenwidth()
        screen_height = self.fullscreen_window.winfo_screenheight()
        img_width, img_height = self.image.size
        
        zoom_x = (screen_width - 40) / img_width
        zoom_y = (screen_height - 40) / img_height
        fit_zoom = min(zoom_x, zoom_y, 1.0)
        
        self.fullscreen_zoom = fit_zoom
        self.fullscreen_image_x = screen_width // 2
        self.fullscreen_image_y = screen_height // 2
        self._update_fullscreen_image()
        
        if hasattr(self, 'fullscreen_zoom_label'):
            self.fullscreen_zoom_label.config(text=f"{int(fit_zoom * 100)}%")
    
    def close_fullscreen(self):
        """Đóng cửa sổ fullscreen"""
        if self.fullscreen_window is not None:
            try:
                self.fullscreen_window.destroy()
            except:
                pass
            self.fullscreen_window = None
            self.fullscreen_canvas = None
            self.fullscreen_image_id = None
            self.fullscreen_zoom = 1.0
            self.fullscreen_image_x = 0
            self.fullscreen_image_y = 0
            # Reset draw mode fullscreen
            self._fs_draw_mode = False

    def _fs_clear_mask(self):
        """Xóa mask từ fullscreen - chia sẻ với panel chính"""
        if self.image is not None:
            from PIL import ImageDraw
            self.mask_img = Image.new("L", self.image.size, 0)
            self.mask_draw = ImageDraw.Draw(self.mask_img)
            if self.fullscreen_canvas:
                self.fullscreen_canvas.delete("fs_mask_overlay")
            self._update_fullscreen_image()
            self.update_image()
    
    def set_image(self, img):
        """Đặt ảnh để hiển thị"""
        if img is None:
            self.canvas.delete("all")
            # Lấy kích thước canvas
            self.canvas.update_idletasks()
            width = self.canvas.winfo_width()
            height = self.canvas.winfo_height()
            if width <= 1:
                width = 400
            if height <= 1:
                height = 300
            self.canvas.create_text(
                width // 2,
                height // 2,
                text="Chưa có ảnh",
                font=("Arial", 14),
                fill="gray"
            )
            self.image = None
            self.photo = None
            self.zoom_level = 1.0
            if hasattr(self, 'zoom_slider'):
                self.zoom_slider.set(1.0)
            return
        
        # Đảm bảo ảnh ở mode RGB
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        self.image = img.copy()
        
        # Xóa các trạng thái vẽ mask cũ khi nạp ảnh mới
        self.mask_img = None
        self.mask_draw = None
        if hasattr(self, 'draw_mode') and self.draw_mode:
            self.draw_mode = False
            if hasattr(self, 'btn_draw'):
                self.btn_draw.config(text="🖌 Vẽ vùng")
            self.canvas.config(cursor="")
            self.canvas.delete("cursor_circle")

        # Tính zoom level để fit vào cửa sổ khi load lần đầu
        self.zoom_level = self.calculate_fit_zoom()
        self.initial_fit_done = False  # Reset flag
        self.update_image()
        
        # Nếu canvas chưa có kích thước, đợi một chút rồi fit lại
        self.canvas.after(100, self.delayed_fit)
    
    def delayed_fit(self):
        """Fit ảnh sau khi canvas đã được render"""
        if self.image is not None and not self.initial_fit_done:
            # Kiểm tra xem canvas đã có kích thước thực tế chưa
            self.canvas.update_idletasks()
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()
            
            if canvas_width > 1 and canvas_height > 1:
                # Canvas đã có kích thước, fit lại
                self.zoom_level = self.calculate_fit_zoom()
                self.initial_fit_done = True
                self.update_image()
            else:
                # Chưa có kích thước, thử lại sau
                self.canvas.after(100, self.delayed_fit)
    
    def update_image(self):
        """Cập nhật hiển thị ảnh với zoom level hiện tại"""
        if self.image is None:
            return
        
        display_img = self.image.copy()
        if self.mask_img is not None:
            red_layer = Image.new("RGB", display_img.size, (220, 0, 0))
            overlay_mask = self.mask_img.point(lambda p: int(p * 0.4))
            display_img.paste(red_layer, (0,0), overlay_mask)
        
        # Tính kích thước mới
        original_width, original_height = display_img.size
        new_width = int(original_width * self.zoom_level)
        new_height = int(original_height * self.zoom_level)
        
        # Resize ảnh
        resized_img = display_img.resize((new_width, new_height), Image.LANCZOS)
        
        # Chuyển sang PhotoImage
        self.photo = ImageTk.PhotoImage(resized_img)
        
        # Xóa canvas cũ
        self.canvas.delete("all")
        
        # Thêm ảnh vào canvas
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        
        # Cập nhật scroll region
        self.canvas.config(scrollregion=self.canvas.bbox("all"))
        
        # Cập nhật thanh slider
        if hasattr(self, 'zoom_slider'):
            self.zoom_slider.set(self.zoom_level)

class ImageProcessorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Xử lý ảnh chữ Hán cổ")
        self.root.geometry("1400x900")
        
        # Maximize cửa sổ khi mở
        try:
            self.root.state('zoomed')
        except tk.TclError:
            pass # Bỏ qua nếu HĐH không hỗ trợ trạng thái 'zoomed'
        
        # Biến lưu trữ
        self.original_img = None
        self.processed_img = None
        self.processed_path = None
        self.current_input_path = None
        self.gemini_enhanced_path = None  # Lưu đường dẫn ảnh đã enhance bằng Gemini
        self.boosted_img = None  # Lưu ảnh đã boost để làm nét lại nhanh
        self.boosted_path = None  # Lưu đường dẫn ảnh đã boost
        self.processing = False  # Flag để theo dõi trạng thái xử lý
        self.should_stop = False  # Flag để dừng quá trình xử lý
        self.rerendering = False  # Flag để theo dõi trạng thái re-render
        self.temp_files = []  # Danh sách file tạm sinh ra trong phiên
        self.use_ai_enhance = True  # Flag để chọn giữa AI và Multi-stage Pipeline
        self.processing_method = "ai"  # Method xử lý: "ai", "pipeline", hoặc "fusion"
        
        # API key và model
        self.api_key = "vai-9sZ94gfXTPAFYr9GTZuoXuyAyPWNEE8ORM0Cj1YoHBLGABGW"
        self.model = "enterprise/gemini-3.1-image-1k"
        
        # Giá trị mặc định cho các ngưỡng
        self.default_edge_threshold = 60
        self.default_fill_strength = 0.2
        self.default_boost_threshold = 160
        self.default_boost_strength = 1.0
        self.default_sharpen_strength = 0.5
        self.default_model = "enterprise/gemini-2.5-flash-image"
        self.default_enhance_prompt = ""
        
        # Các ngưỡng hiện tại (có thể thay đổi trong cài đặt)
        self.edge_threshold = self.default_edge_threshold
        self.fill_strength = self.default_fill_strength
        self.boost_threshold = self.default_boost_threshold
        self.boost_strength = self.default_boost_strength
        self.sharpen_strength = self.default_sharpen_strength
        self.custom_enhance_prompt = self.default_enhance_prompt

        # Đường dẫn DB lưu cài đặt (ưu tiên AppData để tránh lỗi ghi trong thư mục cài đặt)
        self.settings_db_path = self._resolve_settings_db_path()
        self.load_settings()
        
        # Xử lý khi đóng cửa sổ
        self.root.protocol("WM_DELETE_WINDOW", self.close_app)
        
        # Tạo UI
        self.create_ui()

    def _resolve_settings_db_path(self) -> str:
        """Chọn vị trí DB (AppData hoặc home) và đảm bảo thư mục tồn tại."""
        base_dir = os.getenv("APPDATA") or os.path.expanduser("~")
        app_dir = os.path.join(base_dir, "processImage_prescrop")
        os.makedirs(app_dir, exist_ok=True)
        return os.path.join(app_dir, "settings.db")

    def _ensure_settings_table(self, conn):
        """Đảm bảo bảng settings tồn tại."""
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT
            )
            """
        )
        conn.commit()

    def load_settings(self):
        """Load threshold values từ SQLite (fallback mặc định nếu lỗi)."""
        defaults = {
            "edge_threshold": self.default_edge_threshold,
            "fill_strength": self.default_fill_strength,
            "boost_threshold": self.default_boost_threshold,
            "boost_strength": self.default_boost_strength,
            "sharpen_strength": self.default_sharpen_strength,
            "model": self.default_model,
            "api_key": self.api_key,
            "enhance_prompt": self.default_enhance_prompt,
        }

        data = {}
        try:
            conn = sqlite3.connect(self.settings_db_path)
            self._ensure_settings_table(conn)
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
            data = {k: v for k, v in rows}
            conn.close()
        except Exception as e:
            print(f"[!] Không thể load cài đặt từ SQLite: {e}")
            data = {}

        self.edge_threshold = int(data.get("edge_threshold", defaults["edge_threshold"]))
        self.fill_strength = float(data.get("fill_strength", defaults["fill_strength"]))
        self.boost_threshold = int(data.get("boost_threshold", defaults["boost_threshold"]))
        self.boost_strength = float(data.get("boost_strength", defaults["boost_strength"]))
        self.sharpen_strength = float(data.get("sharpen_strength", defaults["sharpen_strength"]))
        self.model = data.get("model", defaults["model"])
        self.api_key = data.get("api_key", defaults["api_key"])
        self.custom_enhance_prompt = data.get("enhance_prompt", defaults["enhance_prompt"])

    def write_settings(self):
        """Persist the current thresholds vào SQLite."""
        data = {
            "edge_threshold": self.edge_threshold,
            "fill_strength": self.fill_strength,
            "boost_threshold": self.boost_threshold,
            "boost_strength": self.boost_strength,
            "sharpen_strength": self.sharpen_strength,
            "model": self.model,
            "api_key": self.api_key,
            "enhance_prompt": self.custom_enhance_prompt,
        }
        try:
            conn = sqlite3.connect(self.settings_db_path)
            self._ensure_settings_table(conn)
            conn.executemany(
                "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                [(k, str(v)) for k, v in data.items()],
            )
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"[!] Không thể lưu cài đặt vào SQLite: {e}")

    def add_temp_file(self, path: Optional[str]):
        """Ghi nhận đường dẫn file tạm để dọn dẹp sau."""
        if path and path not in self.temp_files:
            self.temp_files.append(path)

    def cleanup_temp_files(self):
        """Xóa toàn bộ file tạm đã sinh trong phiên."""
        for path in list(self.temp_files):
            try:
                if path and os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass
        self.temp_files = []
    
    def create_ui(self):
        # Frame chọn ảnh
        top_frame = tk.Frame(self.root, pady=10)
        top_frame.pack(fill=tk.X)
        
        btn_select = tk.Button(top_frame, text="Chọn ảnh", command=self.select_image, 
                              font=("Arial", 12), bg="#4CAF50", fg="white", padx=20, pady=10)
        btn_select.pack(side=tk.LEFT, padx=10)
        
        btn_settings = tk.Button(top_frame, text="Cài đặt", command=self.open_settings, 
                                font=("Arial", 12), bg="#9E9E9E", fg="white", padx=20, pady=10)
        btn_settings.pack(side=tk.LEFT, padx=10)
        
        self.status_label = tk.Label(top_frame, text="Chưa chọn ảnh", font=("Arial", 10))
        self.status_label.pack(side=tk.LEFT, padx=10)
        
        # PanedWindow dọc để chia phần ảnh và phần nút điều khiển
        main_paned = tk.PanedWindow(self.root, orient=tk.VERTICAL, sashwidth=5, sashrelief=tk.RAISED)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Frame chứa phần hiển thị ảnh
        image_container = tk.Frame(main_paned)
        # Tăng minsize của container ảnh để nó chiếm phần lớn giao diện khi mới mở
        main_paned.add(image_container, minsize=600, stretch="always")
        
        # PanedWindow ngang để có thể kéo thả điều chỉnh độ rộng giữa 2 ảnh
        image_paned = tk.PanedWindow(image_container, orient=tk.HORIZONTAL, sashwidth=5, sashrelief=tk.RAISED)
        image_paned.pack(fill=tk.BOTH, expand=True)
        
        # Ảnh gốc với ImageViewer
        self.original_viewer = ImageViewer(image_paned, title="Ảnh Gốc")
        image_paned.add(self.original_viewer.frame, minsize=300, stretch="always")
        
        # Ảnh đã xử lý với ImageViewer
        self.processed_viewer = ImageViewer(image_paned, title="Ảnh Đã Xử Lý")
        image_paned.add(self.processed_viewer.frame, minsize=300, stretch="always")
        
        # Frame chứa phần nút điều khiển
        control_container = tk.Frame(main_paned)
        main_paned.add(control_container, minsize=100, stretch="never")
        
        # Progress status label (hiển thị bước xử lý)
        self.progress_status_label = tk.Label(control_container, text="", font=("Arial", 9), fg="#666666")
        self.progress_status_label.pack(fill=tk.X, padx=10, pady=(5, 0))
        
        # Progress bar
        self.progress = ttk.Progressbar(control_container, mode='indeterminate')
        self.progress.pack(fill=tk.X, padx=10, pady=(0, 5))
        
        # Frame nút chọn ảnh (Bắt đầu xử lý và Hủy)
        self.action_frame = tk.Frame(control_container, pady=10)
        self.action_frame.pack(fill=tk.X)
        
        # Nút Bắt đầu xử lý với dropdown menu (chỉ hiển thị khi đã chọn ảnh)
        self.btn_start_frame = tk.Frame(self.action_frame)
        self.btn_start_frame.pack_forget()  # Ban đầu ẩn
        
        # Menubutton với dropdown (sử dụng tk.Button để tương thích mac, popup on click)
        self.btn_start = tk.Button(
            self.btn_start_frame,
            text="Bắt đầu xử lý ▼",
            font=("Arial", 12),
            padx=10,
            pady=5,
            command=lambda: self.start_menu.post(self.btn_start.winfo_rootx(), self.btn_start.winfo_rooty() + self.btn_start.winfo_height())
        )
        self.btn_start.pack(side=tk.LEFT)
        
        # Tạo menu dropdown
        self.start_menu = tk.Menu(self.btn_start_frame, tearoff=0)
        
        # Thêm các lựa chọn vào menu
        self.start_menu.add_command(
            label="AI (Gemini)",
            command=lambda: self.start_processing_with_method("ai")
        )
        self.start_menu.add_command(
            label="Multi-stage Pipeline",
            command=lambda: self.start_processing_with_method("pipeline")
        )
        self.start_menu.add_command(
            label="Combined Confidence Fusion",
            command=lambda: self.start_processing_with_method("fusion")
        )
        self.start_menu.add_command(
            label="Ensemble Voting (Majority)",
            command=lambda: self.start_processing_with_method("ensemble_majority")
        )
        self.start_menu.add_command(
            label="Ancient Text Background Removal",
            command=lambda: self.start_processing_with_method("ancient_text")
        )
        
        # Nút Hủy (chỉ hiển thị khi đã chọn ảnh)
        self.btn_cancel = tk.Button(self.action_frame, text="Hủy", command=self.cancel_selection,
                                   font=("Arial", 12), bg="#9E9E9E", fg="white", padx=30, pady=10)
        self.btn_cancel.pack_forget()  # Ban đầu ẩn
        
        self.btn_accept = tk.Button(self.action_frame, text="Lưu Kết Quả", command=self.accept_image,
                              font=("Arial", 12, "bold"), bg="#2196F3", fg="white", width=15, height=2)
        self.btn_accept.pack_forget()
        
        # Nút Dừng (chỉ hiển thị khi đang xử lý)
        self.btn_stop = tk.Button(self.action_frame, text="Dừng", command=self.stop_processing,
                                  font=("Arial", 12, "bold"), bg="#E91E63", fg="white", width=15, height=2)
        # Ban đầu ẩn nút
        self.btn_stop.pack_forget()
        
        self.btn_close = tk.Button(self.action_frame, text="Đóng", command=self.close_app,
                             font=("Arial", 12, "bold"), bg="#f44336", fg="white", width=15, height=2)
        self.btn_close.pack(side=tk.RIGHT, padx=10)
    
    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.JPG *.JPEG *.PNG *.BMP")]
        )
        
        if file_path:
            self.current_input_path = file_path
            self.status_label.config(text=f"Đã chọn: {os.path.basename(file_path)}")
            
            # Hiển thị ảnh gốc ngay lập tức
            try:
                original = Image.open(file_path)
                self.original_img = original
                self.original_viewer.set_image(original)
                
                # Reset ảnh đã xử lý
                self.processed_img = None
                self.processed_path = None
                self.gemini_enhanced_path = None
                self.boosted_img = None
                self.boosted_path = None
                self.processed_viewer.set_image(None)
                
                # Hiển thị nút Bắt đầu xử lý và Hủy
                self.btn_start_frame.pack(side=tk.LEFT, padx=10)
                self.btn_cancel.pack(side=tk.LEFT, padx=10)
                
            except Exception as e:
                messagebox.showerror("Lỗi", f"Không thể đọc ảnh:\n{str(e)}")
                return
    
    def start_processing_with_method(self, method: str):
        """Bắt đầu xử lý ảnh với phương pháp đã chọn
        
        Args:
            method: "ai", "pipeline", hoặc "fusion"
        """
        if self.current_input_path is None:
            messagebox.showwarning("Cảnh báo", "Chưa chọn ảnh. Vui lòng chọn ảnh trước.")
            return
        
        self.processing_method = method
        print(f"[DEBUG] Set processing_method = {method}")
        
        # Cập nhật use_ai_enhance cho tương thích ngược
        if method == "ai":
            self.use_ai_enhance = True
        elif method == "pipeline":
            self.use_ai_enhance = False
        # method == "fusion" không cần set use_ai_enhance
        
        # Ẩn nút Bắt đầu xử lý, Hủy, và Lưu Kết Quả
        self.btn_start_frame.pack_forget()
        self.btn_cancel.pack_forget()
        if hasattr(self, 'btn_accept'):
            self.btn_accept.pack_forget()
        
        # Cập nhật status
        method_texts = {
            "ai": "AI (Gemini)",
            "pipeline": "Multi-stage Pipeline",
            "fusion": "Combined Confidence Fusion",
            "ensemble_majority": "Ensemble Voting (Majority)",
            "ancient_text": "Ancient Text Background Removal"
        }
        method_text = method_texts.get(method, "Unknown")
        self.status_label.config(text=f"Đang xử lý với: {method_text}")
        
        # Bắt đầu xử lý
        self.process_image_async()
    
    def start_processing(self):
        """Bắt đầu xử lý ảnh - method cũ để tương thích"""
        # Method này không còn được dùng, nhưng giữ lại để tránh lỗi
        pass
    
    def cancel_selection(self):
        """Hủy chọn ảnh và reset về trạng thái ban đầu"""
        # Xóa path ảnh
        self.current_input_path = None
        self.original_img = None
        self.processed_img = None
        self.processed_path = None
        self.gemini_enhanced_path = None
        self.boosted_img = None
        self.boosted_path = None
        
        # Reset UI
        self.status_label.config(text="Chưa chọn ảnh")
        self.original_viewer.set_image(None)
        self.processed_viewer.set_image(None)
        self.progress_status_label.config(text="")
        self.cleanup_temp_files()
        
        # Ẩn nút Bắt đầu xử lý, Hủy, và Lưu
        self.btn_start_frame.pack_forget()
        self.btn_cancel.pack_forget()
        if hasattr(self, 'btn_accept'):
            self.btn_accept.pack_forget()
    
    def create_tooltip(self, widget, text):
        """Tạo tooltip cho widget"""
        def on_enter(event):
            tooltip = tk.Toplevel()
            tooltip.wm_overrideredirect(True)
            tooltip.wm_geometry(f"+{event.x_root+10}+{event.y_root+10}")
            label = tk.Label(tooltip, text=text, background="#ffffe0", 
                           relief=tk.SOLID, borderwidth=1, font=("Arial", 9),
                           wraplength=300, justify=tk.LEFT)
            label.pack()
            widget.tooltip = tooltip
        
        def on_leave(event):
            if hasattr(widget, 'tooltip'):
                widget.tooltip.destroy()
                del widget.tooltip
        
        widget.bind('<Enter>', on_enter)
        widget.bind('<Leave>', on_leave)
    
    def open_settings(self):
        """Mở cửa sổ cài đặt"""
        settings_window = tk.Toplevel(self.root)
        settings_window.title("Cài đặt")
        settings_window.geometry("500x750")
        settings_window.resizable(True, True)  # Cho phép resize để có thể cuộn
        
        # Làm cho cửa sổ luôn nằm trên cửa sổ chính nhưng không block tương tác
        settings_window.transient(self.root)
        # Không dùng grab_set() để cho phép tương tác với cửa sổ chính
        
        # Lưu giá trị ban đầu để có thể restore nếu không lưu
        original_edge_threshold = self.edge_threshold
        original_fill_strength = self.fill_strength
        original_boost_threshold = self.boost_threshold
        original_boost_strength = self.boost_strength
        original_sharpen_strength = self.sharpen_strength
        original_model = self.model
        original_api_key = self.api_key
        original_enhance_prompt = self.custom_enhance_prompt
        
        # Tạo Canvas và Scrollbar để có thể cuộn
        canvas = tk.Canvas(settings_window, highlightthickness=0)
        scrollbar = tk.Scrollbar(settings_window, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas)
        
        # Cấu hình scrollable_frame để cuộn được
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        # Tạo window trong canvas để chứa scrollable_frame
        canvas_frame = canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        
        # Cấu hình canvas để resize với scrollable_frame
        def configure_canvas_width(event):
            canvas_width = event.width
            canvas.itemconfig(canvas_frame, width=canvas_width)
        
        canvas.bind('<Configure>', configure_canvas_width)
        
        # Cấu hình scrollbar
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Pack canvas và scrollbar
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Bind mouse wheel để cuộn (hỗ trợ cả Windows và Linux)
        def on_mousewheel(event):
            # Windows
            if hasattr(event, 'delta'):
                canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
            # Linux
            elif event.num == 4:
                canvas.yview_scroll(-1, "units")
            elif event.num == 5:
                canvas.yview_scroll(1, "units")
        
        # Bind cho Windows (chỉ bind cho canvas và scrollable_frame)
        canvas.bind("<MouseWheel>", on_mousewheel)
        scrollable_frame.bind("<MouseWheel>", on_mousewheel)
        # Bind cho Linux
        canvas.bind("<Button-4>", on_mousewheel)
        canvas.bind("<Button-5>", on_mousewheel)
        scrollable_frame.bind("<Button-4>", on_mousewheel)
        scrollable_frame.bind("<Button-5>", on_mousewheel)
        
        # Frame chứa nội dung (đặt trong scrollable_frame)
        content_frame = tk.Frame(scrollable_frame, padx=20, pady=20)
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Loading indicator cho re-render
        rerender_status_frame = tk.Frame(content_frame)
        rerender_status_frame.pack(fill=tk.X, pady=(0, 10))
        
        rerender_status_label = tk.Label(rerender_status_frame, text="", 
                                        font=("Arial", 9), fg="#2196F3")
        rerender_status_label.pack()
        
        rerender_progress = ttk.Progressbar(rerender_status_frame, mode='indeterminate', length=200)
        rerender_progress.pack(pady=(5, 0))
        rerender_progress.pack_forget()  # Ban đầu ẩn
        
        # Hàm để enable/disable tất cả slider
        def set_sliders_state(state):
            """Enable hoặc disable tất cả slider"""
            self.edge_threshold_scale.config(state=state)
            self.fill_strength_scale.config(state=state)
            self.boost_threshold_scale.config(state=state)
            self.boost_strength_scale.config(state=state)
            self.sharpen_strength_scale.config(state=state)
        
        # Hàm để re-render với ngưỡng hiện tại từ slider
        def trigger_rerender():
            """Re-render ảnh với các ngưỡng hiện tại từ slider"""
            # Chỉ re-render khi dùng AI và đã có ảnh enhance
            if self.use_ai_enhance:
                if self.gemini_enhanced_path is None or not os.path.exists(self.gemini_enhanced_path):
                    return  # Chưa có ảnh đã enhance, không re-render
            else:
                # Khi dùng pipeline, cần re-render từ đầu (không có cached enhanced image)
                # Nhưng để tránh tốn thời gian, có thể bỏ qua re-render tự động
                return  # Không tự động re-render khi dùng pipeline
            
            if self.processing:
                return  # Đang xử lý, không re-render
            
            if self.rerendering:
                return  # Đang re-render, không re-render tiếp
            
            if self.current_input_path is None:
                return  # Chưa có ảnh gốc
            
            # Set flag và disable slider
            self.rerendering = True
            set_sliders_state(tk.DISABLED)
            
            # Hiển thị loading
            rerender_status_label.config(text="Đang render lại ảnh...")
            rerender_progress.pack(pady=(5, 0))
            rerender_progress.start()
            
            # Lấy giá trị từ slider
            temp_edge_threshold = int(self.edge_threshold_scale.get())
            temp_fill_strength = float(self.fill_strength_scale.get())
            temp_boost_threshold = int(self.boost_threshold_scale.get())
            temp_boost_strength = float(self.boost_strength_scale.get())
            temp_sharpen_strength = float(self.sharpen_strength_scale.get())
            
            # Re-render trong thread riêng
            def rerender():
                try:
                    original, processed, processed_path, _, boosted_img, boosted_path, temp_files = process_image(
                        self.current_input_path,
                        self.api_key,
                        self.model,
                        status_callback=None,
                        edge_threshold=temp_edge_threshold,
                        fill_strength=temp_fill_strength,
                        boost_threshold=temp_boost_threshold,
                        boost_strength=temp_boost_strength,
                        sharpen_strength=temp_sharpen_strength,
                        gemini_enhanced_path=self.gemini_enhanced_path,
                        custom_enhance_prompt=self.custom_enhance_prompt,
                        use_ai_enhance=self.use_ai_enhance,
                    )
                    
                    # Lưu ảnh boosted
                    if boosted_img and boosted_path:
                        self.boosted_img = boosted_img
                        self.boosted_path = boosted_path
                    
                    # Cập nhật UI trong main thread
                    def update_ui():
                        # Ẩn loading
                        rerender_progress.stop()
                        rerender_progress.pack_forget()
                        rerender_status_label.config(text="")
                        
                        # Enable lại slider
                        set_sliders_state(tk.NORMAL)
                        self.rerendering = False
                        
                        # Cập nhật ảnh
                        if original and processed:
                            self.processed_viewer.set_image(processed)
                        for p in temp_files:
                            self.add_temp_file(p)
                    
                    self.root.after(0, update_ui)
                except Exception as e:
                    print(f"Loi khi re-render: {e}")
                    # Cập nhật UI trong main thread để ẩn loading
                    def update_ui_error():
                        rerender_progress.stop()
                        rerender_progress.pack_forget()
                        rerender_status_label.config(text="")
                        set_sliders_state(tk.NORMAL)
                        self.rerendering = False
                    self.root.after(0, update_ui_error)
            
            thread = threading.Thread(target=rerender)
            thread.daemon = True
            thread.start()
        
        # Hàm restore về giá trị ban đầu
        def restore_original_values():
            """Khôi phục về giá trị ban đầu và re-render"""
            self.edge_threshold_scale.set(original_edge_threshold)
            self.fill_strength_scale.set(original_fill_strength)
            self.boost_threshold_scale.set(original_boost_threshold)
            self.boost_strength_scale.set(original_boost_strength)
            self.sharpen_strength_scale.set(original_sharpen_strength)
            self.model_combobox.set(original_model)
            self.api_key_entry.delete(0, tk.END)
            self.api_key_entry.insert(0, original_api_key)
            self.enhance_prompt_text.delete("1.0", tk.END)
            self.enhance_prompt_text.insert(tk.END, original_enhance_prompt or "")
            
            # Cập nhật labels
            self.edge_threshold_value.config(text=str(original_edge_threshold))
            self.fill_strength_value.config(text=f"{original_fill_strength:.2f}")
            self.boost_threshold_value.config(text=str(original_boost_threshold))
            self.boost_strength_value.config(text=f"{original_boost_strength:.1f}")
            self.sharpen_strength_value.config(text=f"{original_sharpen_strength:.1f}")
            self.custom_enhance_prompt = original_enhance_prompt
            
            # Restore và re-render với giá trị cũ (chỉ nếu không đang re-render)
            self.edge_threshold = original_edge_threshold
            self.fill_strength = original_fill_strength
            self.boost_threshold = original_boost_threshold
            self.boost_strength = original_boost_strength
            self.sharpen_strength = original_sharpen_strength
            
            # Chỉ re-render nếu không đang re-render
            if not self.rerendering:
                trigger_rerender()
        
        # Bind event khi đóng cửa sổ (không lưu)
        def on_closing():
            # Nếu đang re-render, reset flag và enable slider
            if self.rerendering:
                rerender_progress.stop()
                rerender_progress.pack_forget()
                rerender_status_label.config(text="")
                set_sliders_state(tk.NORMAL)
                self.rerendering = False
            
            restore_original_values()
            settings_window.destroy()
        
        settings_window.protocol("WM_DELETE_WINDOW", on_closing)
        
        # Label và Entry cho API key
        api_key_label = tk.Label(content_frame, text="Google Gemini API Key:", 
                                font=("Arial", 10, "bold"))
        api_key_label.pack(anchor=tk.W, pady=(0, 5))
        
        # Entry để nhập API key
        api_key_frame = tk.Frame(content_frame)
        api_key_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.api_key_entry = tk.Entry(api_key_frame, font=("Arial", 10), show="*", width=50)
        self.api_key_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.api_key_entry.insert(0, self.api_key)
        
        # Nút hiển thị/ẩn API key
        api_key_visible = [False]  # Dùng list để có thể thay đổi trong nested function
        
        def toggle_visibility():
            """Chuyển đổi hiển thị/ẩn API key"""
            if api_key_visible[0]:
                self.api_key_entry.config(show="*")
                btn_show.config(text="Hien")
                api_key_visible[0] = False
            else:
                self.api_key_entry.config(show="")
                btn_show.config(text="An")
                api_key_visible[0] = True
        
        btn_show = tk.Button(api_key_frame, text="Hien", command=toggle_visibility,
                            font=("Arial", 9), width=5, bg="#f0f0f0")
        btn_show.pack(side=tk.LEFT, padx=(5, 0))
        
        # Label và Combobox cho Model
        model_label = tk.Label(content_frame, text="Gemini Model:", 
                              font=("Arial", 10, "bold"))
        model_label.pack(anchor=tk.W, pady=(10, 5))
        
        # Danh sách các model có sẵn
        model_options = [
            "enterprise/gemini-3.1-image-1k",
            "enterprise/gemini-2.5-flash-image",
            "enterprise/gemini-2.5-pro-image"
        ]
        
        model_frame = tk.Frame(content_frame)
        model_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.model_combobox = ttk.Combobox(model_frame, values=model_options, 
                                           font=("Arial", 10), state="readonly", width=47)
        self.model_combobox.pack(side=tk.LEFT, fill=tk.X, expand=True)
        # Set giá trị hiện tại
        if self.model in model_options:
            self.model_combobox.set(self.model)
        else:
            self.model_combobox.set(model_options[0])
        
        # Separator
        separator1 = tk.Frame(content_frame, height=2, bg="gray")
        separator1.pack(fill=tk.X, pady=(10, 10))

        # Prompt tăng cường tùy chỉnh
        prompt_label = tk.Label(content_frame, text="Bổ sung thêm yêu cầu cho AI (để trống dùng prompt mặc định):", 
                                font=("Arial", 10, "bold"))
        prompt_label.pack(anchor=tk.W, pady=(0, 5))

        prompt_frame = tk.Frame(content_frame)
        prompt_frame.pack(fill=tk.X, pady=(0, 10))

        self.enhance_prompt_text = tk.Text(prompt_frame, height=3, font=("Arial", 10), wrap=tk.WORD)
        self.enhance_prompt_text.pack(fill=tk.X, expand=True)
        self.enhance_prompt_text.insert(tk.END, self.custom_enhance_prompt or "")
        
        # Label cho phần Nhận diện góc
        edge_label = tk.Label(content_frame, text="Nhận diện góc (detect_edges_and_fill_strokes):", 
                             font=("Arial", 10, "bold"))
        edge_label.pack(anchor=tk.W, pady=(0, 5))
        
        # Edge Threshold
        edge_threshold_label_frame = tk.Frame(content_frame)
        edge_threshold_label_frame.pack(anchor=tk.W, pady=(5, 2), fill=tk.X)
        
        edge_threshold_label = tk.Label(edge_threshold_label_frame, text="Edge Threshold (0-255):", 
                                       font=("Arial", 9))
        edge_threshold_label.pack(side=tk.LEFT)
        
        edge_threshold_info = tk.Button(edge_threshold_label_frame, text="ℹ️", 
                                       font=("Arial", 10), width=2, height=1,
                                       relief=tk.FLAT, bg="#f0f0f0", cursor="hand2")
        edge_threshold_info.pack(side=tk.LEFT, padx=(5, 0))
        self.create_tooltip(edge_threshold_info, 
                           "Ngưỡng để xác định cạnh của chữ. Giá trị càng cao, càng nhiều vùng được coi là cạnh và được fill đen. Phạm vi: 0-255. Giá trị mặc định: 60")
        
        edge_threshold_frame = tk.Frame(content_frame)
        edge_threshold_frame.pack(fill=tk.X, pady=(0, 5))
        
        self.edge_threshold_scale = tk.Scale(edge_threshold_frame, from_=0, to=255, 
                                            orient=tk.HORIZONTAL, length=400,
                                            font=("Arial", 9))
        self.edge_threshold_scale.set(self.edge_threshold)
        self.edge_threshold_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.edge_threshold_value = tk.Label(edge_threshold_frame, text=str(self.edge_threshold), 
                                            font=("Arial", 9), width=5)
        self.edge_threshold_value.pack(side=tk.LEFT, padx=(5, 0))
        
        def update_edge_threshold_label(val):
            self.edge_threshold_value.config(text=str(int(float(val))))
        
        def on_edge_threshold_release(event):
            """Khi thả slider, tự động re-render"""
            update_edge_threshold_label(self.edge_threshold_scale.get())
            trigger_rerender()
        
        self.edge_threshold_scale.config(command=update_edge_threshold_label)
        self.edge_threshold_scale.bind("<ButtonRelease-1>", on_edge_threshold_release)
        
        # Fill Strength
        fill_strength_label_frame = tk.Frame(content_frame)
        fill_strength_label_frame.pack(anchor=tk.W, pady=(5, 2), fill=tk.X)
        
        fill_strength_label = tk.Label(fill_strength_label_frame, text="Fill Strength (0.0-1.0):", 
                                      font=("Arial", 9))
        fill_strength_label.pack(side=tk.LEFT)
        
        fill_strength_info = tk.Button(fill_strength_label_frame, text="ℹ️", 
                                      font=("Arial", 10), width=2, height=1,
                                      relief=tk.FLAT, bg="#f0f0f0", cursor="hand2")
        fill_strength_info.pack(side=tk.LEFT, padx=(5, 0))
        self.create_tooltip(fill_strength_info, 
                           "Độ mạnh của việc fill nét chữ. Giá trị càng cao, các vùng cạnh càng được đẩy mạnh về màu đen (0). Phạm vi: 0.0-1.0. Giá trị 1.0 = đen hoàn toàn, 0.0 = giữ nguyên. Giá trị mặc định: 0.2")
        
        fill_strength_frame = tk.Frame(content_frame)
        fill_strength_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.fill_strength_scale = tk.Scale(fill_strength_frame, from_=0.0, to=1.0, 
                                           orient=tk.HORIZONTAL, length=400,
                                           resolution=0.01, font=("Arial", 9))
        self.fill_strength_scale.set(self.fill_strength)
        self.fill_strength_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.fill_strength_value = tk.Label(fill_strength_frame, text=f"{self.fill_strength:.2f}", 
                                           font=("Arial", 9), width=5)
        self.fill_strength_value.pack(side=tk.LEFT, padx=(5, 0))
        
        def update_fill_strength_label(val):
            self.fill_strength_value.config(text=f"{float(val):.2f}")
        
        def on_fill_strength_release(event):
            """Khi thả slider, tự động re-render"""
            update_fill_strength_label(self.fill_strength_scale.get())
            trigger_rerender()
        
        self.fill_strength_scale.config(command=update_fill_strength_label)
        self.fill_strength_scale.bind("<ButtonRelease-1>", on_fill_strength_release)
        
        # Separator
        separator2 = tk.Frame(content_frame, height=2, bg="gray")
        separator2.pack(fill=tk.X, pady=(10, 10))
        
        # Label cho phần Boost đen
        boost_label = tk.Label(content_frame, text="Boost đen (boost_gray_to_black):", 
                              font=("Arial", 10, "bold"))
        boost_label.pack(anchor=tk.W, pady=(0, 5))
        
        # Boost Threshold
        boost_threshold_label_frame = tk.Frame(content_frame)
        boost_threshold_label_frame.pack(anchor=tk.W, pady=(5, 2), fill=tk.X)
        
        boost_threshold_label = tk.Label(boost_threshold_label_frame, text="Boost Threshold (0-255):", 
                                        font=("Arial", 9))
        boost_threshold_label.pack(side=tk.LEFT)
        
        boost_threshold_info = tk.Button(boost_threshold_label_frame, text="ℹ️", 
                                        font=("Arial", 10), width=2, height=1,
                                        relief=tk.FLAT, bg="#f0f0f0", cursor="hand2")
        boost_threshold_info.pack(side=tk.LEFT, padx=(5, 0))
        self.create_tooltip(boost_threshold_info, 
                           "Ngưỡng để xác định vùng xám đen cần được boost. Các pixel có độ sáng dưới ngưỡng này sẽ được đẩy về màu đen. Giá trị càng cao, càng nhiều vùng xám được coi là 'đen' và được boost. Phạm vi: 0-255. Giá trị mặc định: 160")
        
        boost_threshold_frame = tk.Frame(content_frame)
        boost_threshold_frame.pack(fill=tk.X, pady=(0, 5))
        
        self.boost_threshold_scale = tk.Scale(boost_threshold_frame, from_=0, to=255, 
                                             orient=tk.HORIZONTAL, length=400,
                                             font=("Arial", 9))
        self.boost_threshold_scale.set(self.boost_threshold)
        self.boost_threshold_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.boost_threshold_value = tk.Label(boost_threshold_frame, text=str(self.boost_threshold), 
                                             font=("Arial", 9), width=5)
        self.boost_threshold_value.pack(side=tk.LEFT, padx=(5, 0))
        
        def update_boost_threshold_label(val):
            self.boost_threshold_value.config(text=str(int(float(val))))
        
        def on_boost_threshold_release(event):
            """Khi thả slider, tự động re-render"""
            update_boost_threshold_label(self.boost_threshold_scale.get())
            trigger_rerender()
        
        self.boost_threshold_scale.config(command=update_boost_threshold_label)
        self.boost_threshold_scale.bind("<ButtonRelease-1>", on_boost_threshold_release)
        
        # Boost Strength
        boost_strength_label_frame = tk.Frame(content_frame)
        boost_strength_label_frame.pack(anchor=tk.W, pady=(5, 2), fill=tk.X)
        
        boost_strength_label = tk.Label(boost_strength_label_frame, text="Boost Strength (0.1-5.0):", 
                                       font=("Arial", 9))
        boost_strength_label.pack(side=tk.LEFT)
        
        boost_strength_info = tk.Button(boost_strength_label_frame, text="ℹ️", 
                                       font=("Arial", 10), width=2, height=1,
                                       relief=tk.FLAT, bg="#f0f0f0", cursor="hand2")
        boost_strength_info.pack(side=tk.LEFT, padx=(5, 0))
        self.create_tooltip(boost_strength_info, 
                           "Độ mạnh của việc đẩy các vùng xám đen về màu đen thuần. Giá trị càng cao, các pixel tối càng được đẩy mạnh về đen (0). Pixel càng tối thì càng bị đẩy mạnh. Phạm vi: 0.1-5.0. Giá trị mặc định: 1.0")
        
        boost_strength_frame = tk.Frame(content_frame)
        boost_strength_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.boost_strength_scale = tk.Scale(boost_strength_frame, from_=0.1, to=5.0, 
                                            orient=tk.HORIZONTAL, length=400,
                                            resolution=0.1, font=("Arial", 9))
        self.boost_strength_scale.set(self.boost_strength)
        self.boost_strength_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.boost_strength_value = tk.Label(boost_strength_frame, text=f"{self.boost_strength:.1f}", 
                                            font=("Arial", 9), width=5)
        self.boost_strength_value.pack(side=tk.LEFT, padx=(5, 0))
        
        def update_boost_strength_label(val):
            self.boost_strength_value.config(text=f"{float(val):.1f}")
        
        def on_boost_strength_release(event):
            """Khi thả slider, tự động re-render"""
            update_boost_strength_label(self.boost_strength_scale.get())
            trigger_rerender()
        
        self.boost_strength_scale.config(command=update_boost_strength_label)
        self.boost_strength_scale.bind("<ButtonRelease-1>", on_boost_strength_release)
        
        # Separator
        separator3 = tk.Frame(content_frame, height=2, bg="gray")
        separator3.pack(fill=tk.X, pady=(10, 10))
        
        # Label cho phần Làm nét (Laplacian Sharpening)
        sharpen_label = tk.Label(content_frame, text="Làm nét (Laplacian Sharpening):", 
                              font=("Arial", 10, "bold"))
        sharpen_label.pack(anchor=tk.W, pady=(0, 5))
        
        # Sharpen Strength
        sharpen_strength_label_frame = tk.Frame(content_frame)
        sharpen_strength_label_frame.pack(anchor=tk.W, pady=(5, 2), fill=tk.X)
        
        sharpen_strength_label = tk.Label(sharpen_strength_label_frame, text="Sharpen Strength (0.1-2.0):", 
                                       font=("Arial", 9))
        sharpen_strength_label.pack(side=tk.LEFT)
        
        sharpen_strength_info = tk.Button(sharpen_strength_label_frame, text="ℹ️", 
                                       font=("Arial", 10), width=2, height=1,
                                       relief=tk.FLAT, bg="#f0f0f0", cursor="hand2")
        sharpen_strength_info.pack(side=tk.LEFT, padx=(5, 0))
        self.create_tooltip(sharpen_strength_info, 
                           "Độ mạnh của việc làm nét bằng Laplacian operator. Giá trị càng cao, ảnh càng nét nhưng có thể tạo artifact. Phạm vi: 0.1-2.0. Giá trị mặc định: 0.5")
        
        sharpen_strength_frame = tk.Frame(content_frame)
        sharpen_strength_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.sharpen_strength_scale = tk.Scale(sharpen_strength_frame, from_=0.1, to=2.0, 
                                            orient=tk.HORIZONTAL, length=400,
                                            resolution=0.1, font=("Arial", 9))
        self.sharpen_strength_scale.set(self.sharpen_strength)
        self.sharpen_strength_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.sharpen_strength_value = tk.Label(sharpen_strength_frame, text=f"{self.sharpen_strength:.1f}", 
                                            font=("Arial", 9), width=5)
        self.sharpen_strength_value.pack(side=tk.LEFT, padx=(5, 0))
        
        def update_sharpen_strength_label(val):
            self.sharpen_strength_value.config(text=f"{float(val):.1f}")
        
        def on_sharpen_strength_release(event):
            """Khi thả slider, chỉ làm nét lại từ ảnh boosted"""
            update_sharpen_strength_label(self.sharpen_strength_scale.get())
            
            # Kiểm tra xem có ảnh boosted không
            if self.boosted_img is None:
                # Nếu không có, re-render toàn bộ
                trigger_rerender()
                return
            
            # Nếu đang re-render, không làm gì
            if self.rerendering:
                return
            
            # Set flag và disable slider
            self.rerendering = True
            set_sliders_state(tk.DISABLED)
            
            # Hiển thị loading
            rerender_status_label.config(text="Đang làm nét lại ảnh...")
            rerender_progress.pack(pady=(5, 0))
            rerender_progress.start()
            
            # Lấy giá trị sharpen_strength từ slider
            temp_sharpen_strength = float(self.sharpen_strength_scale.get())
            
            # Làm nét lại trong thread riêng
            def resharpen():
                try:
                    # Làm nét lại từ ảnh boosted
                    sharpened_img = sharpen_image(self.boosted_img, strength=temp_sharpen_strength, radius=1.0, threshold=3)
                    
                    # Lưu ảnh đã làm nét
                    if self.boosted_path:
                        root, ext = os.path.splitext(self.boosted_path)
                        sharpened_path = f"{root}_sharpened{ext or '.png'}"
                        sharpened_img.save(sharpened_path, quality=95)
                    else:
                        sharpened_path = None
                    
                    # Cập nhật UI trong main thread
                    def update_ui():
                        # Ẩn loading
                        rerender_progress.stop()
                        rerender_progress.pack_forget()
                        rerender_status_label.config(text="")
                        
                        # Enable lại slider
                        set_sliders_state(tk.NORMAL)
                        self.rerendering = False
                        
                        # Cập nhật ảnh
                        if sharpened_img:
                            self.processed_img = sharpened_img
                            self.processed_path = sharpened_path
                            self.processed_viewer.set_image(sharpened_img)
                        # Thu gom file tạm mới tạo
                        if sharpened_path:
                            self.add_temp_file(sharpened_path)
                    
                    self.root.after(0, update_ui)
                except Exception as e:
                    print(f"Loi khi lam net lai: {e}")
                    # Cập nhật UI trong main thread để ẩn loading
                    def update_ui_error():
                        rerender_progress.stop()
                        rerender_progress.pack_forget()
                        rerender_status_label.config(text="")
                        set_sliders_state(tk.NORMAL)
                        self.rerendering = False
                    self.root.after(0, update_ui_error)
            
            thread = threading.Thread(target=resharpen)
            thread.daemon = True
            thread.start()
        
        self.sharpen_strength_scale.config(command=update_sharpen_strength_label)
        self.sharpen_strength_scale.bind("<ButtonRelease-1>", on_sharpen_strength_release)
        
        # Frame chứa nút
        button_frame = tk.Frame(content_frame)
        button_frame.pack(fill=tk.X, pady=(10, 0))
        
        # Nút Khôi phục mặc định
        btn_reset = tk.Button(button_frame, text="Khôi phục mặc định", 
                             command=lambda: self.reset_to_defaults(settings_window),
                             font=("Arial", 10), bg="#FF9800", fg="white", padx=15, pady=5)
        btn_reset.pack(side=tk.LEFT, padx=(0, 10))
        
        # Nút Lưu
        btn_save = tk.Button(button_frame, text="Lưu", command=lambda: self.save_settings(settings_window),
                            font=("Arial", 11), bg="#4CAF50", fg="white", padx=20, pady=5)
        btn_save.pack(side=tk.LEFT, padx=(0, 10))
        
        # Nút Hủy
        btn_cancel = tk.Button(button_frame, text="Hủy", command=settings_window.destroy,
                              font=("Arial", 11), bg="#9E9E9E", fg="white", padx=20, pady=5)
        btn_cancel.pack(side=tk.LEFT)
    
    def reset_to_defaults(self, settings_window):
        """Khôi phục về giá trị mặc định"""
        # Reset API key entry (giữ nguyên giá trị hiện tại, không reset)
        # Reset model
        self.model_combobox.set(self.default_model)
        
        # Reset các ngưỡng
        self.edge_threshold_scale.set(self.default_edge_threshold)
        self.fill_strength_scale.set(self.default_fill_strength)
        self.boost_threshold_scale.set(self.default_boost_threshold)
        self.boost_strength_scale.set(self.default_boost_strength)
        self.sharpen_strength_scale.set(self.default_sharpen_strength)
        self.enhance_prompt_text.delete("1.0", tk.END)
        self.enhance_prompt_text.insert(tk.END, self.default_enhance_prompt)
        
        # Cập nhật labels
        self.edge_threshold_value.config(text=str(self.default_edge_threshold))
        self.fill_strength_value.config(text=f"{self.default_fill_strength:.2f}")
        self.boost_threshold_value.config(text=str(self.default_boost_threshold))
        self.boost_strength_value.config(text=f"{self.default_boost_strength:.1f}")
        self.sharpen_strength_value.config(text=f"{self.default_sharpen_strength:.1f}")
        self.edge_threshold = self.default_edge_threshold
        self.fill_strength = self.default_fill_strength
        self.boost_threshold = self.default_boost_threshold
        self.boost_strength = self.default_boost_strength
        self.sharpen_strength = self.default_sharpen_strength
        self.custom_enhance_prompt = self.default_enhance_prompt
        self.write_settings()
    
    def save_settings(self, settings_window):
        """Lưu cài đặt"""
        new_api_key = self.api_key_entry.get().strip()
        new_model = self.model_combobox.get().strip()
        new_edge_threshold = int(self.edge_threshold_scale.get())
        new_fill_strength = float(self.fill_strength_scale.get())
        new_boost_threshold = int(self.boost_threshold_scale.get())
        new_boost_strength = float(self.boost_strength_scale.get())
        new_sharpen_strength = float(self.sharpen_strength_scale.get())
        new_enhance_prompt = self.enhance_prompt_text.get("1.0", tk.END).strip()
        
        if not new_api_key:
            messagebox.showwarning("Cảnh báo", "API key không được để trống!")
            return
        
        if not new_model:
            messagebox.showwarning("Cảnh báo", "Model không được để trống!")
            return
        
        # Cập nhật API key, model và các ngưỡng
        self.api_key = new_api_key
        self.model = new_model
        self.edge_threshold = new_edge_threshold
        self.fill_strength = new_fill_strength
        self.boost_threshold = new_boost_threshold
        self.boost_strength = new_boost_strength
        self.sharpen_strength = new_sharpen_strength
        self.custom_enhance_prompt = new_enhance_prompt
        self.write_settings()
        
        # Đóng cửa sổ cài đặt (không hiển thị thông báo)
        settings_window.destroy()
    
    def stop_processing(self):
        """Dừng quá trình xử lý"""
        if self.processing:
            self.should_stop = True
            self.status_label.config(text="Đang dừng...")
    
    def process_image_async(self):
        """Xử lý ảnh trong thread riêng để không block UI"""
        if self.processing:
            messagebox.showwarning("Cảnh báo", "Đang xử lý ảnh khác. Vui lòng đợi...")
            return
        
        self.processing = True
        self.should_stop = False
        self.progress.start()
        self.progress_status_label.config(text="Bat dau xu ly...")
        self.status_label.config(text="Đang xử lý ảnh...")
        
        # Hiển thị nút Dừng
        self.btn_stop.pack(side=tk.LEFT, padx=10)
        
        # Disable nút chọn ảnh
        self.disable_select_button()
        
        def process():
            try:
                # Callback để cập nhật trạng thái
                def update_status(message):
                    self.root.after(0, lambda: self.progress_status_label.config(text=message))
                
                # Callback để kiểm tra có nên dừng không
                def should_stop():
                    return self.should_stop
                
                # Lấy mask trước khi tiếp tục (Hỗ trợ vẽ mask trên cả 2 panel)
                mask_pil_orig = self.original_viewer.get_mask()
                mask_pil_proc = self.processed_viewer.get_mask()
                
                mask_pil = None
                if mask_pil_proc is not None and mask_pil_proc.getbbox() is not None:
                    mask_pil = mask_pil_proc
                    # Resize mask của preview_viewer về đúng kích thước của original_input (nếu cần)
                    original_input = Image.open(self.current_input_path)
                    if mask_pil.size != original_input.size:
                        mask_pil = mask_pil.resize(original_input.size, Image.NEAREST)
                elif mask_pil_orig is not None and mask_pil_orig.getbbox() is not None:
                    mask_pil = mask_pil_orig
                
                has_mask = mask_pil is not None and mask_pil.getbbox() is not None
                
                # Load ảnh gốc đầy đủ (luôn cần cho trường hợp không có mask)
                original_input = Image.open(self.current_input_path)
                if original_input.mode != 'RGB':
                    original_input = original_input.convert('RGB')
                
                target_input_path = self.current_input_path
                base_for_paste = None   # Ảnh nền để ghép kết quả vào
                original_crop_base = None
                bbox = None
                
                if has_mask:
                    update_status("Dang trich xuat vung da chon...")
                    bbox = mask_pil.getbbox()
                    
                    # Ảnh nền để ghép kết quả (base_for_paste) sẽ là ảnh Review (để ghi đè mảng mask lên nó)
                    if self.processed_img is not None:
                        review_img = self.processed_img
                        if review_img.mode != 'RGB':
                            review_img = review_img.convert('RGB')
                        # Đảm bảo kích thước review_img khớp với mask (mask gắn với original)
                        if review_img.size != original_input.size:
                            review_img = review_img.resize(original_input.size, Image.LANCZOS)
                        base_for_paste = review_img.copy()
                    else:
                        # Fallback: chưa có ảnh review → dùng ảnh gốc
                        base_for_paste = original_input.copy()
                    
                    # QUAN TRỌNG: Ảnh đưa vào Pipeline/AI Xử Lý PHẢI là CẮT TỪ ẢNH GỐC (chưa xử lý)
                    cropped_img = original_input.crop(bbox)
                    
                    root_p, ext_p = os.path.splitext(self.current_input_path)
                    target_input_path = f"{root_p}_temp_cropped{ext_p or '.png'}"
                    cropped_img.save(target_input_path, quality=95)
                    self.add_temp_file(target_input_path)
                    original_crop_base = cropped_img
                
                # Chọn hàm xử lý dựa trên method
                print(f"[DEBUG] process_image_async: processing_method = {self.processing_method}")
                if self.processing_method == "fusion":
                    original_ret, processed, processed_path, gemini_path, boosted_img, boosted_path, temp_files = combined_confidence_fusion(
                        target_input_path,
                        self.api_key,
                        self.model,
                        status_callback=update_status,
                        edge_threshold=self.edge_threshold,
                        fill_strength=self.fill_strength,
                        boost_threshold=self.boost_threshold,
                        boost_strength=self.boost_strength,
                        sharpen_strength=self.sharpen_strength,
                        should_stop_callback=should_stop,
                        custom_enhance_prompt=self.custom_enhance_prompt,
                    )
                    if processed is None:
                        error_msg = "Lỗi khi xử lý Combined Confidence Fusion."
                        print(f"[-] {error_msg}")
                        self.root.after(0, lambda: self.show_error(error_msg))
                        return
                elif self.processing_method == "ensemble_majority":
                    original_ret, processed, processed_path, gemini_path, boosted_img, boosted_path, temp_files = combined_ensemble_voting_majority(
                        target_input_path,
                        self.api_key,
                        self.model,
                        status_callback=update_status,
                        edge_threshold=self.edge_threshold,
                        fill_strength=self.fill_strength,
                        boost_threshold=self.boost_threshold,
                        boost_strength=self.boost_strength,
                        sharpen_strength=self.sharpen_strength,
                        should_stop_callback=should_stop,
                        custom_enhance_prompt=self.custom_enhance_prompt,
                    )
                    if processed is None:
                        error_msg = "Lỗi khi xử lý Ensemble Voting (Majority)."
                        print(f"[-] {error_msg}")
                        self.root.after(0, lambda: self.show_error(error_msg))
                        return
                elif self.processing_method == "ancient_text":
                    original_ret, processed, processed_path, gemini_path, boosted_img, boosted_path, temp_files = ancient_text_background_removal(
                        target_input_path,
                        self.api_key,
                        self.model,
                        status_callback=update_status,
                        edge_threshold=self.edge_threshold,
                        fill_strength=self.fill_strength,
                        boost_threshold=self.boost_threshold,
                        boost_strength=self.boost_strength,
                        sharpen_strength=self.sharpen_strength,
                        should_stop_callback=should_stop,
                        custom_enhance_prompt=self.custom_enhance_prompt,
                    )
                    if processed is None:
                        error_msg = "Lỗi khi xử lý Ancient Text Background Removal."
                        print(f"[-] {error_msg}")
                        self.root.after(0, lambda: self.show_error(error_msg))
                        return
                else:
                    original_ret, processed, processed_path, gemini_path, boosted_img, boosted_path, temp_files = process_image(
                        target_input_path,
                        self.api_key,
                        self.model,
                        status_callback=update_status,
                        edge_threshold=self.edge_threshold,
                        fill_strength=self.fill_strength,
                        boost_threshold=self.boost_threshold,
                        boost_strength=self.boost_strength,
                        sharpen_strength=self.sharpen_strength,
                        should_stop_callback=should_stop,
                        custom_enhance_prompt=self.custom_enhance_prompt,
                        use_ai_enhance=self.use_ai_enhance,
                        is_mask_region=has_mask,
                    )
                
                if self.should_stop:
                    self.root.after(0, lambda: self.update_images(None, None, None))
                    return

                # Nếu có mask: ghép kết quả vùng mask vào bản sao ảnh gốc đầy đủ
                if has_mask and processed is not None:
                    update_status("Dang ghep vung xu ly voi anh goc...")
                    
                    # Resize mask crop theo size processed để blend chính xác
                    cropped_mask_full = mask_pil.crop(bbox)
                    mask_resized = cropped_mask_full.resize(processed.size, Image.LANCZOS).convert("L")
                    
                    # Resize ảnh review crop theo size processed để blend chính xác
                    original_crop_resized = original_crop_base.resize(processed.size, Image.LANCZOS)
                    
                    # Blend ở độ phân giải cao
                    blended_high_res = Image.composite(processed, original_crop_resized, mask_resized)
                    
                    # Downscale về kích thước bbox gốc
                    w_orig = bbox[2] - bbox[0]
                    h_orig = bbox[3] - bbox[1]
                    blended_downscaled = blended_high_res.resize((w_orig, h_orig), Image.LANCZOS)
                    
                    # Paste vào bản sao ảnh REVIEW (panel phải), không đè lên ảnh gốc
                    final_full_img = base_for_paste  # đây là copy của processed_img hoặc fallback original
                    final_full_img.paste(blended_downscaled, (bbox[0], bbox[1]))
                    processed = final_full_img
                    
                    root_p, ext_p = os.path.splitext(self.current_input_path)
                    processed_path = f"{root_p}_masked_processed{ext_p or '.png'}"
                    processed.save(processed_path, quality=95)
                    self.add_temp_file(processed_path)
                elif not has_mask and processed is not None:
                    # Không có mask: kết quả là toàn bộ ảnh đã xử lý, không cần ghép
                    pass
                
                # Lưu đường dẫn ảnh đã enhance và ảnh boosted
                if gemini_path:
                    self.gemini_enhanced_path = gemini_path
                if boosted_img and boosted_path:
                    self.boosted_img = boosted_img
                    self.boosted_path = boosted_path
                for p in temp_files:
                    self.add_temp_file(p)
                
                # Nếu không có mask (chạy Enhance lần đầu), cập nhật panel trái thành ảnh trang sách đã crop 
                # để đồng bộ tọa độ với panel phải cho các lần masking sau.
                # Nếu đang masking, giữ nguyên panel trái hiện tại.
                final_original_for_viewer = original_ret if not has_mask else None
                self.root.after(0, self.update_images, final_original_for_viewer, processed, processed_path)
            except Exception as e:
                if not self.should_stop:
                    self.root.after(0, self.show_error, str(e))
                else:
                    self.root.after(0, lambda: self.update_images(None, None, None))
            finally:
                self.processing = False
        
        thread = threading.Thread(target=process)
        thread.daemon = True
        thread.start()
    
    def update_images(self, original, processed, processed_path):
        """Cập nhật ảnh hiển thị"""
        self.progress.stop()
        self.progress_status_label.config(text="")
        
        # Lưu trạng thái should_stop trước khi reset
        was_stopped = self.should_stop
        
        self.processing = False
        self.should_stop = False
        
        # Ẩn nút Dừng
        self.btn_stop.pack_forget()
        
        if original is None or processed is None:
            if was_stopped:
                self.status_label.config(text="Đã dừng quá trình xử lý")
            else:
                messagebox.showerror("Lỗi", "Không thể xử lý ảnh. Vui lòng thử lại.")
                self.status_label.config(text="Lỗi khi xử lý ảnh")
            self.cleanup_temp_files()
            # Luôn hiện lại nút điều khiển khi có lỗi/dừng
            if self.current_input_path and self.original_img:
                self.btn_start_frame.pack(side=tk.LEFT, padx=10)
                self.btn_cancel.pack(side=tk.LEFT, padx=10)
                if self.processed_img is not None and hasattr(self, 'btn_accept'):
                    self.btn_accept.pack(side=tk.LEFT, padx=10)
            self.enable_select_button()
            return
        
        # ── ĐỒNG BỘ PANEL TRÁI VỚI PANEL PHẢI ──────────────────────
        # Nếu original được cung cấp (ví dụ là ảnh đã crop paper), 
        # ta cập nhật panel trái để người dùng masking chuẩn xác trên vùng đó.
        if original is not None:
            self.original_img = original
            self.original_viewer.set_image(original)
        # ─────────────────────────────────────────────────────────────────────

        self.processed_img = processed
        self.processed_path = processed_path
        
        # Hiển thị kết quả ở panel phải
        self.processed_viewer.set_image(processed)
        
        # Hiển thị lại nút điều khiển sau khi xử lý xong
        if self.current_input_path and self.original_img:
            self.btn_start_frame.pack(side=tk.LEFT, padx=10)
            self.btn_cancel.pack(side=tk.LEFT, padx=10)
            if self.processed_img is not None and hasattr(self, 'btn_accept'):
                self.btn_accept.pack(side=tk.LEFT, padx=10)
        
        self.status_label.config(text="Xử lý hoàn tất!")
        self.enable_select_button()
    
    def enable_select_button(self):
        """Enable lại nút chọn ảnh"""
        for widget in self.root.winfo_children():
            if isinstance(widget, tk.Frame):
                for child in widget.winfo_children():
                    if isinstance(child, tk.Button) and child.cget("text") == "Chọn ảnh":
                        child.config(state=tk.NORMAL)
    
    def disable_select_button(self):
        """Disable nút chọn ảnh"""
        for widget in self.root.winfo_children():
            if isinstance(widget, tk.Frame):
                for child in widget.winfo_children():
                    if isinstance(child, tk.Button) and child.cget("text") == "Chọn ảnh":
                        child.config(state=tk.DISABLED)
    
    def show_error(self, error_msg):
        """Hiển thị lỗi"""
        self.progress.stop()
        self.progress_status_label.config(text="")
        self.processing = False
        self.should_stop = False
        
        # Ẩn nút Dừng
        self.btn_stop.pack_forget()
        
        # Kiểm tra nếu là lỗi quota để hiển thị với tiêu đề đặc biệt
        error_str = str(error_msg)
        if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str or "quota" in error_str.lower() or "hết quota" in error_str.lower() or "Quá hạn mức" in error_str:
            messagebox.showerror(
                "Lỗi",
                "Quá hạn mức API Gemini, vui lòng kiểm tra"
            )
            self.status_label.config(text="Quá hạn mức API Gemini")
        else:
            messagebox.showerror("Lỗi", f"Lỗi khi xử lý ảnh:\n{error_msg}")
            self.status_label.config(text="Lỗi khi xử lý ảnh")
        
        # Luôn hiện lại nút điều khiển khi lỗi
        if self.current_input_path and self.original_img:
            self.btn_start_frame.pack(side=tk.LEFT, padx=10)
            self.btn_cancel.pack(side=tk.LEFT, padx=10)
            if self.processed_img is not None and hasattr(self, 'btn_accept'):
                self.btn_accept.pack(side=tk.LEFT, padx=10)
        
        # Enable lại nút chọn ảnh
        self.enable_select_button()
    
    def accept_image(self):
        """Lưu ảnh đã xử lý"""
        if self.processed_img is None or self.processed_path is None:
            messagebox.showwarning("Cảnh báo", "Chưa có ảnh để lưu. Vui lòng xử lý ảnh trước.")
            return
        
        if self.current_input_path is None:
            messagebox.showwarning("Cảnh báo", "Không tìm thấy đường dẫn file gốc.")
            return
        
        # Gợi ý tên file mới: tên cũ + "_enhance"
        root, ext = os.path.splitext(self.current_input_path)
        if not ext:
            ext = ".png"
        suggested_name = f"{os.path.basename(root)}_enhance{ext}"
        initial_dir = os.path.dirname(self.current_input_path) or os.getcwd()

        # Cho phép người dùng chọn nơi lưu
        file_path = filedialog.asksaveasfilename(
            title="Chọn nơi lưu ảnh",
            defaultextension=ext,
            initialfile=suggested_name,
            initialdir=initial_dir,
            filetypes=[
                ("Image files", "*.jpg;*.jpeg;*.png;*.bmp"),
                ("All files", "*.*"),
            ],
        )

        if not file_path:
            return
            
        def save_process():
            try:
                self.processing = True
                self.root.after(0, self.disable_select_button)
                self.root.after(0, self.progress.start)
                self.root.after(0, lambda: self.status_label.config(text="Đang xử lý xuất ảnh..."))
                
                # Lưu panel preview ra file tạm để chạy post-processing
                temp_input = file_path + "_temp.png"
                self.processed_img.save(temp_input)
                
                # Bước 1: Phóng to ảnh (scale up) x4
                self.root.after(0, lambda: self.progress_status_label.config(text="Dang upscale image (x4)..."))
                upscaled_path, upscaled_img = upscale_and_enhance_text_image(
                    input_path=temp_input,
                    scale=4
                )
                
                # Bước 2: Nhận diện góc cạnh chữ và fill đầy nét
                self.root.after(0, lambda: self.progress_status_label.config(text="Dang detect edges va fill strokes..."))
                edges_filled_path, edges_filled_img = detect_edges_and_fill_strokes(
                    input_path=upscaled_path,
                    edge_threshold=self.edge_threshold,
                    fill_strength=self.fill_strength,
                )
                
                # Bước 3: Tăng cường vùng xám đen thành đen thuần
                self.root.after(0, lambda: self.progress_status_label.config(text="Dang boost gray to black..."))
                boosted_path, boosted_img = boost_gray_to_black(
                    input_path=edges_filled_path,
                    threshold=self.boost_threshold,
                    strength=self.boost_strength,
                )
                
                # Bước 4: Làm nét ảnh
                self.root.after(0, lambda: self.progress_status_label.config(text="Dang lam net anh..."))
                sharpened_img = sharpen_image(boosted_img, strength=self.sharpen_strength, radius=1.0, threshold=3)
                
                # Lưu ảnh file đích
                sharpened_img.save(file_path, quality=95)
                
                # Dọn dẹp temp cho post-processing
                import os
                for p in [temp_input, upscaled_path, edges_filled_path, boosted_path]:
                    if os.path.exists(p):
                        try:
                            os.remove(p)
                        except:
                            pass
                
                self.root.after(0, lambda: messagebox.showinfo("Thành công", f"Đã upscale (x4), tối ưu và lưu ảnh vào:\n{file_path}"))
                self.root.after(0, self.cleanup_temp_files)
                self.root.after(0, lambda: self.status_label.config(text="Lưu hoàn tất!"))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Lỗi", f"Không thể xử lý và lưu ảnh:\n{str(e)}"))
                self.root.after(0, lambda: self.status_label.config(text="Lỗi khi lưu ảnh"))
            finally:
                self.processing = False
                self.root.after(0, self.progress.stop)
                self.root.after(0, lambda: self.progress_status_label.config(text=""))
                self.root.after(0, self.enable_select_button)
                
        # Khởi chạy luồng ghi file background
        thread = threading.Thread(target=save_process)
        thread.daemon = True
        thread.start()
    
    def close_app(self):
        """Đóng ứng dụng"""
        if self.processing:
            if messagebox.askokcancel("Xác nhận", "Đang xử lý ảnh. Bạn có chắc muốn đóng?"):
                self.processing = False
                self.cleanup_temp_files()
                self.root.quit()
                self.root.destroy()
        else:
            self.cleanup_temp_files()
            self.root.quit()
            self.root.destroy()

# Chạy ứng dụng
if __name__ == "__main__":
    try:
        # Fix encoding cho Windows
        import sys
        import io
        if sys.platform == "win32":
            # Set UTF-8 encoding cho stdout và stderr trên Windows
            if sys.stdout.encoding != 'utf-8':
                sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
            if sys.stderr.encoding != 'utf-8':
                sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
        
        # Kiểm tra xem có display không (cho Linux/Unix)
        if sys.platform != "darwin" and sys.platform != "win32":  # Không phải macOS và Windows
            display = os.environ.get('DISPLAY')
            if not display:
                print("Canh bao: Khong co DISPLAY. Ung dung can GUI de chay.")
                print("Vui long chay trong moi truong co X11 hoac VNC.")
                sys.exit(1)
        
        root = tk.Tk()
        app = ImageProcessorApp(root)
        root.mainloop()
    except tk.TclError as e:
        if "no display" in str(e).lower() or "cannot open display" in str(e).lower():
            print("Loi: Khong the mo display.")
            print("Ung dung can GUI de chay. Vui long chay trong moi truong co display.")
        else:
            print(f"Loi tkinter: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Loi khong mong doi: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
