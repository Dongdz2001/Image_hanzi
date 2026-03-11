from google import genai
from google.genai import types
from PIL import Image
import os

# Khởi tạo client với API Key từ vertex-key.com
# Lưu ý: Thư viện google-genai mặc định gọi tới api.google.com. 
# Nếu vertex-key.com không hỗ trợ tunnel cho SDK này, có thể sẽ báo lỗi 403/404.
client = genai.Client(
    api_key='vai-9sZ94gfXTPAFYr9GTZuoXuyAyPWNEE8ORM0Cj1YoHBLGABGW', 
    http_options={'api_version': 'v1beta'}
)

prompt = "Create a picture of a nano banana dish in a fancy restaurant with a Gemini theme"
model_name = "gemini-3.1-flash-image-preview"

print(f"--- Đang tạo ảnh với model: {model_name} ---")
print(f"Prompt: {prompt}")

try:
    response = client.models.generate_content(
        model=model_name,
        contents=[prompt],
    )

    found_image = False
    for part in response.parts:
        if part.text is not None:
            print("Phản hồi văn bản:", part.text)
        elif part.inline_data is not None:
            image = part.as_image()
            image.save("generated_image.png")
            print("Thành công! Đã lưu ảnh vào file: generated_image.png")
            found_image = True
            # Tự động mở ảnh sau khi lưu trên Windows
            os.startfile("generated_image.png")
            
    if not found_image:
        print("Không tìm thấy dữ liệu ảnh trong phản hồi. Có thể model này chỉ trả về text.")

except Exception as e:
    print(f"Có lỗi xảy ra: {e}")
    print("\n--- Giải pháp thay thế nếu SDK này không tương thích với vertex-key.com ---")
    print("Sử dụng thư viện 'openai' với base_url='https://vertex-key.com/api/v1'")
    print("như trong file test.ipynb tôi đã sửa cho bạn.")
