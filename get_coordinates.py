import cv2

def get_crop_ratios(image_path, slot_names):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Không đọc được ảnh: {image_path}")
        return

    # --- ĐOẠN MỚI: TỰ ĐỘNG THU NHỎ ẢNH CHO VỪA MÀN HÌNH ---
    # Lấy kích thước gốc
    orig_H, orig_W = img.shape[:2]
    
    # Ép chiều rộng về 1000 pixel để vừa màn hình laptop, chiều cao tự động co theo tỷ lệ
    target_W = 1000
    ratio = target_W / orig_W
    target_H = int(orig_H * ratio)
    
    # Tạo ra một bản sao thu nhỏ để hiển thị
    img_display = cv2.resize(img, (target_W, target_H))
    H, W = img_display.shape[:2] # Dùng kích thước của ảnh thu nhỏ để tính toán
    # -----------------------------------------------------

    ratios_dict = {}

    print(f"\n{'='*40}")
    print(f"Đang xử lý ảnh: {image_path}")
    print("HƯỚNG DẪN:")
    print("1. Kéo chuột trái để vẽ ô chữ nhật bao quanh ngăn thức ăn.")
    print("2. Nhấn phím SPACE hoặc ENTER để chốt vùng cắt.")
    print("3. Nhấn phím 'c' để xóa vùng vừa vẽ nếu lỡ tay vẽ sai.")
    print(f"{'='*40}\n")

    for name in slot_names:
        window_name = f"Hay quet chuot chon ngan: {name}"
        
        # Quét chuột trên ảnh thu nhỏ
        bbox = cv2.selectROI(window_name, img_display, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow(window_name)

        x, y, w, h = bbox
        
        if w == 0 or h == 0:
            print(f"Bỏ qua: {name}")
            continue

        # Tính tỷ lệ phần trăm dựa trên kích thước của ảnh thu nhỏ
        left = round(x / W, 3)
        top = round(y / H, 3)
        right = round((x + w) / W, 3)
        bottom = round((y + h) / H, 3)

        ratios_dict[name] = [left, top, right, bottom]
        print(f"Đã lấy tọa độ xong cho: {name}")

    print("\n" + "👇 "*15)
    print(" COPY ĐOẠN CODE NÀY DÁN VÀO PREDICT.PY ")
    print("👇 "*15 + "\n")
    
    print("{")
    for k, v in ratios_dict.items():
        print(f'    "{k}": {v},')
    print("}")


if __name__ == "__main__":
    img_ngang = "720018842_955145327573316_318215785602135792_n.jpg"
    slots_ngang = ["tren_trai", "tren_phai", "duoi_trai", "duoi_giua", "duoi_phai"]
    
    img_doc = "719098546_1007899101739410_1996283947912460102_n.jpg"
    slots_doc = ["trai_tren", "trai_duoi", "phai_tren", "phai_giua", "phai_duoi"]

    #get_crop_ratios(img_ngang, slots_ngang)
    get_crop_ratios(img_doc, slots_doc) 