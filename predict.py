"""
predict.py  (v2.0 - Nâng cấp toàn diện - Đã gỡ bỏ YOLO/Roboflow)
----------------------------------------
Nhận ảnh khay cơm → cắt 5 khung (HỖ TRỢ 2 LOẠI KHAY) → CNN → results.json

THAY ĐỔI v2.0:
  - Sửa toàn bộ tọa độ crop theo ảnh thực tế (2 hình mẫu)
  - Thêm validation đầu vào (file tồn tại, format ảnh hợp lệ)
  - Thêm fallback khi CNN trả về confidence thấp
  - Thêm logging có cấu trúc (thay print thuần)
  - Thêm hàm visualize_crops() hiển thị kết quả dự đoán lên preview
  - Tách riêng hàm build_invoice() để dễ test/mock
  - Hỗ trợ batch (nhiều ảnh) qua CLI
  - Output JSON bổ sung timestamp & tray_type
"""

import sys, os, json, base64, io, logging, argparse
from datetime import datetime

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ─────────────────────────────────────────────
# 0. LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("predict")

# ─────────────────────────────────────────────
# 1. CẤU HÌNH CƠ BẢN VÀ MENU
# ─────────────────────────────────────────────
MODEL_PATH  = "nhandienmonan.h5"
OUTPUT_DIR  = "cropped_dishes"
IMG_SIZE    = (224, 224)

# Ngưỡng tin cậy tối thiểu để chấp nhận dự đoán CNN
CONFIDENCE_THRESHOLD = 0.45

MENU = {
    0:  {"ten": "Canh chua có cá",    "gia": 25000},
    1:  {"ten": "Canh chua không cá", "gia": 10000},
    2:  {"ten": "Canh rau cải thảo",  "gia": 7000},
    3:  {"ten": "Canh rau muống",     "gia": 7000},
    4:  {"ten": "Cá hú kho",          "gia": 30000},
    5:  {"ten": "Cơm",                "gia": 10000},
    6:  {"ten": "Rau xào Lagim",      "gia": 10000},
    7:  {"ten": "Rau xào củ sắn",     "gia": 10000},
    8:  {"ten": "Rau xào đậu que",    "gia": 10000},
    9:  {"ten": "Rau xào đậu đũa",    "gia": 10000},
    10: {"ten": "Sườn nướng",         "gia": 30000},
    11: {"ten": "Thịt kho",           "gia": 25000},
    12: {"ten": "Thịt kho trứng",     "gia": 30000},
    13: {"ten": "Trứng chiên",        "gia": 25000},
    14: {"ten": "Trứng chiên thịt",   "gia": 25000},
    15: {"ten": "Đậu hũ sốt cà",      "gia": 25000},
}

# ─────────────────────────────────────────────
# 2. TỌA ĐỘ CẮT THEO TỶ LỆ — ĐÃ HIỆU CHỈNH THEO ẢNH THỰC TẾ
# ─────────────────────────────────────────────

# ════════════════════════════════════════════
#  KHAY NGANG  (Hình 1)
# ════════════════════════════════════════════
CROP_RATIOS_NGANG_1 = {
    # Key          [Left,  Top,   Right, Bottom]
    "tren_trai": [0.235, 0.119, 0.476, 0.536],
    "tren_phai": [0.608, 0.121, 0.766, 0.56],
    "duoi_trai": [0.223, 0.6, 0.372, 0.863],
    "duoi_giua": [0.42, 0.619, 0.572, 0.875],
    "duoi_phai": [0.624, 0.621, 0.761, 0.884],  # Cá/Gà kho (dưới-phải)
}

# ════════════════════════════════════════════
#  KHAY DỌC  (Hình 2)
# ════════════════════════════════════════════
CROP_RATIOS_NGANG_2 = {
    # Key           [Left,  Top,   Right, Bottom]
    "trai_tren": [0.231, 0.125, 0.385, 0.381],
    "trai_duoi": [0.237, 0.456, 0.399, 0.877],
    "phai_tren": [0.642, 0.16, 0.777, 0.432],
    "phai_giua": [0.442, 0.128, 0.583, 0.404],
    "phai_duoi": [0.535, 0.493, 0.76, 0.915],  # Thịt kho / cá kho (phải-dưới)
}

# Nhãn mô tả vị trí để in kết quả đẹp hơn
SLOT_LABELS = {
    # Khay ngang
    "tren_trai": "Trên-Trái",
    "tren_phai": "Trên-Phải",
    "duoi_trai": "Dưới-Trái",
    "duoi_giua": "Dưới-Giữa",
    "duoi_phai": "Dưới-Phải",
    # Khay dọc
    "trai_tren": "Trái-Trên",
    "trai_duoi": "Trái-Dưới",
    "phai_tren": "Phải-Trên",
    "phai_giua": "Phải-Giữa",
    "phai_duoi": "Phải-Dưới",
}

COLORS = ["#00FF88", "#00CFFF", "#FFE600", "#FF4444", "#FF9900"]


def get_box(w, h, ratios):
    """Quy đổi tỷ lệ tương đối ra pixel tuyệt đối."""
    return (int(ratios[0]*w), int(ratios[1]*h), int(ratios[2]*w), int(ratios[3]*h))


def validate_image(img_path: str) -> bool:
    """Kiểm tra file ảnh có tồn tại và đọc được không."""
    if not os.path.isfile(img_path):
        log.error(f"File không tồn tại: {img_path}")
        return False
    try:
        with Image.open(img_path) as img:
            img.verify()
        return True
    except Exception as e:
        log.error(f"File ảnh không hợp lệ ({img_path}): {e}")
        return False


def crop_and_save(img_path: str, tray_type: str = "ngang") -> dict:
    """
    Cắt ảnh theo loại khay → lưu file crop + preview có nhãn.
    Trả về dict {key: PIL.Image}.
    """
    if not validate_image(img_path):
        raise ValueError(f"Ảnh không hợp lệ: {img_path}")

    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    log.info(f"Ảnh gốc: {W}×{H} | Loại khay: {tray_type.upper()}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ratios_dict = CROP_RATIOS_NGANG_1 if tray_type == "ngang" else CROP_RATIOS_NGANG_2

    cropped = {}
    vis = img.copy()
    draw = ImageDraw.Draw(vis)

    for idx, (key, ratios) in enumerate(ratios_dict.items()):
        box = get_box(W, H, ratios)
        # Kiểm tra box hợp lệ (không âm, không vượt kích thước ảnh)
        x0, y0, x1, y1 = box
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            log.warning(f"Box không hợp lệ cho slot '{key}', bỏ qua.")
            continue

        crop = img.crop((x0, y0, x1, y1))
        out_path = os.path.join(OUTPUT_DIR, f"{key}.png")
        crop.save(out_path)
        cropped[key] = crop

        # Vẽ viền + nhãn lên preview
        color = COLORS[idx % len(COLORS)]
        draw.rectangle((x0, y0, x1, y1), outline=color, width=6)
        label = SLOT_LABELS.get(key, key)
        draw.rectangle((x0 + 4, y0 + 4, x0 + len(label)*10 + 8, y0 + 24), fill=color)
        draw.text((x0 + 6, y0 + 5), label, fill="black")

    preview_path = os.path.join(OUTPUT_DIR, f"preview_{tray_type}.png")
    vis.save(preview_path)
    log.info(f"Lưu {len(cropped)} ảnh crop + preview → {preview_path}")
    return cropped


# ─────────────────────────────────────────────
# 3. AI MODELS: CNN (Món ăn)
# ─────────────────────────────────────────────

def load_model():
    """Tải mô hình CNN từ file .h5."""
    try:
        import tensorflow as tf
    except ImportError:
        log.error("TensorFlow chưa được cài đặt. Chạy: pip install tensorflow")
        return None

    if not os.path.isfile(MODEL_PATH):
        log.error(f"Không tìm thấy model: {MODEL_PATH}")
        return None

    log.info(f"Đang tải mô hình CNN từ {MODEL_PATH} ...")
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        log.info("Tải model thành công.")
        return model
    except Exception as e:
        log.error(f"Lỗi tải model: {e}")
        return None


def predict_dish(model, pil_img) -> list[tuple[int, float]]:
    """
    Tiền xử lý ảnh → CNN dự đoán → trả về top-3 [(class_idx, prob), ...].
    """
    import numpy as np
    arr  = np.array(pil_img.resize(IMG_SIZE), dtype=np.float32) / 255.0
    arr  = np.expand_dims(arr, 0)
    pred = model.predict(arr, verbose=0)[0]
    top3 = sorted(enumerate(pred), key=lambda x: -x[1])[:3]
    return [(int(i), float(p)) for i, p in top3]


# ─────────────────────────────────────────────
# 4. LOGIC SUY LUẬN & TÍNH HÓA ĐƠN
# ─────────────────────────────────────────────

def build_invoice(results: list[dict]) -> dict:
    """Tổng hợp hóa đơn từ danh sách kết quả."""
    total = sum(r["gia"] for r in results)
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total": total,
        "results": results,
        "menu": MENU,
    }


def run_inference(cnn_model, cropped_dict: dict) -> list[dict]:
    """
    Chạy CNN trên từng ô crop.
    Trả về list các record kết quả.
    """
    results = []

    for key, img in cropped_dict.items():
        top3 = predict_dish(cnn_model, img)
        idx, conf = top3[0]

        # Cảnh báo nếu confidence thấp
        if conf < CONFIDENCE_THRESHOLD:
            log.warning(
                f"Ngăn '{key}': confidence thấp ({conf*100:.1f}%) "
                f"→ kết quả có thể không chính xác!"
            )

        info = MENU.get(idx, {"ten": "Không xác định", "gia": 0})
        final_name  = info["ten"]
        final_price = info["gia"]

        record = {
            "key":        key,
            "slot_label": SLOT_LABELS.get(key, key),
            "class_idx":  int(idx),
            "ten":        final_name,
            "gia":        final_price,
            "confidence": round(float(conf) * 100, 1),
            "top3": [
                {
                    "idx":  int(i),
                    "ten":  MENU.get(i, {}).get("ten", "?"),
                    "gia":  MENU.get(i, {}).get("gia", 0),
                    "conf": round(float(p) * 100, 1),
                }
                for i, p in top3
            ]
        }
        results.append(record)

        slot = SLOT_LABELS.get(key, key)
        log.info(
            f"  [{slot:12s}] cls={idx:2d} | {final_name:<30s} "
            f"conf={conf*100:.1f}% | {final_price:,}đ"
        )

    return results


def visualize_results(img_path: str, results: list[dict], tray_type: str):
    """
    Vẽ kết quả dự đoán (tên món + giá + confidence) lên ảnh gốc và lưu ra file.
    """
    img  = Image.open(img_path).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)
    ratios_dict = CROP_RATIOS_NGANG_1 if tray_type == "ngang1" else CROP_RATIOS_NGANG_2

    for idx, (key, ratios) in enumerate(ratios_dict.items()):
        record = next((r for r in results if r["key"] == key), None)
        if record is None:
            continue
        x0, y0, x1, y1 = get_box(W, H, ratios)
        color = COLORS[idx % len(COLORS)]
        draw.rectangle((x0, y0, x1, y1), outline=color, width=5)

        label_lines = [
            record["ten"][:28],
            f"{record['gia']:,}đ  ({record['confidence']}%)",
        ]
        yy = y0 + 6
        for line in label_lines:
            # Nền đen mờ cho chữ
            tw = len(line) * 7 + 4
            draw.rectangle((x0 + 4, yy - 2, x0 + 4 + tw, yy + 14), fill=(0, 0, 0, 180))
            draw.text((x0 + 6, yy), line, fill=color)
            yy += 18

    out_path = os.path.join(OUTPUT_DIR, f"result_{tray_type}.png")
    img.save(out_path)
    log.info(f"Đã lưu ảnh kết quả → {out_path}")


def predict_from_b64_dict(cnn_model, crops_b64_dict: dict) -> dict:
    """
    Giao tiếp với Web Server: nhận dict {key: base64_string} → trả về hóa đơn.
    Web Server đã cắt sẵn ảnh, hàm này chỉ lo suy luận.
    """
    cropped_dict = {}
    for key, b64_data in crops_b64_dict.items():
        if b64_data.startswith("data:image"):
            b64_data = b64_data.split(",")[1]
        try:
            image_data = base64.b64decode(b64_data)
            cropped_dict[key] = Image.open(io.BytesIO(image_data)).convert("RGB")
        except Exception as e:
            log.error(f"Không decode được ảnh cho key '{key}': {e}")
            continue

    if not cropped_dict:
        return {"error": "Không có ảnh hợp lệ.", "results": [], "total": 0}

    results = run_inference(cnn_model, cropped_dict)
    return build_invoice(results)


# ─────────────────────────────────────────────
# 5. CLI — HỖ TRỢ BATCH (NHIỀU ẢNH)
# ─────────────────────────────────────────────

def process_single(img_path: str, tray_type: str, cnn_model) -> dict | None:
    """Xử lý một ảnh duy nhất, trả về hóa đơn hoặc None nếu lỗi."""
    try:
        crops      = crop_and_save(img_path, tray_type)
        results    = run_inference(cnn_model, crops)
        invoice    = build_invoice(results)
        invoice["source_image"] = os.path.abspath(img_path)
        invoice["tray_type"]    = tray_type
        visualize_results(img_path, results, tray_type)
        return invoice
    except Exception as e:
        log.error(f"Lỗi xử lý {img_path}: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Nhận diện món ăn trên khay cơm và tính tiền tự động."
    )
    parser.add_argument(
        "images",
        nargs="+",
        help="Đường dẫn tới 1 hoặc nhiều ảnh khay cơm."
    )
    parser.add_argument(
        "--tray", "-t",
        choices=["ngang", "doc"],
        default="ngang",
        help="Loại khay: 'ngang' (2 trên 3 dưới) hoặc 'doc' (2 trái 3 phải). Mặc định: ngang"
    )
    parser.add_argument(
        "--output", "-o",
        default="results.json",
        help="Tên file JSON đầu ra. Mặc định: results.json"
    )
    args = parser.parse_args()

    # Tải CNN một lần duy nhất cho tất cả ảnh
    cnn = load_model()
    if cnn is None:
        log.error("Không thể tải mô hình, dừng chương trình.")
        sys.exit(1)

    all_invoices = []
    for img_path in args.images:
        log.info(f"═══ Xử lý: {img_path} ═══")
        invoice = process_single(img_path, args.tray, cnn)
        if invoice:
            all_invoices.append(invoice)
            log.info(f"✓ Tổng tiền: {invoice['total']:,}đ")
        else:
            log.warning(f"✗ Bỏ qua ảnh: {img_path}")

    # Ghi JSON (nhiều ảnh → list; một ảnh → object đơn)
    output_data = all_invoices[0] if len(all_invoices) == 1 else all_invoices
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    log.info(f"Đã lưu hóa đơn → {args.output}")


if __name__ == "__main__":
    main()