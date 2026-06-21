"""
main.py
-------
  1. Tải mô hình CNN vào bộ nhớ.
  2. Khởi tạo HTTP server (phục vụ index.html và API /predict).
  3. Mở trình duyệt web tự động.

Cách dùng:
    python main.py
"""

import sys, os, time, threading, webbrowser, json
from http.server import HTTPServer, SimpleHTTPRequestHandler
import predict  # Import module predict.py

SERVER_PORT = 8765
HTML_FILE   = "index.html"
CNN_MODEL   = None  # Biến toàn cục lưu trữ mô hình

class WebServerHandler(SimpleHTTPRequestHandler):
    def log_message(self, *a): pass  # Ẩn log của server để terminal gọn gàng
    
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    # Xử lý API nhận ảnh từ trình duyệt web
    def do_POST(self):
        if self.path == '/predict':
            # Đọc dữ liệu JSON từ frontend gửi lên
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data)
            
            crops_b64 = data.get('crops', {})
            
            if not crops_b64:
                self.send_error(400, "Không nhận được dữ liệu ảnh crop")
                return
            
            # Đưa dữ liệu qua predict.py để nhận diện
            print("\n[Server] Nhận request dự đoán từ Web UI...")
            response_data = predict.predict_from_b64_dict(CNN_MODEL, crops_b64)
            
            # Trả kết quả về cho frontend
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(response_data, ensure_ascii=False).encode('utf-8'))
        else:
            self.send_error(404, "Endpoint not found")

def start_server(port, directory):
    os.chdir(directory)
    server = HTTPServer(("localhost", port), WebServerHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server

def open_browser(port, delay=1.2):
    time.sleep(delay)
    url = f"http://localhost:{port}/{HTML_FILE}"
    print(f"[Browser] Đang mở: {url}")
    webbrowser.open(url)

def main():
    global CNN_MODEL
    work_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(work_dir)
    
    print(f"\n{'━'*50}\n  🍱  Nhận Diện Món Ăn CNN (Web Mode)\n{'━'*50}")
    
    # 1. Tải mô hình 1 lần duy nhất khi khởi động server
    print("[ 1/2 ] Đang tải mô hình CNN... (vui lòng đợi)")
    try:
        CNN_MODEL = predict.load_model()
    except Exception as e:
        print(f"[LỖI] Không thể tải mô hình: {e}")
        sys.exit(1)
        
    # 2. Khởi động Web server
    print(f"\n[ 2/2 ] Khởi tạo HTTP server tại cổng {SERVER_PORT}...")
    server = start_server(SERVER_PORT, work_dir)

    # 3. Mở trình duyệt
    threading.Thread(target=open_browser, args=(SERVER_PORT,), daemon=True).start()

    print(f"\n{'━'*50}")
    print(f"  ✅  Server đang chạy: http://localhost:{SERVER_PORT}/{HTML_FILE}")
    print(f"  ⏎   Nhấn Ctrl+C để tắt server\n{'━'*50}\n")

    try:
        while True: time.sleep(1)
    except KeyboardInterrupt:
        print("\n[main] Đã dừng server.")
        server.shutdown()

if __name__ == "__main__":
    main()