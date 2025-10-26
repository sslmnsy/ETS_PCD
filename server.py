import cv2
import socket
import struct
import threading
import time
import math
import numpy as np
from pathlib import Path
import sys

class HatTryOnServerUDP:
    def __init__(self, host='localhost', port=8888, hat_images_dir='hats_bg_removed'):
        self.host = host
        self.port = port
        self.server_socket = None
        self.clients = set()
        self.cap = None
        self.running = False
        self.sequence_number = 0
        self.max_packet_size = 60000
        self.mirror_mode = True
        
        # Hat try-on features
        self.hat_images_dir = Path(hat_images_dir)
        self.hats = []
        self.hats_by_category = {}  # category -> list of hats
        self.current_hat_index = 0
        self.current_category = None
        self.hat_enabled = True
        
        # Load face detection cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Load hat images
        self.load_hat_images()

    def load_hat_images(self):
        """Load all hat images organized by category"""
        print(f"🎩 Loading hat images from {self.hat_images_dir}...")
        
        if not self.hat_images_dir.exists():
            print(f"⚠️  Warning: {self.hat_images_dir} not found.")
            print("Please create the 'hats_bg_removed' folder and place images inside it.")
            return
        
        image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']

        # Load from category subfolders
        for subfolder in self.hat_images_dir.iterdir():
            if subfolder.is_dir():
                category = subfolder.name.upper()
                self.hats_by_category[category] = []
                
                for ext in image_extensions:
                    for img_path in subfolder.glob(ext):
                        hat_data = self._load_single_hat(img_path, category)
                        if hat_data:
                            self.hats.append(hat_data)
                            self.hats_by_category[category].append(hat_data)
        
        if len(self.hats) == 0:
            print("⚠️  No hat images found in the directory.")
        else:
            print(f"🎩 Total hats loaded: {len(self.hats)}")
            print(f"📋 Categories found:")
            for category, hats in self.hats_by_category.items():
                print(f"   - {category}: {len(hats)} hats")
            
            # Set first category as default
            if self.hats_by_category:
                self.current_category = list(self.hats_by_category.keys())[0]
                print(f"🎩 Default category: {self.current_category}")
    
    def _load_single_hat(self, img_path, category):
        """Load a single hat image"""
        try:
            # Read image with alpha channel if PNG
            if img_path.suffix.lower() == '.png':
                hat_img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            else:
                hat_img = cv2.imread(str(img_path))
            
            if hat_img is not None:
                hat_data = {
                    'image': hat_img,
                    'name': img_path.stem,
                    'category': category,
                    'path': str(img_path)
                }
                if len(self.hats) <= 5:
                    print(f"  ✅ Loaded: {category}/{img_path.name}")
                elif len(self.hats) == 6:
                    print("  ... loading more images ...")
                return hat_data
        except Exception as e:
            print(f"  ❌ Error loading {img_path.name}: {e}")
        return None

    def set_hat_category(self, category):
        """Switch to a specific hat category"""
        category = category.upper()
        if category in self.hats_by_category and len(self.hats_by_category[category]) > 0:
            self.current_category = category
            self.current_hat_index = 0
            print(f"🎩 Switched to category: {category} ({len(self.hats_by_category[category])} hats)")
            return True
        else:
            print(f"⚠️  Category '{category}' not found or empty")
            return False

    def get_current_hat(self):
        """Get currently selected hat"""
        if self.current_category and self.current_category in self.hats_by_category:
            category_hats = self.hats_by_category[self.current_category]
            if len(category_hats) > 0:
                # Make sure index is within bounds
                self.current_hat_index = self.current_hat_index % len(category_hats)
                return category_hats[self.current_hat_index]
        return None

    def overlay_hat(self, frame, face_rect):
        """Overlay hat on detected face"""
        current_hat = self.get_current_hat()
        if not current_hat or not self.hat_enabled:
            return frame
        
        x, y, w, h = face_rect
        hat = current_hat['image'].copy()
        
        # Calculate hat position and size
        hat_width = int(w * 1.2)
        hat_height = int(hat_width * hat.shape[0] / hat.shape[1])
        
        # Position hat above the face
        hat_x = x - int((hat_width - w) / 2)
        hat_y = y - int(hat_height * 0.7)
        
        # Ensure hat stays within frame bounds
        if hat_y < 0:
            hat_height += hat_y
            hat_y = 0
        if hat_x < 0:
            hat_width += hat_x
            hat_x = 0
        if hat_x + hat_width > frame.shape[1]:
            hat_width = frame.shape[1] - hat_x
        if hat_y + hat_height > frame.shape[0]:
            hat_height = frame.shape[0] - hat_y
        
        # Resize hat
        if hat_width > 0 and hat_height > 0:
            hat_resized = cv2.resize(hat, (hat_width, hat_height))
            
            # Overlay hat on frame
            if hat_resized.shape[2] == 4:  # PNG with alpha channel
                alpha = hat_resized[:, :, 3] / 255.0
                
                for c in range(3):
                    frame[hat_y:hat_y+hat_height, hat_x:hat_x+hat_width, c] = \
                        alpha * hat_resized[:, :, c] + \
                        (1 - alpha) * frame[hat_y:hat_y+hat_height, hat_x:hat_x+hat_width, c]
            else:  # JPG without alpha
                frame[hat_y:hat_y+hat_height, hat_x:hat_x+hat_width] = hat_resized
        
        return frame

    def process_frame(self, frame):
        """Process frame with face detection and hat overlay"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )
        
        for face in faces:
            frame = self.overlay_hat(frame, face)
        
        # Add UI text
        current_hat = self.get_current_hat()
        if current_hat:
            category_hats = self.hats_by_category.get(self.current_category, [])
            cv2.putText(frame, f"Hat: {self.current_category}/{current_hat['name']} ({self.current_hat_index + 1}/{len(category_hats)})",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame

    def start_server(self):
        """Start UDP server"""
        try:
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.server_socket.bind((self.host, self.port))
            print(f"🚀 UDP Server started at {self.host}:{self.port}")
            
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                print("❌ Error: Cannot access webcam")
                return
                
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            self.running = True
            
            listen_thread = threading.Thread(target=self.listen_for_clients, daemon=True)
            listen_thread.start()
            
            stream_thread = threading.Thread(target=self.stream_webcam, daemon=True)
            stream_thread.start()
            
        except Exception as e:
            print(f"❌ Error starting server: {e}")
    
    def listen_for_clients(self):
        """Listen for client registration and commands"""
        self.server_socket.settimeout(1.0)
        
        while self.running:
            try:
                data, addr = self.server_socket.recvfrom(1024)
                message = data.decode('utf-8')
                
                if message == "REGISTER":
                    if addr not in self.clients:
                        self.clients.add(addr)
                        print(f"✅ Client registered: {addr}")
                        print(f"📊 Total clients: {len(self.clients)}")
                        
                        response = "REGISTERED"
                        self.server_socket.sendto(response.encode('utf-8'), addr)
                
                elif message == "UNREGISTER":
                    if addr in self.clients:
                        self.clients.remove(addr)
                        print(f"❌ Client unregistered: {addr}")
                        print(f"📊 Total clients: {len(self.clients)}")
                
                elif message.startswith("HAT_CATEGORY:"):
                    # Handle hat category change from client
                    category = message.split(":", 1)[1].strip()
                    if self.set_hat_category(category):
                        print(f"🎩 Client {addr} changed category to: {category}")
                    else:
                        print(f"⚠️  Client {addr} requested unknown category: {category}")
                        
            except socket.timeout:
                continue
            except Exception as e:
                if self.running:
                    print(f"⚠️  Error listening for clients: {e}")
    
    def stream_webcam(self):
        """Stream webcam with hat overlay to all clients"""
        while self.running:
            try:
                if len(self.clients) == 0:
                    time.sleep(0.1)
                    continue
                
                ret, frame = self.cap.read()
                if not ret:
                    print("❌ Error: Cannot read frame from webcam")
                    break
                
                if self.mirror_mode:
                    frame = cv2.flip(frame, 1)
                
                frame = self.process_frame(frame)
                
                encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 50]
                result, encoded_img = cv2.imencode('.jpg', frame, encode_param)
                
                if result:
                    frame_data = encoded_img.tobytes()
                    self.send_frame_to_clients(frame_data)
                
                time.sleep(0.033)
                
            except Exception as e:
                print(f"❌ Error streaming: {e}")
                break
    
    def send_frame_to_clients(self, frame_data):
        """Send frame data to all clients with fragmentation"""
        if not frame_data or len(self.clients) == 0:
            return
        
        self.sequence_number = (self.sequence_number + 1) % 65536
        frame_size = len(frame_data)
        
        header_size = 12
        payload_size = self.max_packet_size - header_size
        total_packets = math.ceil(frame_size / payload_size)
        
        clients_to_remove = set()
        
        for client_addr in self.clients.copy():
            try:
                for packet_index in range(total_packets):
                    start_pos = packet_index * payload_size
                    end_pos = min(start_pos + payload_size, frame_size)
                    packet_data = frame_data[start_pos:end_pos]
                    
                    header = struct.pack("!III", self.sequence_number, total_packets, packet_index)
                    udp_packet = header + packet_data
                    
                    self.server_socket.sendto(udp_packet, client_addr)
                
                if self.sequence_number % 30 == 1:
                    current_hat = self.get_current_hat()
                    hat_info = f"{self.current_category}/{current_hat['name']}" if current_hat else "None"
                    print(f"📤 Frame {self.sequence_number}: {frame_size}B in {total_packets} packets | Hat: {hat_info}")
                
            except Exception as e:
                print(f"❌ Error sending to {client_addr}: {e}")
                clients_to_remove.add(client_addr)
        
        for client_addr in clients_to_remove:
            if client_addr in self.clients:
                self.clients.remove(client_addr)
                print(f"❌ Removed problematic client: {client_addr}")
    
    def stop_server(self):
        """Stop server"""
        print("⏹️  Stopping server...")
        self.running = False
        
        for client_addr in self.clients.copy():
            try:
                shutdown_msg = "SERVER_SHUTDOWN"
                self.server_socket.sendto(shutdown_msg.encode('utf-8'), client_addr)
            except:
                pass
        
        self.clients.clear()
        
        if self.server_socket:
            self.server_socket.close()
        
        if self.cap:
            self.cap.release()
        
        print("✅ Server stopped")

if __name__ == "__main__":
    # Create server with hat images directory
    server = HatTryOnServerUDP(hat_images_dir='hats_bg_removed')
    
    try:
        server.start_server()
        print("📺 Server running! Clients can join by sending 'REGISTER'")
        print("⌨️  Press Ctrl+C to stop server")
        while server.running:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n⏹️  Stopping server...")
        server.stop_server()