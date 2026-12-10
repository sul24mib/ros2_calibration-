#!/usr/bin/env python3
"""Camarray (Pi 5) -> ROS 2 images. Runs on the Jetson.

Connects to pi_sender.py on the Pi, splits each 4-camera strip into single views and
publishes them as /camN/image_raw (bgr8). Optionally serves a live view of any image
topics at http://127.0.0.1:8080 (on the Mac: ssh -N -L 8080:localhost:8080 jetson).

On the Pi first:  cd ~/four_cores && python3 pi_sender.py --width 5120 --height 800 --fps 15 --workers 2

    python3 camarray_bridge.py --cams 0 1
    python3 camarray_bridge.py --snapshot strip.jpg      # save one strip and quit
    python3 camarray_bridge.py --cams 0 1 --view /cam0/calibration/debug_image /cam1/calibration/debug_image
"""
import argparse
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


def recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("pi_sender disconnected")
        buf += chunk
    return bytes(buf)


def frames(host, port):
    """Yield decoded 4-camera strips from pi_sender.py (skips its clock sync with b'G')."""
    conn = socket.create_connection((host, port), timeout=10)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    conn.sendall(b"G")
    try:
        while True:
            _capture_ns, length = struct.unpack("!QI", recv_exact(conn, 12))
            img = cv2.imdecode(np.frombuffer(recv_exact(conn, length), np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                yield img
    finally:
        conn.close()


def start_viewer(node, topics, port):
    """MJPEG page showing the newest frame of each topic side by side, on 127.0.0.1 only."""
    bridge = CvBridge()
    latest = {}
    for t in topics:
        node.create_subscription(Image, t, lambda m, t=t: latest.__setitem__(t, m), qos_profile_sensor_data)

    def grid():
        tiles = []
        for t in topics:
            m = latest.get(t)
            if m is None:
                img = np.zeros((400, 640, 3), np.uint8)
                cv2.putText(img, f"waiting for {t}", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            else:
                img = bridge.imgmsg_to_cv2(m, "bgr8")
            tiles.append(cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1]))))
        h = max(x.shape[0] for x in tiles)
        return np.hstack([cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 0, cv2.BORDER_CONSTANT) for x in tiles])

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/stream":
                page = (b"<html><body style='margin:0;background:#111'>"
                        b"<img src='/stream' style='width:100%'></body></html>")
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(page)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            try:
                while True:
                    _, jpg = cv2.imencode(".jpg", grid(), [cv2.IMWRITE_JPEG_QUALITY, 70])
                    self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                                     % len(jpg) + jpg.tobytes() + b"\r\n")
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    node.get_logger().info(f"live view on http://127.0.0.1:{port} for {topics}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.50.2")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--cams", type=int, nargs="+", default=[0, 1, 2, 3], help="which views to publish")
    ap.add_argument("--ncams", type=int, default=4, help="views side by side in the strip")
    ap.add_argument("--rotate180", type=int, nargs="*", default=[], help="cameras mounted upside down")
    ap.add_argument("--view", nargs="*", default=[], help="image topics to show on the web page")
    ap.add_argument("--http-port", type=int, default=8080)
    ap.add_argument("--snapshot", metavar="FILE", help="save one strip and quit (no ROS)")
    args, _ros_args = ap.parse_known_args()

    if args.snapshot:
        gen = frames(args.host, args.port)
        img = next(gen)
        gen.close()
        cv2.imwrite(args.snapshot, img)
        print(f"saved {args.snapshot} ({img.shape[1]}x{img.shape[0]})")
        return

    rclpy.init()
    node = Node("camarray_bridge")
    bridge = CvBridge()
    pubs = {i: node.create_publisher(Image, f"/cam{i}/image_raw", qos_profile_sensor_data) for i in args.cams}
    if args.view:
        start_viewer(node, args.view, args.http_port)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    node.get_logger().info(f"publishing {[f'/cam{i}/image_raw' for i in args.cams]}")

    n, t0 = 0, time.monotonic()
    try:
        while rclpy.ok():
            try:
                for strip in frames(args.host, args.port):
                    w = strip.shape[1] // args.ncams
                    stamp = node.get_clock().now().to_msg()
                    for i, pub in pubs.items():
                        view = strip[:, i * w:(i + 1) * w]
                        if i in args.rotate180:
                            view = cv2.rotate(view, cv2.ROTATE_180)
                        msg = bridge.cv2_to_imgmsg(np.ascontiguousarray(view), "bgr8")
                        msg.header.stamp = stamp
                        msg.header.frame_id = f"cam{i}"
                        pub.publish(msg)
                    n += 1
                    if (dt := time.monotonic() - t0) >= 5:
                        node.get_logger().info(f"{n / dt:.1f} fps, {w}x{strip.shape[0]} per camera")
                        n, t0 = 0, time.monotonic()
            except OSError as e:   # includes ConnectionError and socket timeouts
                node.get_logger().warn(f"{e}; is pi_sender.py running on the Pi? retrying in 2 s")
                time.sleep(2)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
