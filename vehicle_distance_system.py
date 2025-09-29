import cv2
import numpy as np
from ultralytics import YOLO
import math

class VehicleDistanceSystem:
    def __init__(self, model_path='yolov8n.pt', video_source=0):
        self.model = YOLO(model_path)
        self.cap = cv2.VideoCapture(video_source)
        self.FOCAL_LENGTH = 800
        self.ACTUAL_CAR_HEIGHT = 1.5
        self.ACTUAL_MOTORCYCLE_HEIGHT = 1.2
        self.ACTUAL_BUS_HEIGHT = 3.0
        self.ACTUAL_TRUCK_HEIGHT = 3.5
        self.VEHICLE_CLASSES = {
            2: ('car', self.ACTUAL_CAR_HEIGHT),
            3: ('motorcycle', self.ACTUAL_MOTORCYCLE_HEIGHT),
            5: ('bus', self.ACTUAL_BUS_HEIGHT),
            7: ('truck', self.ACTUAL_TRUCK_HEIGHT)
        }
        self.WARNING_DISTANCES = {
            'LEFT': 1.0,
            'MAIN': 2.0,
            'RIGHT': 1.0
        }
        self.COLORS = {
            'safe': (0, 255, 0),
            'warning': (0, 165, 255),
            'danger': (0, 0, 255),
            'roi': (255, 255, 0),
            'text': (255, 255, 255)
        }
        self.frame_width = None
        self.frame_height = None
        self.frame_center_x = None
        
    def setup_roi_regions(self):
        h, w = self.frame_height, self.frame_width
        self.roi_regions = {
            'LEFT': np.array([
                [int(w * 0.05), int(h * 0.5)],
                [int(w * 0.25), int(h * 0.5)],
                [int(w * 0.15), h],
                [0, h]
            ], dtype=np.int32),
            'MAIN': np.array([
                [int(w * 0.25), int(h * 0.5)],
                [int(w * 0.75), int(h * 0.5)],
                [int(w * 0.85), h],
                [int(w * 0.15), h]
            ], dtype=np.int32),
            'RIGHT': np.array([
                [int(w * 0.75), int(h * 0.5)],
                [int(w * 0.95), int(h * 0.5)],
                [w, h],
                [int(w * 0.85), h]
            ], dtype=np.int32)
        }
        
    def point_in_polygon(self, point, polygon):
        return cv2.pointPolygonTest(polygon, point, False) >= 0
    
    def calculate_distance(self, bbox_height, vehicle_type):
        if bbox_height == 0:
            return None
        actual_height = self.VEHICLE_CLASSES.get(vehicle_type, ('car', self.ACTUAL_CAR_HEIGHT))[1]
        distance = (actual_height * self.FOCAL_LENGTH) / bbox_height
        return distance
    
    def apply_displacement_correction(self, distance, x_center):
        displacement = abs(x_center - self.frame_center_x)
        displacement_ratio = displacement / self.frame_center_x
        correction_factor = 1 + (0.1 * displacement_ratio)
        corrected_distance = distance * correction_factor
        return corrected_distance
    
    def determine_lane(self, x_center, y_center):
        point = (int(x_center), int(y_center))
        for lane, roi in self.roi_regions.items():
            if self.point_in_polygon(point, roi):
                return lane
        return None
    
    def blur_license_plate(self, frame, detections):
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            plate_region_y1 = int(y2 - (y2 - y1) * 0.2)
            plate_region = frame[plate_region_y1:y2, x1:x2]
            if plate_region.size > 0:
                blurred = cv2.GaussianBlur(plate_region, (23, 23), 30)
                frame[plate_region_y1:y2, x1:x2] = blurred
        return frame
    
    def draw_roi_regions(self, frame):
        overlay = frame.copy()
        for lane, roi in self.roi_regions.items():
            cv2.polylines(frame, [roi], True, self.COLORS['roi'], 2)
            label_pos = tuple(roi[0])
            cv2.putText(frame, lane, label_pos, 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLORS['text'], 2)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        return frame
    
    def process_frame(self, frame):
        if self.frame_width is None:
            self.frame_height, self.frame_width = frame.shape[:2]
            self.frame_center_x = self.frame_width // 2
            self.setup_roi_regions()
        results = self.model(frame, verbose=False)[0]
        detections = []
        danger_detected = False
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id in self.VEHICLE_CLASSES:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                x_center = (x1 + x2) / 2
                y_center = (y1 + y2) / 2
                bbox_height = y2 - y1
                lane = self.determine_lane(x_center, y_center)
                if lane:
                    distance = self.calculate_distance(bbox_height, cls_id)
                    if distance:
                        corrected_distance = self.apply_displacement_correction(distance, x_center)
                        vehicle_name = self.VEHICLE_CLASSES[cls_id][0]
                        warning_threshold = self.WARNING_DISTANCES[lane]
                        if corrected_distance < warning_threshold:
                            color = self.COLORS['danger']
                            danger_detected = True
                        elif corrected_distance < warning_threshold * 1.5:
                            color = self.COLORS['warning']
                        else:
                            color = self.COLORS['safe']
                        detections.append({
                            'bbox': (x1, y1, x2, y2),
                            'vehicle': vehicle_name,
                            'lane': lane,
                            'distance': corrected_distance,
                            'color': color,
                            'confidence': confidence
                        })
        frame = self.blur_license_plate(frame, detections)
        frame = self.draw_roi_regions(frame)
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            color = det['color']
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{det['vehicle']} | {det['lane']}"
            distance_label = f"{det['distance']:.2f}m | {det['confidence']:.2f}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(frame, (x1, y1 - label_h - 35), (x1 + label_w + 10, y1), color, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.putText(frame, distance_label, (x1 + 5, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        if danger_detected:
            warning_text = "⚠️ VEHICLE TOO CLOSE! ⚠️"
            text_size = cv2.getTextSize(warning_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
            text_x = (self.frame_width - text_size[0]) // 2
            text_y = 50
            cv2.rectangle(frame, (text_x - 10, text_y - 35), 
                         (text_x + text_size[0] + 10, text_y + 10),
                         (0, 0, 255), -1)
            cv2.putText(frame, warning_text, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        info_text = f"Vehicles Detected: {len(detections)}"
        cv2.putText(frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return frame

    def process_video(self, input_video_path, output_video_path):
        """Process a video file and save annotated output"""
        cap = cv2.VideoCapture(input_video_path)
        if not cap.isOpened():
            raise ValueError("Could not open video file")

        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        print(f"Processing video: {input_video_path}")
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            processed_frame = self.process_frame(frame)
            out.write(processed_frame)
            frame_count += 1

            if frame_count % 100 == 0:
                print(f"Processed {frame_count} frames...")

        cap.release()
        out.release()
        print(f"Video processing complete. Output saved to: {output_video_path}")

    def run(self):
        print("🚗 Vehicle Distance Measurement System Started")
        print("Press 'q' to quit")
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("End of video or cannot read frame")
                break
            processed_frame = self.process_frame(frame)
            cv2.imshow('Vehicle Distance Measurement System', processed_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        self.cap.release()
        cv2.destroyAllWindows()
        print("System stopped")

if __name__ == "__main__":
    system = VehicleDistanceSystem(
        model_path='yolov8n.pt',
        video_source=0
    )
    system.run()
