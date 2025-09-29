"""
Complete Vehicle Detection Training Pipeline with Dataset
Includes: Dataset download, preparation, training, validation, and deployment
"""

import os
import yaml
import cv2
import numpy as np
from pathlib import Path
import shutil
from ultralytics import YOLO
import requests
from tqdm import tqdm
import zipfile

class VehicleDetectionTrainingPipeline:
    def __init__(self, project_name="vehicle_detection"):
        self.project_name = project_name
        self.base_dir = Path(project_name)
        self.dataset_dir = self.base_dir / "dataset"
        self.models_dir = self.base_dir / "models"
        self.results_dir = self.base_dir / "results"
        
        # Create directories
        self.setup_directories()
        
    def setup_directories(self):
        """Create project directory structure"""
        dirs = [
            self.dataset_dir / "images" / "train",
            self.dataset_dir / "images" / "val",
            self.dataset_dir / "images" / "test",
            self.dataset_dir / "labels" / "train",
            self.dataset_dir / "labels" / "val",
            self.dataset_dir / "labels" / "test",
            self.models_dir,
            self.results_dir
        ]
        
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
        
        print(f"✅ Project structure created at: {self.base_dir}")
    
    def download_dataset(self, dataset_choice="roboflow"):
        """
        Download vehicle detection dataset
        Options: 'roboflow', 'coco_vehicles', 'custom'
        """
        print("\n📥 Downloading Dataset...")
        
        if dataset_choice == "roboflow":
            print("\n🔗 Using Roboflow Vehicle Dataset")
            print("Please follow these steps:")
            print("1. Go to: https://universe.roboflow.com/")
            print("2. Search for 'vehicle detection' or 'car detection'")
            print("3. Choose a dataset (recommended: 'Vehicle Detection' with 5000+ images)")
            print("4. Click 'Download Dataset' → Select 'YOLOv8' format")
            print("5. Get the download code and paste it below\n")
            
            # Example of how to use Roboflow API
            print("Alternative: Install roboflow and use API:")
            print("pip install roboflow")
            print("\nExample code:")
            print("""
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("workspace-name").project("project-name")
dataset = project.version(1).download("yolov8")
            """)
            
        elif dataset_choice == "coco_vehicles":
            self._download_coco_vehicles()
        
        else:
            print("📁 For custom dataset, place your images and labels in:")
            print(f"   Images: {self.dataset_dir}/images/train")
            print(f"   Labels: {self.dataset_dir}/labels/train")
    
    def _download_coco_vehicles(self):
        """Download COCO dataset filtered for vehicles"""
        print("Downloading COCO vehicle subset...")
        
        # COCO vehicle classes: car, motorcycle, bus, truck
        vehicle_classes = [2, 3, 5, 7]
        
        print("Note: Full COCO dataset is large (>20GB)")
        print("For quick start, use smaller datasets from Roboflow or Kaggle")
        print("\n📌 Recommended datasets:")
        print("1. Kaggle: https://www.kaggle.com/datasets/sshikamaru/car-object-detection")
        print("2. Roboflow: https://universe.roboflow.com/")
        print("3. Open Images: https://storage.googleapis.com/openimages/web/index.html")
    
    def create_sample_dataset(self, num_samples=100):
        """
        Create a sample dataset with synthetic data for testing
        This is for demonstration - replace with real data for production
        """
        print(f"\n🎨 Creating sample dataset with {num_samples} images...")
        
        for split, count in [("train", int(num_samples * 0.7)), 
                              ("val", int(num_samples * 0.2)),
                              ("test", int(num_samples * 0.1))]:
            
            img_dir = self.dataset_dir / "images" / split
            label_dir = self.dataset_dir / "labels" / split
            
            for i in tqdm(range(count), desc=f"Creating {split} set"):
                # Create synthetic image (replace with real images)
                img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
                
                # Draw some rectangles to simulate vehicles
                num_vehicles = np.random.randint(1, 5)
                labels = []
                
                for _ in range(num_vehicles):
                    # Random vehicle class (0=car, 1=motorcycle, 2=bus, 3=truck)
                    cls = np.random.randint(0, 4)
                    
                    # Random bounding box (normalized YOLO format)
                    x_center = np.random.uniform(0.2, 0.8)
                    y_center = np.random.uniform(0.2, 0.8)
                    width = np.random.uniform(0.1, 0.3)
                    height = np.random.uniform(0.1, 0.3)
                    
                    # Draw rectangle on image
                    x1 = int((x_center - width/2) * 640)
                    y1 = int((y_center - height/2) * 640)
                    x2 = int((x_center + width/2) * 640)
                    y2 = int((y_center + height/2) * 640)
                    
                    color = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0)][cls]
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    
                    # YOLO format: class x_center y_center width height
                    labels.append(f"{cls} {x_center} {y_center} {width} {height}")
                
                # Save image
                img_path = img_dir / f"sample_{i:04d}.jpg"
                cv2.imwrite(str(img_path), img)
                
                # Save label
                label_path = label_dir / f"sample_{i:04d}.txt"
                with open(label_path, 'w') as f:
                    f.write('\n'.join(labels))
        
        print("✅ Sample dataset created!")
        print("⚠️  Note: This is synthetic data. Use real vehicle images for production!")
    
    def create_data_yaml(self):
        """Create data.yaml configuration file for YOLO training"""
        data_config = {
            'path': str(self.dataset_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': 4,  # number of classes
            'names': ['car', 'motorcycle', 'bus', 'truck']
        }
        
        yaml_path = self.dataset_dir / "data.yaml"
        with open(yaml_path, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False)
        
        print(f"✅ Created data.yaml at: {yaml_path}")
        return yaml_path
    
    def train_model(self, 
                    model_size='n',  # n, s, m, l, x
                    epochs=100,
                    batch_size=16,
                    img_size=640,
                    patience=50,
                    device='0'):  # '0' for GPU, 'cpu' for CPU
        """
        Train YOLOv8 model on vehicle dataset
        
        Args:
            model_size: Model size (n=nano, s=small, m=medium, l=large, x=extra-large)
            epochs: Number of training epochs
            batch_size: Batch size for training
            img_size: Input image size
            patience: Early stopping patience
            device: Device to use ('0' for GPU, 'cpu' for CPU)
        """
        print("\n🚀 Starting Model Training...")
        print(f"Model: YOLOv8{model_size}")
        print(f"Epochs: {epochs}")
        print(f"Batch Size: {batch_size}")
        print(f"Image Size: {img_size}")
        
        # Create data.yaml
        data_yaml = self.create_data_yaml()
        
        # Load pretrained YOLO model
        model = YOLO(f'yolov8{model_size}.pt')
        
        # Train the model
        results = model.train(
            data=str(data_yaml),
            epochs=epochs,
            batch=batch_size,
            imgsz=img_size,
            patience=patience,
            device=device,
            project=str(self.results_dir),
            name='vehicle_detection',
            exist_ok=True,
            pretrained=True,
            optimizer='AdamW',
            verbose=True,
            seed=42,
            deterministic=True,
            single_cls=False,
            rect=False,
            cos_lr=True,
            close_mosaic=10,
            resume=False,
            amp=True,
            fraction=1.0,
            profile=False,
            # Data augmentation
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=0.0,
            translate=0.1,
            scale=0.5,
            shear=0.0,
            perspective=0.0,
            flipud=0.0,
            fliplr=0.5,
            mosaic=1.0,
            mixup=0.0,
            copy_paste=0.0
        )
        
        print("\n✅ Training Complete!")
        print(f"📊 Results saved to: {self.results_dir}/vehicle_detection")
        
        # Save best model to models directory
        best_model_path = self.results_dir / "vehicle_detection" / "weights" / "best.pt"
        if best_model_path.exists():
            shutil.copy(best_model_path, self.models_dir / "best.pt")
            print(f"✅ Best model saved to: {self.models_dir}/best.pt")
        
        return results
    
    def validate_model(self, model_path=None):
        """Validate trained model"""
        if model_path is None:
            model_path = self.models_dir / "best.pt"
        
        print("\n📊 Validating Model...")
        
        model = YOLO(str(model_path))
        data_yaml = self.dataset_dir / "data.yaml"
        
        metrics = model.val(
            data=str(data_yaml),
            imgsz=640,
            batch=16,
            conf=0.25,
            iou=0.6,
            device='0'
        )
        
        print("\n✅ Validation Results:")
        print(f"mAP50: {metrics.box.map50:.4f}")
        print(f"mAP50-95: {metrics.box.map:.4f}")
        print(f"Precision: {metrics.box.mp:.4f}")
        print(f"Recall: {metrics.box.mr:.4f}")
        
        return metrics
    
    def export_model(self, model_path=None, format='onnx'):
        """
        Export model to different formats
        Formats: 'onnx', 'torchscript', 'coreml', 'tflite', 'openvino'
        """
        if model_path is None:
            model_path = self.models_dir / "best.pt"
        
        print(f"\n📦 Exporting model to {format.upper()}...")
        
        model = YOLO(str(model_path))
        export_path = model.export(format=format)
        
        print(f"✅ Model exported to: {export_path}")
        return export_path
    
    def test_inference(self, image_path, model_path=None, save_result=True):
        """Test model inference on a single image"""
        if model_path is None:
            model_path = self.models_dir / "best.pt"
        
        print(f"\n🔍 Testing inference on: {image_path}")
        
        model = YOLO(str(model_path))
        results = model.predict(
            source=image_path,
            conf=0.25,
            iou=0.45,
            show=False,
            save=save_result,
            project=str(self.results_dir),
            name='inference_test'
        )
        
        print("✅ Inference complete!")
        if save_result:
            print(f"📁 Results saved to: {self.results_dir}/inference_test")
        
        return results
    
    def create_deployment_script(self):
        """Create deployment script for the trained model"""
        deployment_code = '''"""
Deployment Script for Vehicle Distance Measurement System
Uses your trained YOLOv8 model
"""

import cv2
import numpy as np
from ultralytics import YOLO
import math

class VehicleDistanceSystem:
    def __init__(self, model_path, video_source=0):
        self.model = YOLO(model_path)
        self.cap = cv2.VideoCapture(video_source)
        
        # Camera calibration
        self.FOCAL_LENGTH = 800
        self.VEHICLE_HEIGHTS = {
            0: 1.5,   # car
            1: 1.2,   # motorcycle
            2: 3.0,   # bus
            3: 3.5    # truck
        }
        
        self.WARNING_DISTANCES = {
            'LEFT': 1.0,
            'MAIN': 2.0,
            'RIGHT': 1.0
        }
        
        self.frame_width = None
        self.frame_height = None
        self.frame_center_x = None
    
    def calculate_distance(self, bbox_height, vehicle_class):
        if bbox_height == 0:
            return None
        actual_height = self.VEHICLE_HEIGHTS.get(vehicle_class, 1.5)
        distance = (actual_height * self.FOCAL_LENGTH) / bbox_height
        return distance
    
    def process_frame(self, frame):
        if self.frame_width is None:
            self.frame_height, self.frame_width = frame.shape[:2]
            self.frame_center_x = self.frame_width // 2
        
        results = self.model(frame, verbose=False)[0]
        
        danger_detected = False
        
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            
            bbox_height = y2 - y1
            distance = self.calculate_distance(bbox_height, cls_id)
            
            if distance and distance < 2.0:
                color = (0, 0, 255)
                danger_detected = True
            else:
                color = (0, 255, 0)
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"Class {cls_id}: {distance:.2f}m ({conf:.2f})"
            cv2.putText(frame, label, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        if danger_detected:
            cv2.putText(frame, "VEHICLE TOO CLOSE!", (50, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        
        return frame
    
    def run(self):
        print("Starting Vehicle Distance System...")
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            processed = self.process_frame(frame)
            cv2.imshow('Vehicle Detection', processed)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()

# Usage
if __name__ == "__main__":
    system = VehicleDistanceSystem(
        model_path="models/best.pt",
        video_source=0
    )
    system.run()
'''
        
        script_path = self.base_dir / "deploy.py"
        with open(script_path, 'w') as f:
            f.write(deployment_code)
        
        print(f"✅ Deployment script created at: {script_path}")
        return script_path
    
    def generate_report(self):
        """Generate training report"""
        report = f"""
{'='*60}
VEHICLE DETECTION TRAINING PIPELINE - REPORT
{'='*60}

Project: {self.project_name}
Directory: {self.base_dir}

DATASET STRUCTURE:
- Training Images: {len(list((self.dataset_dir/'images'/'train').glob('*')))}
- Validation Images: {len(list((self.dataset_dir/'images'/'val').glob('*')))}
- Test Images: {len(list((self.dataset_dir/'images'/'test').glob('*')))}

TRAINED MODELS:
{', '.join([m.name for m in self.models_dir.glob('*.pt')])}

NEXT STEPS:
1. Review training results in: {self.results_dir}
2. Validate model performance
3. Test inference on new images
4. Export model for deployment
5. Use deploy.py for real-time detection

DEPLOYMENT:
python {self.base_dir}/deploy.py

{'='*60}
"""
        
        report_path = self.base_dir / "REPORT.txt"
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(report)
        return report_path


# ==================== MAIN EXECUTION ====================
def main():
    """Complete training pipeline execution"""
    
    print("="*60)
    print("VEHICLE DETECTION TRAINING PIPELINE")
    print("="*60)
    
    # Initialize pipeline
    pipeline = VehicleDetectionTrainingPipeline(project_name="vehicle_detection")
    
    # Step 1: Create sample dataset (replace with real data download)
    print("\n" + "="*60)
    print("STEP 1: DATASET PREPARATION")
    print("="*60)
    
    choice = input("\nChoose dataset option:\n1. Create sample dataset (for testing)\n2. Use existing dataset\n3. Download from Roboflow\nEnter choice (1/2/3): ")
    
    if choice == "1":
        num_samples = int(input("Enter number of samples (default 100): ") or "100")
        pipeline.create_sample_dataset(num_samples=num_samples)
    elif choice == "2":
        print("Make sure your dataset is in the correct structure!")
        print(f"Images: {pipeline.dataset_dir}/images/train")
        print(f"Labels: {pipeline.dataset_dir}/labels/train")
        input("Press Enter when ready...")
    elif choice == "3":
        pipeline.download_dataset("roboflow")
        input("After downloading dataset, press Enter to continue...")
    
    # Step 2: Train model
    print("\n" + "="*60)
    print("STEP 2: MODEL TRAINING")
    print("="*60)
    
    train_choice = input("\nStart training? (y/n): ")
    
    if train_choice.lower() == 'y':
        model_size = input("Model size (n/s/m/l/x, default=n): ") or "n"
        epochs = int(input("Number of epochs (default=100): ") or "100")
        batch_size = int(input("Batch size (default=16): ") or "16")
        
        pipeline.train_model(
            model_size=model_size,
            epochs=epochs,
            batch_size=batch_size
        )
        
        # Step 3: Validate
        print("\n" + "="*60)
        print("STEP 3: MODEL VALIDATION")
        print("="*60)
        pipeline.validate_model()
    
    # Step 4: Create deployment script
    print("\n" + "="*60)
    print("STEP 4: DEPLOYMENT PREPARATION")
    print("="*60)
    pipeline.create_deployment_script()
    
    # Step 5: Generate report
    print("\n" + "="*60)
    print("STEP 5: GENERATING REPORT")
    print("="*60)
    pipeline.generate_report()
    
    print("\n✅ Pipeline Complete!")
    print(f"📁 All files saved to: {pipeline.base_dir}")

if __name__ == "__main__":
    main()
