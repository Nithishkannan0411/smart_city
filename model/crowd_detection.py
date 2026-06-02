"""
YOLO-Based Crowd Detection & Density Estimation Model
Uses YOLOv8 for real-time people counting and crowd analysis
"""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Ultralytics YOLO
from ultralytics import YOLO


class CrowdDetectionModel:
    """YOLOv8-based crowd detection and analysis"""

    def __init__(self, model_size='yolov8n.pt'):
        """
        Args:
            model_size: YOLO model variant
                     yolov8n.pt - Nano (fastest)
                     yolov8s.pt - Small
                     yolov8m.pt - Medium
                     yolov8l.pt - Large
        """
        self.model_size = model_size
        self.model = None
        self.class_names = ['person']

    def load_model(self):
        """Load YOLO model"""
        print(f"Loading YOLO model: {self.model_size}")
        try:
            self.model = YOLO(self.model_size)
            print("Model loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

    def detect_single_image(self, image_path, conf_threshold=0.25):
        """
        Detect people in a single image

        Args:
            image_path: Path to image file
            conf_threshold: Confidence threshold for detections

        Returns:
            dict with count, boxes, confidences
        """
        if self.model is None:
            self.load_model()

        # Run inference
        results = self.model(image_path, conf=conf_threshold, verbose=False)

        # Extract detections
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                if int(box.cls[0]) == 0:  # person class
                    detections.append({
                        'bbox': box.xyxy[0].cpu().numpy(),
                        'confidence': float(box.conf[0]),
                        'class': int(box.cls[0])
                    })

        return {
            'count': len(detections),
            'detections': detections,
            'image_path': str(image_path)
        }

    def detect_batch(self, image_folder, conf_threshold=0.25):
        """
        Detect people in multiple images

        Args:
            image_folder: Path to folder containing images
            conf_threshold: Confidence threshold

        Returns:
            DataFrame with detection results
        """
        if self.model is None:
            self.load_model()

        # Get all images
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
        image_paths = []

        for ext in image_extensions:
            image_paths.extend(Path(image_folder).glob(ext))

        print(f"Processing {len(image_paths)} images...")

        results = []
        for img_path in tqdm(image_paths, desc="Detecting"):
            try:
                det = self.detect_single_image(str(img_path), conf_threshold)
                results.append({
                    'image': img_path.name,
                    'count': det['count'],
                    'avg_confidence': np.mean([d['confidence'] for d in det['detections']] or [0])
                })
            except Exception as e:
                print(f"Error processing {img_path}: {e}")

        df = pd.DataFrame(results)
        print(f"\nProcessed {len(df)} images")
        print(f"Average people per image: {df['count'].mean():.2f}")
        print(f"Max people detected: {df['count'].max()}")

        return df

    def analyze_crowd_density(self, image_path, conf_threshold=0.25):
        """
        Analyze crowd density and movement patterns

        Args:
            image_path: Path to image
            conf_threshold: Confidence threshold

        Returns:
            dict with density analysis
        """
        detection = self.detect_single_image(image_path, conf_threshold)

        # Load image for analysis
        img = cv2.imread(str(image_path))
        img_height, img_width = img.shape[:2]
        image_area = img_height * img_width

        # Calculate density metrics
        bbox_areas = []
        centroid_x, centroid_y = [], []

        for det in detection['detections']:
            bbox = det['bbox']
            bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            bbox_areas.append(bbox_area)

            # Centroid of bounding box
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[3] - bbox[1]) / 2
            centroid_x.append(cx)
            centroid_y.append(cy)

        # Calculate spread (dispersion of people)
        if len(centroid_x) > 1:
            spread_x = np.std(centroid_x)
            spread_y = np.std(centroid_y)
            overall_spread = np.sqrt(spread_x**2 + spread_y**2)
        else:
            spread_x = spread_y = overall_spread = 0

        return {
            'count': detection['count'],
            'image_area': image_area,
            'people_per_pixel': detection['count'] / image_area * 1e6,  # per million pixels
            'avg_bbox_area': np.mean(bbox_areas) if bbox_areas else 0,
            'spread': overall_spread,
            'density_level': self._classify_density(detection['count']),
            'centroids': list(zip(centroid_x, centroid_y)) if centroid_x else []
        }

    def _classify_density(self, count):
        """Classify crowd density level"""
        if count < 5:
            return 'Low'
        elif count < 15:
            return 'Medium'
        elif count < 30:
            return 'High'
        else:
            return 'Very High'

    def visualize_detections(self, image_path, output_path=None):
        """
        Draw detection boxes on image

        Args:
            image_path: Input image path
            output_path: Output path (optional)

        Returns:
            Annotated image
        """
        detection = self.detect_single_image(image_path)

        # Load image
        img = cv2.imread(str(image_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Draw boxes
        for det in detection['detections']:
            bbox = det['bbox']
            conf = det['confidence']

            # Draw rectangle
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Add label
            label = f"Person: {conf:.2f}"
            cv2.putText(img, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Add count text
        cv2.putText(img, f"Count: {detection['count']}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Save if output path provided
        if output_path:
            cv2.imwrite(output_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        return img

    def estimate_traffic_from_video(self, video_path, sample_interval=30):
        """
        Estimate traffic/crowd density from video frames

        Args:
            video_path: Path to video file
            sample_interval: Frame sampling interval

        Returns:
            DataFrame with frame-wise counts
        """
        if self.model is None:
            self.load_model()

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        results = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_interval == 0:
                # Save temporary frame
                temp_path = f"temp_frame_{frame_idx}.jpg"
                cv2.imwrite(temp_path, frame)

                # Detect
                detection = self.detect_single_image(temp_path, conf_threshold=0.25)

                results.append({
                    'frame': frame_idx,
                    'count': detection['count'],
                    'timestamp': frame_idx / cap.get(cv2.CAP_PROP_FPS)
                })

                # Clean temp file
                if os.path.exists(temp_path):
                    os.remove(temp_path)

            frame_idx += 1

        cap.release()

        df = pd.DataFrame(results)
        print(f"Analyzed {len(df)} frames")
        print(f"Average count: {df['count'].mean():.2f}")

        return df


def main():
    """Main detection pipeline"""
    # Configuration
    IMAGE_FOLDER = r"C:\Users\RISHAN\OneDrive\Desktop\smart city\dataset\CrowdHuman Cropped\Dataset CrowdHuman\crowd"
    MODEL_PATH = r"C:\Users\RISHAN\OneDrive\Desktop\smart city\model"

    # Initialize model
    detector = CrowdDetectionModel(model_size='yolov8n.pt')

    # Test on single image
    test_images = list(Path(IMAGE_FOLDER).glob('*.jpg'))[:5]

    if test_images:
        print("\n=== Testing Single Image Detection ===")
        for img_path in test_images:
            result = detector.analyze_crowd_density(str(img_path))
            print(f"{img_path.name}: {result['count']} people - {result['density_level']} density")

        # Batch processing
        print("\n=== Running Batch Detection ===")
        df_results = detector.detect_batch(IMAGE_FOLDER)

        # Save results
        df_results.to_csv(f"{MODEL_PATH}/crowd_detection_results.csv", index=False)
        print(f"\nResults saved to {MODEL_PATH}/crowd_detection_results.csv")

    return detector


if __name__ == "__main__":
    detector = main()