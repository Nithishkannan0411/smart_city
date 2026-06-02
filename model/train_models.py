"""
Complete Smart City AI Training Pipeline
Trains both LSTM traffic prediction and YOLO crowd detection models
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path
import json

# Suppress TF warnings
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# YOLO
from ultralytics import YOLO
import cv2


# ============== LSTM Traffic Model ==============

class TrafficLSTM:
    """LSTM model for traffic prediction"""

    def __init__(self, seq_len=24):
        self.seq_len = seq_len
        self.scaler = MinMaxScaler()
        self.model = None

    def create_features(self, df):
        """Extract temporal features"""
        df = df.copy()
        df['hour'] = df['DateTime'].dt.hour
        df['day_of_week'] = df['DateTime'].dt.dayofweek
        df['month'] = df['DateTime'].dt.month
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

        # Cyclical encoding
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        return df

    def create_sequences(self, data):
        """Create sliding window sequences"""
        X, y = [], []
        for i in range(len(data) - self.seq_len):
            X.append(data[i:i + self.seq_len])
            y.append(data[i + self.seq_len, 0])
        return np.array(X), np.array(y)

    def build(self, n_features):
        """Build LSTM architecture"""
        self.model = Sequential([
            LSTM(128, return_sequences=True, input_shape=(self.seq_len, n_features)),
            Dropout(0.2),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32, return_sequences=False),
            Dense(32, activation='relu'),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        self.model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        return self.model

    def train(self, df, epochs=50, batch_size=64):
        """Train the model"""
        df = self.create_features(df)

        feature_cols = ['Vehicles', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'month_sin', 'month_cos', 'is_weekend']
        scaled = self.scaler.fit_transform(df[feature_cols])

        X, y = self.create_sequences(scaled)

        split = int(len(X) * 0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        print(f"Training LSTM on {len(X_train)} samples...")

        self.build(X.shape[2])

        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-6)
        ]

        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.15,
            callbacks=callbacks,
            verbose=0
        )

        # Evaluate
        train_loss = self.model.evaluate(X_train, y_train, verbose=0)
        test_loss = self.model.evaluate(X_test, y_test, verbose=0)

        print(f"Train Loss: {train_loss[0]:.4f}")
        print(f"Test Loss: {test_loss[0]:.4f}")

        return train_loss, test_loss

    def predict_next_hours(self, df, hours=24):
        """Predict next N hours"""
        df = self.create_features(df)
        feature_cols = ['Vehicles', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'month_sin', 'month_cos', 'is_weekend']

        # Fit scaler on all data then transform
        scaled_full = self.scaler.fit_transform(df[feature_cols])
        last_seq = scaled_full[-self.seq_len:]

        predictions = []
        for _ in range(hours):
            pred = self.model.predict(last_seq.reshape(1, self.seq_len, -1), verbose=0)
            predictions.append(pred[0, 0])
            last_seq = np.roll(last_seq, -1, axis=0)
            last_seq[-1, 0] = pred[0, 0]

        # Inverse transform
        dummy = np.zeros((hours, len(feature_cols)))
        dummy[:, 0] = np.array(predictions)
        return self.scaler.inverse_transform(dummy)[:, 0]

    def save(self, path):
        self.model.save(path)


# ============== YOLO Crowd Detector ==============

class CrowdYOLO:
    """YOLO-based crowd detection"""

    def __init__(self, model_name='yolov8n.pt'):
        self.model = YOLO(model_name)

    def detect(self, image_path, conf=0.25):
        """Detect people in image"""
        results = self.model(image_path, conf=conf, verbose=False)

        count = 0
        for r in results:
            boxes = r.boxes
            for box in boxes:
                if int(box.cls[0]) == 0:  # person
                    count += 1

        return count

    def detect_folder(self, folder, sample=None):
        """Detect in folder"""
        images = list(Path(folder).glob('*.jpg'))
        if sample:
            images = images[:sample]

        results = []
        for img in images:
            count = self.detect(str(img))
            results.append({'image': img.name, 'count': count})

        return pd.DataFrame(results)


# ============== Main Pipeline ==============

def main():
    print("=" * 60)
    print("SMART CITY AI TRAINING PIPELINE")
    print("=" * 60)

    BASE_DIR = Path(r"C:\Users\RISHAN\OneDrive\Desktop\smart city")
    MODEL_DIR = BASE_DIR / "model"
    DATA_DIR = BASE_DIR / "dataset"

    # Setup paths
    traffic_csv = DATA_DIR / "traffic.csv"
    crowd_folder = DATA_DIR / "CrowdHuman Cropped/Dataset CrowdHuman/crowd"

    # ---------------------
    # 1. TRAIN LSTM
    # ---------------------
    print("\n[1/2] Training LSTM Traffic Model...")

    # Load traffic data
    df = pd.read_csv(traffic_csv)
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    df = df[df['Junction'] == 1].sort_values('DateTime').reset_index(drop=True)

    print(f"Loaded {len(df)} traffic records")

    # Train
    lstm = TrafficLSTM(seq_len=24)
    train_loss, test_loss = lstm.train(df, epochs=30, batch_size=64)

    # Predict next 24 hours
    predictions = lstm.predict_next_hours(df, hours=24)

    print("\n24-Hour Traffic Forecast:")
    for i, v in enumerate(predictions):
        print(f"  Hour {i+1:2d}: {v:6.1f} vehicles")

    avg_forecast = np.mean(predictions)
    print(f"\nAverage: {avg_forecast:.1f} vehicles/hour")
    print(f"Peak: {np.max(predictions):.1f} vehicles/hour")

    # Save
    lstm.save(str(MODEL_DIR / "traffic_lstm.keras"))
    print("LSTM model saved!")

    # ---------------------
    # 2. DETECT CROWDS
    # ---------------------
    print("\n[2/2] Running YOLO Crowd Detection...")

    detector = CrowdYOLO('yolov8n.pt')

    # Test on sample images
    crowd_results = detector.detect_folder(crowd_folder, sample=50)

    avg_crowd = crowd_results['count'].mean()
    print(f"\nAnalyzed {len(crowd_results)} images")
    print(f"Average crowd: {avg_crowd:.1f} people/image")
    print(f"Max crowd: {crowd_results['count'].max()} people")

    # Save results
    crowd_results.to_csv(MODEL_DIR / "crowd_detections.csv", index=False)

    # ---------------------
    # SUMMARY
    # ---------------------
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    summary = {
        'traffic_model': {
            'train_loss': float(train_loss[0]),
            'test_loss': float(test_loss[0]),
            'forecast_24h': {
                'average': float(avg_forecast),
                'peak': float(np.max(predictions)),
                'predictions': [float(v) for v in predictions]
            }
        },
        'crowd_model': {
            'images_analyzed': len(crowd_results),
            'average_count': float(avg_crowd),
            'max_count': int(crowd_results['count'].max()),
            'min_count': int(crowd_results['count'].min())
        }
    }

    # Save summary
    with open(MODEL_DIR / "training_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print("\nFiles saved:")
    print(f"  - {MODEL_DIR / 'traffic_lstm.keras'}")
    print(f"  - {MODEL_DIR / 'crowd_detections.csv'}")
    print(f"  - {MODEL_DIR / 'training_summary.json'}")

    return summary


if __name__ == "__main__":
    main()