# 🌆 Smart City AI - Urban Traffic & Crowd Prediction System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/TensorFlow-2.21-orange?style=for-the-badge&logo=tensorflow&logoColor=white">
  <img src="https://img.shields.io/badge/YOLO-v8-green?style=for-the-badge">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge">
</p>

An AI-powered smart city system that combines **LSTM neural networks** for traffic flow prediction and **YOLO object detection** for crowd analysis. The system enables urban planners and city administrators to predict traffic congestion and monitor crowd density in real-time.

## 🚀 Features

- **Traffic Prediction**: LSTM-based model predicts vehicle flow up to 24 hours ahead
- **Crowd Detection**: Real-time people counting using YOLOv8
- **Resource Allocation**: AI-generated recommendations for city resources
- **Visualization Dashboard**: Interactive charts and performance metrics

## 📊 Model Performance

### Traffic Prediction (LSTM)
| Metric | Value |
|--------|-------|
| RMSE | 18.92 vehicles |
| MAPE | 22.98% |
| R² Score | 0.3586 |

### Crowd Detection (YOLO)
| Metric | Value |
|--------|-------|
| Average Detection | 9.8 people/image |
| Max Detected | 25 people |
| Precision | High |

## 🏗️ Project Structure

```
smart_city/
├── dataset/
│   ├── traffic.csv                  # Traffic data (48K records, 4 junctions)
│   └── CrowdHuman Cropped/          # Crowd images dataset
├── model/
│   ├── lstm_model.py              # LSTM traffic model
│   ├── crowd_detection.py        # YOLO crowd detection
│   ├── smart_city_system.py      # Integrated system
│   ├── train_models.py          # Training pipeline
│   ├── run_tests.py              # Testing & evaluation
│   ├── traffic_lstm.keras        # Trained LSTM model
│   └── results/                  # Test results & metrics
├── requirements.txt              # Python dependencies
└── README.md                    # This file
```

## 📦 Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Nithishkannan0411/smart_city.git
cd smart_city
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

Core dependencies:
- `tensorflow>=2.12.0` - Deep learning framework
- `ultralytics>=8.0.0` - YOLO object detection
- `opencv-python>=4.7.0` - Computer vision
- `pandas`, `numpy`, `scikit-learn` - Data processing
- `matplotlib`, `seaborn` - Visualization

## 🎯 Usage

### Quick Start - Train Both Models
```python
from model.train_models import main
main()
```

### Individual Model Training

#### LSTM Traffic Model
```python
from model.lstm_model import TrafficPredictionModel

model = TrafficPredictionModel(sequence_length=24)
model.train(
    filepath='dataset/traffic.csv',
    epochs=50,
    batch_size=32
)
```

#### YOLO Crowd Detection
```python
from model.crowd_detection import CrowdDetectionModel

detector = CrowdDetectionModel(model_size='yolov8n.pt')
detector.load_model()

# Single image
result = detector.analyze_crowd_density('image.jpg')

# Folder
results = detector.detect_batch('dataset/CrowdHuman/')
```

### Run Tests & Evaluation
```python
from model.run_tests import main
main()
# Saves results to model/results/
```

### Smart City System Integration
```python
from model.smart_city_system import SmartCityPredictor

predictor = SmartCityPredictor()
predictor.initialize_models('dataset/traffic.csv')
predictor.predict_traffic('dataset/traffic.csv', hours_ahead=24)
predictor.analyze_crowd_patterns('dataset/CrowdHuman/')
predictor.generate_resource_allocation_plan()
```

## 📈 Sample Results

### 24-Hour Traffic Forecast
```
Hour  1:   53.8 vehicles
Hour  2:   46.6 vehicles
Hour  3:   39.8 vehicles
...
Hour 12:   65.1 vehicles  ← Peak
...
Hour 24:   46.4 vehicles
```

### Crowd Analysis
- Average crowd: 9.8 people per image
- Risk levels: LOW (<5), MEDIUM (5-15), HIGH (15-30), CRITICAL (>30)

## 🔧 Technologies Used

| Technology | Purpose |
|------------|---------|
| **Python 3.10+** | Programming language |
| **TensorFlow/Keras** | LSTM neural network |
| **YOLOv8** | Object detection (Ultralytics) |
| **OpenCV** | Image processing |
| **Pandas/NumPy** | Data manipulation |
| **Scikit-learn** | ML utilities |
| **Matplotlib** | Visualization |

## 📋 Dataset Description

### Traffic Data (traffic.csv)
- **Records**: 48,120 hourly observations
- **Features**:
  - `DateTime`: Timestamp
  - `Junction`: Intersection ID (1-4)
  - `Vehicles`: Vehicle count per hour
  - `ID`: Unique record ID
- **Period**: November 2015 onwards
- **Source**: Urban traffic sensors

### Crowd Images (CrowdHuman Dataset)
- **Format**: JPEG images
- **Content**: Crowd scenes for people detection
- **Source**: CrowdHuman benchmark dataset

## 🤖 Model Architecture

### LSTM Traffic Model
```
Input (24 timesteps × 8 features)
    ↓
LSTM(128) + Dropout(0.2)
    ↓
LSTM(64) + Dropout(0.2)
    ↓
LSTM(32)
    ↓
Dense(32) + ReLU
Dense(16) + ReLU
    ↓
Output (1): Predicted vehicle count
```

### YOLO Crowd Model
- Base: YOLOv8 Nano (yolov8n.pt)
- Fine-tuned for person detection (COCO class 0)
- Confidence threshold: 0.25

## 📝 API Reference

### TrafficPredictionModel
```python
TrafficPredictionModel(sequence_length=24, test_size=0.2)
├── load_and_preprocess_data(filepath) -> DataFrame
├── create_features(df) -> DataFrame
├── train(filepath, epochs, batch_size) -> History
├── predict(X_test) -> numpy.ndarray
└── evaluate(X_test, y_test) -> dict
```

### CrowdDetectionModel
```python
CrowdDetectionModel(model_size='yolov8n.pt')
├── load_model() -> bool
├── detect_single_image(image_path, conf_threshold) -> dict
├── detect_batch(image_folder) -> DataFrame
├── analyze_crowd_density(image_path) -> dict
└── visualize_detections(image_path, output_path) -> ndarray
```

## 🔐 License

MIT License - See [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- [Ultralytics](https://ultralytics.com) - YOLO framework
- [CrowdHuman](http://crowdhuman.org/) - Crowd detection dataset
- TensorFlow/Keras team - Deep learning framework

## 👤 Author

**Nithishkannan0411**
- GitHub: [@Nithishkannan0411](https://github.com/Nithishkannan0411)

---

<p align="center">
  Made with ❤️ for Smarter Cities
</p>