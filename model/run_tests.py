"""
Smart City AI - Testing & Evaluation Script
Tests LSTM traffic model and YOLO crowd detection
Saves all results to results folder
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path

# Suppress TF warnings
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from ultralytics import YOLO

BASE = Path(r"C:\Users\RISHAN\OneDrive\Desktop\smart city")
RESULT_DIR = BASE / "model" / "results"
DATA_DIR = BASE / "dataset"


def test_lstm_model():
    """Test LSTM traffic prediction model"""
    print("\n[TEST 1] LSTM Traffic Prediction Model")
    print("-" * 40)

    # Load traffic data
    df = pd.read_csv(DATA_DIR / "traffic.csv")
    df["DateTime"] = pd.to_datetime(df["DateTime"])
    df_j1 = df[df["Junction"] == 1].sort_values("DateTime").reset_index(drop=True)

    print(f"Data loaded: {len(df_j1)} records")

    # Feature engineering
    df_j1["hour"] = df_j1["DateTime"].dt.hour
    df_j1["day_of_week"] = df_j1["DateTime"].dt.dayofweek
    df_j1["month"] = df_j1["DateTime"].dt.month
    df_j1["is_weekend"] = (df_j1["day_of_week"] >= 5).astype(int)

    df_j1["hour_sin"] = np.sin(2 * np.pi * df_j1["hour"] / 24)
    df_j1["hour_cos"] = np.cos(2 * np.pi * df_j1["hour"] / 24)
    df_j1["dow_sin"] = np.sin(2 * np.pi * df_j1["day_of_week"] / 7)
    df_j1["dow_cos"] = np.cos(2 * np.pi * df_j1["day_of_week"] / 7)
    df_j1["month_sin"] = np.sin(2 * np.pi * df_j1["month"] / 12)
    df_j1["month_cos"] = np.cos(2 * np.pi * df_j1["month"] / 12)

    feature_cols = ["Vehicles", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
                  "month_sin", "month_cos", "is_weekend"]

    # Scale
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df_j1[feature_cols])

    # Create sequences
    SEQ_LEN = 24
    X, y = [], []
    for i in range(len(scaled) - SEQ_LEN):
        X.append(scaled[i:i + SEQ_LEN])
        y.append(scaled[i + SEQ_LEN, 0])
    X, y = np.array(X), np.array(y)

    # Test split
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # Load model
    model_path = RESULT_DIR.parent / "traffic_lstm.keras"
    lstm_model = load_model(str(model_path))
    print(f"Model loaded: {model_path.name}")

    # Evaluate
    loss = lstm_model.evaluate(X_test, y_test, verbose=0)
    print(f"Test MSE: {loss[0]:.6f}")
    print(f"Test MAE: {loss[1]:.6f}")

    # Predictions
    y_pred_scaled = lstm_model.predict(X_test, verbose=0)

    # Inverse transform
    def inverse_transform(scaled_vals, scaler_obj, feat_cols):
        dummy = np.zeros((len(scaled_vals), len(feat_cols)))
        dummy[:, 0] = scaled_vals.flatten()
        return scaler_obj.inverse_transform(dummy)[:, 0]

    y_pred_real = inverse_transform(y_pred_scaled, scaler, feature_cols)
    y_actual_real = inverse_transform(y_test, scaler, feature_cols)

    # Metrics
    rmse = np.sqrt(mean_squared_error(y_actual_real, y_pred_real))
    mae = mean_absolute_error(y_actual_real, y_pred_real)
    r2 = r2_score(y_actual_real, y_pred_real)
    mape = np.mean(np.abs((y_actual_real - y_pred_real) / (y_actual_real + 1))) * 100

    lstm_metrics = {
        "test_mse": float(loss[0]),
        "test_mae": float(loss[1]),
        "test_rmse": float(rmse),
        "test_mae_display": float(mae),
        "test_r2": float(r2),
        "test_mape_percent": float(mape)
    }

    print(f"RMSE: {rmse:.2f} vehicles")
    print(f"Real MAE: {mae:.2f} vehicles")
    print(f"R2 Score: {r2:.4f}")
    print(f"MAPE: {mape:.2f}%")

    # 24-hour forecast
    last_seq = scaled[-SEQ_LEN:]
    forecasts = []
    for _ in range(24):
        p = lstm_model.predict(last_seq.reshape(1, SEQ_LEN, -1), verbose=0)
        forecasts.append(p[0, 0])
        last_seq = np.roll(last_seq, -1, axis=0)
        last_seq[-1, 0] = p[0, 0]

    forecast_real = inverse_transform(np.array(forecasts), scaler, feature_cols)

    print("\n24-Hour Traffic Forecast:")
    for i, v in enumerate(forecast_real):
        if i < 12:
            print(f"  Hour {i+1:2d}: {v:6.1f} vehicles")

    return lstm_metrics, y_actual_real, y_pred_real, forecast_real


def test_yolo_model():
    """Test YOLO crowd detection model"""
    print("\n[TEST 2] YOLO Crowd Detection")
    print("-" * 40)

    yolo = YOLO("yolov8n.pt")
    print("YOLO model loaded: yolov8n.pt")

    crowd_folder = DATA_DIR / "CrowdHuman Cropped/Dataset CrowdHuman/crowd"
    test_images = list(crowd_folder.glob("*.jpg"))[:100]

    yolo_results = []
    print(f"Testing on {len(test_images)} images...")

    for img_path in test_images:
        try:
            results = yolo(str(img_path), conf=0.25, verbose=False)
            count = 0
            for r in results:
                for box in r.boxes:
                    if int(box.cls[0]) == 0:
                        count += 1
            conf = float(results[0].boxes.conf[0]) if count > 0 else 0.0
            yolo_results.append({
                "image": img_path.name,
                "count": count,
                "confidence": conf
            })
        except Exception as e:
            print(f"Error: {img_path.name}: {e}")

    df_yolo = pd.DataFrame(yolo_results)

    yolo_stats = {
        "images_tested": len(df_yolo),
        "total_people_detected": int(df_yolo["count"].sum()),
        "average_count": float(df_yolo["count"].mean()),
        "median_count": float(df_yolo["count"].median()),
        "std_count": float(df_yolo["count"].std()),
        "min_count": int(df_yolo["count"].min()),
        "max_count": int(df_yolo["count"].max()),
        "zero_detection_count": int((df_yolo["count"] == 0).sum())
    }

    print(f"Images tested: {yolo_stats['images_tested']}")
    print(f"Total people: {yolo_stats['total_people_detected']}")
    print(f"Average per image: {yolo_stats['average_count']:.1f}")
    print(f"Std dev: {yolo_stats['std_count']:.1f}")
    print(f"Min: {yolo_stats['min_count']}, Max: {yolo_stats['max_count']}")

    return yolo_stats, df_yolo


def create_visualizations(lstm_results, yolo_results):
    """Create evaluation charts"""
    print("\n[TEST 3] Generating Charts")
    print("-" * 40)

    lstm_metrics, y_actual, y_pred, forecast = lstm_results
    yolo_stats, df_yolo = yolo_results

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # 1: Traffic Prediction vs Actual
    ax1 = axes[0, 0]
    ax1.plot(y_actual[:100], "b-", alpha=0.7, label="Actual", linewidth=1.5)
    ax1.plot(y_pred[:100], "r--", alpha=0.7, label="Predicted", linewidth=1.5)
    ax1.set_title("Traffic: Actual vs Predicted (100 samples)")
    ax1.set_xlabel("Time Step")
    ax1.set_ylabel("Vehicles")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2: Error Distribution
    ax2 = axes[0, 1]
    errors = y_actual - y_pred
    ax2.hist(errors, bins=50, edgecolor="black", alpha=0.7, color="steelblue")
    ax2.axvline(x=0, color="r", linestyle="--", linewidth=2)
    ax2.set_title("Traffic Prediction Errors")
    ax2.set_xlabel("Error (Actual - Predicted)")
    ax2.set_ylabel("Frequency")
    ax2.grid(True, alpha=0.3)

    # 3: Scatter Plot
    ax3 = axes[0, 2]
    ax3.scatter(y_actual, y_pred, alpha=0.3, s=10)
    ax3.plot([0, 80], [0, 80], "r--", linewidth=2, label="Perfect")
    ax3.set_title("Actual vs Predicted Scatter")
    ax3.set_xlabel("Actual Vehicles")
    ax3.set_ylabel("Predicted Vehicles")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4: YOLO Distribution
    ax4 = axes[1, 0]
    ax4.hist(df_yolo["count"], bins=20, edgecolor="black", alpha=0.7, color="green")
    ax4.axvline(x=df_yolo["count"].mean(), color="r", linestyle="--",
                linewidth=2, label=f"Mean: {df_yolo['count'].mean():.1f}")
    ax4.set_title("Crowd Count Distribution")
    ax4.set_xlabel("People Count")
    ax4.set_ylabel("Frequency")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 5: 24-Hour Forecast
    ax5 = axes[1, 1]
    ax5.fill_between(range(1, 25), forecast, alpha=0.3, color="blue")
    ax5.plot(range(1, 25), forecast, "b-o", linewidth=2, markersize=5)
    ax5.axhline(y=np.mean(forecast), color="r", linestyle="--",
                label=f"Avg: {np.mean(forecast):.1f}")
    ax5.set_title("24-Hour Traffic Forecast")
    ax5.set_xlabel("Hour Ahead")
    ax5.set_ylabel("Vehicles")
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # 6: Summary
    ax6 = axes[1, 2]
    ax6.axis("off")
    summary = f"""
LSTM Traffic Model:
─────────────────
MSE:     {lstm_metrics['test_mse']:.6f}
RMSE:    {lstm_metrics['test_rmse']:.2f} vehicles
MAE:     {lstm_metrics['test_mae_display']:.2f} vehicles
R2:      {lstm_metrics['test_r2']:.4f}
MAPE:    {lstm_metrics['test_mape_percent']:.2f}%

YOLO Crowd Model:
─────────────────
Images:  {yolo_stats['images_tested']}
Avg:     {yolo_stats['average_count']:.1f} people
Max:     {yolo_stats['max_count']} people

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}
"""
    ax6.text(0.1, 0.5, summary, transform=ax6.transAxes,
             fontsize=10, fontfamily="monospace",
             verticalalignment="center",
             bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    plt.tight_layout()
    plt.savefig(RESULT_DIR / "evaluation_charts.png", dpi=150, bbox_inches="tight")
    print(f"Saved: evaluation_charts.png")


def save_results(lstm_results, yolo_results):
    """Save all results to files"""
    print("\n[TEST 4] Saving Results")
    print("-" * 40)

    lstm_metrics, y_actual, y_pred, forecast = lstm_results
    yolo_stats, df_yolo = yolo_results

    # Save traffic predictions
    traffic_df = pd.DataFrame({
        "actual_vehicles": y_actual[:200],
        "predicted_vehicles": y_pred[:200],
        "error": y_actual[:200] - y_pred[:200]
    })
    traffic_df.to_csv(RESULT_DIR / "traffic_predictions.csv", index=False)
    print("Saved: traffic_predictions.csv")

    # Save YOLO results
    df_yolo.to_csv(RESULT_DIR / "crowd_predictions.csv", index=False)
    print("Saved: crowd_predictions.csv")

    # Save forecast
    forecast_df = pd.DataFrame({
        "hour": range(1, 25),
        "predicted_vehicles": forecast
    })
    forecast_df.to_csv(RESULT_DIR / "traffic_forecast.csv", index=False)
    print("Saved: traffic_forecast.csv")

    # Save test report
    test_report = {
        "test_date": datetime.now().isoformat(),
        "lstm_model": {
            "model_file": "traffic_lstm.keras",
            "metrics": lstm_metrics,
            "test_samples": len(y_actual)
        },
        "yolo_model": {
            "model_name": "yolov8n.pt",
            "stats": yolo_stats
        }
    }

    with open(RESULT_DIR / "test_report.json", "w") as f:
        json.dump(test_report, f, indent=2)
    print("Saved: test_report.json")


def main():
    print("=" * 60)
    print("SMART CITY AI - TESTING & EVALUATION")
    print("=" * 60)

    # Run tests
    lstm_results = test_lstm_model()
    yolo_results = test_yolo_model()

    # Visualizations
    create_visualizations(lstm_results, yolo_results)

    # Save results
    save_results(lstm_results, yolo_results)

    print("\n" + "=" * 60)
    print("ALL TESTS COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"Results saved to: {RESULT_DIR}")


if __name__ == "__main__":
    main()