"""
Smart City Traffic & Crowd Prediction System
Integrated AI system combining LSTM for traffic prediction
and YOLO for crowd detection with resource allocation
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import json
import warnings
warnings.filterwarnings('ignore')

from lstm_model import TrafficPredictionModel
from crowd_detection import CrowdDetectionModel


class SmartCityPredictor:
    """
    Integrated Smart City AI System
    Combines traffic prediction and crowd analysis
    """

    def __init__(self):
        self.traffic_model = TrafficPredictionModel(sequence_length=24)
        self.crowd_detector = CrowdDetectionModel(model_size='yolov8n.pt')
        self.predictions = {}

    def initialize_models(self, traffic_data_path):
        """Initialize and train both models"""
        print("=" * 60)
        print("Initializing Smart City AI System")
        print("=" * 60)

        # Initialize YOLO
        print("\n[1/3] Loading YOLO crowd detection model...")
        self.crowd_detector.load_model()

        # Load traffic data
        df = self.traffic_model.load_and_preprocess_data(traffic_data_path)
        print(f"Loaded {len(df)} traffic records")

        return df

    def predict_traffic(self, traffic_data_path, hours_ahead=24):
        """Predict traffic for next N hours"""
        print("\n[2/3] Training Traffic Prediction Model...")

        # Train the model
        self.traffic_model.train(
            filepath=traffic_data_path,
            epochs=30,
            batch_size=32,
            verbose=0
        )

        # Generate future predictions
        print(f"\nPredicting traffic for {hours_ahead} hours ahead...")

        # Last known data point for prediction
        df = self.traffic_model.load_and_preprocess_data(traffic_data_path)
        df = self.traffic_model.create_features(df)

        # Get the last sequence for prediction
        feature_columns = ['Vehicles', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
                          'month_sin', 'month_cos', 'is_weekend']

        # Scale features
        scaled_data = self.traffic_model.scaler.transform(df[feature_columns].tail(24))

        predictions = []
        current_sequence = scaled_data.reshape(1, 24, -1)

        for hour in range(hours_ahead):
            # Predict next hour
            pred = self.traffic_model.model.predict(current_sequence, verbose=0)

            # Store prediction
            predictions.append(pred[0, 0])

            # Update sequence
            current_sequence = np.roll(current_sequence, -1, axis=1)
            current_sequence[0, -1, :] = pred[0]

        # Inverse transform
        dummy = np.zeros((len(predictions), 8))
        dummy[:, 0] = np.array(predictions)
        traffic_predictions = self.traffic_model.scaler.inverse_transform(dummy)[:, 0]

        self.predictions['traffic'] = traffic_predictions

        return traffic_predictions

    def analyze_crowd_patterns(self, image_folder, sample_size=100):
        """Analyze crowd patterns from images"""
        print("\n[3/3] Analyzing crowd patterns...")

        # Sample images
        from pathlib import Path
        all_images = list(Path(image_folder).glob('*.jpg'))
        sample_images = all_images[:min(sample_size, len(all_images))]

        density_counts = []

        for img_path in sample_images:
            result = self.crowd_detector.analyze_crowd_density(str(img_path))
            density_counts.append(result['count'])

        avg_crowd = np.mean(density_counts)
        max_crowd = np.max(density_counts)

        # Determine risk level
        if avg_crowd < 5:
            risk_level = "LOW"
            recommendation = "Normal operations"
        elif avg_crowd < 15:
            risk_level = "MODERATE"
            recommendation = "Increase monitoring"
        elif avg_crowd < 30:
            risk_level = "HIGH"
            recommendation = "Deploy additional resources"
        else:
            risk_level = "CRITICAL"
            recommendation = "Immediate intervention required"

        self.predictions['crowd'] = {
            'average_count': avg_crowd,
            'max_count': max_crowd,
            'risk_level': risk_level,
            'recommendation': recommendation
        }

        print(f"Average Crowd: {avg_crowd:.1f} people")
        print(f"Risk Level: {risk_level}")
        print(f"Recommendation: {recommendation}")

        return self.predictions['crowd']

    def generate_resource_allocation_plan(self):
        """Generate resource allocation based on predictions"""
        print("\n" + "=" * 60)
        print("Generating Resource Allocation Plan")
        print("=" * 60)

        traffic_pred = self.predictions.get('traffic', [])
        crowd_info = self.predictions.get('crowd', {})

        # Calculate average predicted traffic
        if len(traffic_pred) > 0:
            avg_traffic = np.mean(traffic_pred)
            peak_traffic = np.max(traffic_pred)
        else:
            avg_traffic = peak_traffic = 0

        # Determine resource levels
        # Based on traffic volume
        if avg_traffic < 15:
            traffic_alert = "GREEN"
            resources_needed = 2  # normal staff
        elif avg_traffic < 25:
            traffic_alert = "YELLOW"
            resources_needed = 4
        else:
            traffic_alert = "RED"
            resources_needed = 6

        # Adjust based on crowd
        crowd_level = crowd_info.get('risk_level', 'LOW')

        if crowd_level == 'CRITICAL':
            resources_needed += 4
        elif crowd_level == 'HIGH':
            resources_needed += 2

        # Generate plan
        plan = {
            'generated_at': datetime.now().isoformat(),
            'traffic_prediction': {
                'average_hourly': round(float(avg_traffic), 1),
                'peak_predicted': round(float(peak_traffic), 1),
                'alert_level': traffic_alert
            },
            'crowd_analysis': crowd_info,
            'resource_allocation': {
                'security_personnel': resources_needed,
                'traffic_officials': max(2, resources_needed // 2),
                'medical_units': max(1, resources_needed // 3),
                'public_transport_buses': max(2, resources_needed)
            },
            'recommendations': []

        }

        # Add recommendations
        if traffic_alert == 'RED':
            plan['recommendations'].append("Activate traffic diversion routes")
        if crowd_level in ['HIGH', 'CRITICAL']:
            plan['recommendations'].append("Implement crowd control measures")
        if avg_traffic > 20:
            plan['recommendations'].append("Extend public transport frequency")

        self.predictions['allocation_plan'] = plan

        # Display plan
        print(json.dumps(plan, indent=2))

        return plan

    def create_dashboard(self, output_path):
        """Create visualization dashboard"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Traffic predictions
        if 'traffic' in self.predictions and len(self.predictions['traffic']) > 0:
            ax1 = axes[0, 0]
            ax1.plot(self.predictions['traffic'], 'b-', linewidth=2)
            ax1.axhline(y=np.mean(self.predictions['traffic']), color='r',
                      linestyle='--', label=f'Mean: {np.mean(self.predictions["traffic"]):.1f}')
            ax1.set_title('Traffic Predictions (Next 24 Hours)')
            ax1.set_xlabel('Hours Ahead')
            ax1.set_ylabel('Vehicle Count')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

        # Risk gauge
        ax2 = axes[0, 1]
        crowd_info = self.predictions.get('crowd', {})
        risk = crowd_info.get('risk_level', 'UNKNOWN')

        colors = {'LOW': 'green', 'MODERATE': 'yellow', 'HIGH': 'orange', 'CRITICAL': 'red'}
        color = colors.get(risk, 'gray')

        ax2.barh(['Risk Level'], [1], color=color, alpha=0.6)
        ax2.text(0.5, 0.5, risk, ha='center', va='center', fontsize=20, fontweight='bold')
        ax2.set_xlim(0, 1)
        ax2.set_title('Current Risk Assessment')
        ax2.axis('off')

        # Resource allocation
        ax3 = axes[1, 0]
        plan = self.predictions.get('allocation_plan', {})
        resources = plan.get('resource_allocation', {})

        if resources:
            categories = list(resources.keys())
            values = list(resources.values())
            bars = ax3.bar(categories, values, color=['#3498db', '#2ecc71', '#e74c3c', '#9b59b6'])
            ax3.set_title('Recommended Resources')
            ax3.set_ylabel('Count')
            ax3.tick_params(axis='x', rotation=45)

        # Summary text
        ax4 = axes[1, 1]
        ax4.axis('off')

        summary_text = f"""Smart City Summary
━━━━━━━━━━━━━━━━━━━
Model: LSTM + YOLOv8
Traffic Alert: {plan.get('traffic_prediction', {}).get('alert_level', 'N/A')}
Crowd Risk: {risk}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}
"""

        ax4.text(0.1, 0.5, summary_text, fontsize=12, fontfamily='monospace',
               verticalalignment='center')

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.show()

        print(f"\nDashboard saved to {output_path}")


def main():
    """Main execution"""
    # Paths
    BASE_DIR = r"C:\Users\RISHAN\OneDrive\Desktop\smart city"
    TRAFFIC_DATA = f"{BASE_DIR}\\dataset\\traffic.csv"
    CROWD_IMAGES = f"{BASE_DIR}\\dataset\\CrowdHuman Cropped\\Dataset CrowdHuman\\crowd"
    MODEL_DIR = f"{BASE_DIR}\\model"

    # Initialize predictor
    predictor = SmartCityPredictor()

    # Run pipeline
    predictor.initialize_models(TRAFFIC_DATA)
    predictor.predict_traffic(TRAFFIC_DATA, hours_ahead=24)
    predictor.analyze_crowd_patterns(CROWD_IMAGES, sample_size=50)
    predictor.generate_resource_allocation_plan()

    # Create dashboard
    dashboard_path = f"{MODEL_DIR}\\smart_city_dashboard.png"
    predictor.create_dashboard(dashboard_path)

    # Save predictions
    predictions_file = f"{MODEL_DIR}\\predictions.json"
    with open(predictions_file, 'w') as f:
        json.dump(predictor.predictions, f, indent=2)

    print(f"\nPredictions saved to {predictions_file}")
    print("\n✓ Smart City AI System Complete!")

    return predictor


if __name__ == "__main__":
    predictor = main()