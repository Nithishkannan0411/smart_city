"""
LSTM Traffic Prediction Model
Predicts vehicle counts at intersections using historical traffic data
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# TensorFlow imports
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

print("TensorFlow version:", tf.__version__)


class TrafficPredictionModel:
    """LSTM-based traffic flow prediction model"""

    def __init__(self, sequence_length=24, test_size=0.2):
        """
        Args:
            sequence_length: Number of timesteps to look back
            test_size: Fraction of data for testing
        """
        self.sequence_length = sequence_length
        self.test_size = test_size
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None
        self.history = None

    def load_and_preprocess_data(self, filepath):
        """Load and preprocess traffic data from CSV"""
        print("Loading traffic data...")

        # Load data
        df = pd.read_csv(filepath)
        df['DateTime'] = pd.to_datetime(df['DateTime'])
        df = df.sort_values('DateTime').reset_index(drop=True)

        # Filter for junction 1 (can be modified for other junctions)
        df_junction = df[df['Junction'] == 1].copy()

        print(f"Loaded {len(df_junction)} records for Junction 1")
        print(f"Date range: {df_junction['DateTime'].min()} to {df_junction['DateTime'].max()}")

        return df_junction

    def create_features(self, df):
        """Create temporal features from datetime"""
        df = df.copy()

        # Extract time-based features
        df['hour'] = df['DateTime'].dt.hour
        df['day_of_week'] = df['DateTime'].dt.dayofweek
        df['month'] = df['DateTime'].dt.month
        df['day_of_month'] = df['DateTime'].dt.day
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

        # Cyclical encoding for periodic features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        return df

    def create_sequences(self, data):
        """Create sequences for LSTM training"""
        X, y = [], []

        for i in range(len(data) - self.sequence_length):
            X.append(data[i:(i + self.sequence_length)])
            y.append(data[i + self.sequence_length])

        return np.array(X), np.array(y)

    def build_model(self, n_features):
        """Build LSTM model architecture"""
        model = Sequential([
            # First LSTM layer
            LSTM(128, return_sequences=True, input_shape=(self.sequence_length, n_features)),
            Dropout(0.2),

            # Second LSTM layer
            LSTM(64, return_sequences=True),
            Dropout(0.2),

            # Third LSTM layer
            LSTM(32, return_sequences=False),
            Dropout(0.2),

            # Dense layers
            Dense(32, activation='relu'),
            Dropout(0.1),
            Dense(16, activation='relu'),

            # Output layer
            Dense(1)
        ])

        # Compile with Adam optimizer
        optimizer = Adam(learning_rate=0.001)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

        self.model = model
        return model

    def prepare_data(self, filepath):
        """Prepare data for training"""
        # Load and preprocess
        df = self.load_and_preprocess_data(filepath)
        df = self.create_features(df)

        # Select features for model
        feature_columns = ['Vehicles', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
                        'month_sin', 'month_cos', 'is_weekend']

        # Scale features
        scaled_data = self.scaler.fit_transform(df[feature_columns])

        # Create sequences
        X, y = self.create_sequences(scaled_data)

        # Split train/test
        split_idx = int(len(X) * (1 - self.test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        print(f"Sequence shape: {X_train.shape}")

        return X_train, X_test, y_train, y_test, self.scaler

    def train(self, filepath, epochs=50, batch_size=32, verbose=1):
        """Train the model"""
        # Prepare data
        X_train, X_test, y_train, y_test, scaler = self.prepare_data(filepath)

        # Build model
        n_features = X_train.shape[2]
        self.build_model(n_features)

        print("\nModel Architecture:")
        self.model.summary()

        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        ]

        # Train
        print("\nTraining model...")
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.15,
            callbacks=callbacks,
            verbose=verbose
        )

        # Evaluate
        train_loss = self.model.evaluate(X_train, y_train, verbose=0)
        test_loss = self.model.evaluate(X_test, y_test, verbose=0)

        print(f"\nTrain Loss (MSE): {train_loss[0]:.4f}")
        print(f"Test Loss (MSE): {test_loss[0]:.4f}")

        return self.history

    def predict(self, X_test):
        """Make predictions"""
        predictions = self.model.predict(X_test, verbose=0)

        # Inverse transform to get actual values
        dummy = np.zeros((len(predictions), 8))
        dummy[:, 0] = predictions.flatten()

        return self.scaler.inverse_transform(dummy)[:, 0]

    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        predictions = self.predict(X_test)

        # Get actual values
        dummy = np.zeros((len(y_test), 8))
        dummy[:, 0] = y_test[:, 0]
        actual = self.scaler.inverse_transform(dummy)[:, 0]

        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(actual, predictions))
        mae = mean_absolute_error(actual, predictions)

        print(f"\n=== Model Evaluation ===")
        print(f"RMSE: {rmse:.2f} vehicles")
        print(f"MAE: {mae:.2f} vehicles")
        print(f"MAPE: {np.mean(np.abs((actual - predictions) / actual)) * 100:.2f}%")

        return {'rmse': rmse, 'mae': mae, 'predictions': predictions, 'actual': actual}

    def plot_training_history(self):
        """Plot training history"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Loss
        axes[0].plot(self.history.history['loss'], label='Training Loss')
        axes[0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss (MSE)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # MAE
        axes[1].plot(self.history.history['mae'], label='Training MAE')
        axes[1].plot(self.history.history['val_mae'], label='Validation MAE')
        axes[1].set_title('Model MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('training_history.png', dpi=150)
        plt.show()

    def plot_predictions(self, actual, predictions, samples=200):
        """Plot predictions vs actual"""
        fig, ax = plt.subplots(figsize=(14, 6))

        x = range(min(samples, len(actual)))
        ax.plot(x, actual[:samples], label='Actual', alpha=0.8, linewidth=2)
        ax.plot(x, predictions[:samples], label='Predicted', alpha=0.8, linewidth=2)

        ax.set_title('Traffic Flow Prediction vs Actual')
        ax.set_xlabel('Time Steps')
        ax.set_ylabel('Vehicle Count')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('predictions.png', dpi=150)
        plt.show()


def main():
    """Main training pipeline"""
    # Configuration
    DATA_PATH = r"C:\Users\RISHAN\OneDrive\Desktop\smart city\dataset\traffic.csv"
    MODEL_PATH = r"C:\Users\RISHAN\OneDrive\Desktop\smart city\model"

    # Initialize model
    model = TrafficPredictionModel(sequence_length=24)

    # Train
    history = model.train(
        filepath=DATA_PATH,
        epochs=50,
        batch_size=32,
        verbose=1
    )

    # Save model
    model.model.save(f"{MODEL_PATH}/traffic_lstm_model.h5")
    print(f"\nModel saved to {MODEL_PATH}/traffic_lstm_model.h5")

    # Plot results
    model.plot_training_history()

    return model


if __name__ == "__main__":
    model = main()