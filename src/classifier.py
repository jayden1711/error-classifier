import re
import pickle
import time
from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from feature_extractor import FeatureExtractor


class TerminalErrorClassifier:
    """
    Real-time error severity classification system using multinomial logistic regression.
    Classifies terminal errors into Critical/Error/Warning/Info categories.
    """
    
    SEVERITY_LEVELS = {
        0: "INFO",
        1: "WARNING",
        2: "ERROR",
        3: "CRITICAL"
    }
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the classifier.
        
        Args:
            model_path: Path to saved model. If None, creates new model.
        """
        self.feature_extractor = FeatureExtractor()
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            multi_class='multinomial',
            solver='lbfgs',
            max_iter=1000,
            random_state=42
        )
        
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
    
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Train the classifier on labeled terminal errors.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (0=INFO, 1=WARNING, 2=ERROR, 3=CRITICAL)
        
        Returns:
            Dictionary with training metrics
        """
        start_time = time.time()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model.fit(X_scaled, y)
        
        # Calculate training metrics
        train_accuracy = self.model.score(X_scaled, y)
        training_time = time.time() - start_time
        
        return {
            "accuracy": train_accuracy,
            "training_time_seconds": training_time,
            "n_samples": len(y),
            "n_features": X.shape[1]
        }
    
    def predict(self, terminal_output: str) -> Dict[str, any]:
        """
        Classify a terminal error message in real-time.
        
        Args:
            terminal_output: Raw terminal output text
        
        Returns:
            Dictionary with prediction, probabilities, and inference time
        """
        start_time = time.time()
        
        # Extract features
        features = self.feature_extractor.extract(terminal_output)
        X = np.array([list(features.values())])
        
        # Scale and predict
        X_scaled = self.scaler.transform(X)
        prediction = self.model.predict(X_scaled)[0]
        probabilities = self.model.predict_proba(X_scaled)[0]
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        return {
            "severity": self.SEVERITY_LEVELS[prediction],
            "severity_code": int(prediction),
            "confidence": float(probabilities[prediction]),
            "probabilities": {
                self.SEVERITY_LEVELS[i]: float(prob) 
                for i, prob in enumerate(probabilities)
            },
            "inference_time_ms": inference_time_ms,
            "features": features
        }
    
    def predict_batch(self, terminal_outputs: list) -> list:
        """
        Classify multiple terminal errors efficiently.
        
        Args:
            terminal_outputs: List of terminal output strings
        
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        # Extract features for all outputs
        all_features = [
            self.feature_extractor.extract(output) 
            for output in terminal_outputs
        ]
        
        # Convert to matrix
        X = np.array([list(f.values()) for f in all_features])
        
        # Batch prediction
        start_time = time.time()
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)
        total_time_ms = (time.time() - start_time) * 1000
        
        # Format results
        for i, (pred, probs, features) in enumerate(zip(predictions, probabilities, all_features)):
            results.append({
                "severity": self.SEVERITY_LEVELS[pred],
                "severity_code": int(pred),
                "confidence": float(probs[pred]),
                "probabilities": {
                    self.SEVERITY_LEVELS[j]: float(prob) 
                    for j, prob in enumerate(probs)
                },
                "features": features
            })
        
        # Add average inference time
        avg_time_ms = total_time_ms / len(terminal_outputs)
        for result in results:
            result["inference_time_ms"] = avg_time_ms
        
        return results
    
    def save_model(self, path: str):
        """Save trained model and scaler to disk."""
        model_data = {
            "model": self.model,
            "scaler": self.scaler,
            "feature_names": self.feature_extractor.get_feature_names()
        }
        
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load trained model and scaler from disk."""
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data["model"]
        self.scaler = model_data["scaler"]
        
        print(f"Model loaded from {path}")
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance scores.
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        feature_names = self.feature_extractor.get_feature_names()
        
        # For logistic regression, use coefficient magnitudes
        importance = np.abs(self.model.coef_).mean(axis=0)
        
        return dict(zip(feature_names, importance))


def main():
    """Demo usage of the classifier"""
    from data_generator import generate_sample_data
    
    # Generate sample training data
    print("Generating sample training data...")
    X_train, y_train, sample_errors = generate_sample_data(n_samples=1000)
    
    # Initialize and train classifier
    print("\nTraining classifier...")
    classifier = TerminalErrorClassifier()
    metrics = classifier.train(X_train, y_train)
    
    print(f"\nTraining Results:")
    print(f"  Accuracy: {metrics['accuracy']:.2%}")
    print(f"  Training time: {metrics['training_time_seconds']:.3f}s")
    print(f"  Samples: {metrics['n_samples']}")
    print(f"  Features: {metrics['n_features']}")
    
    # Test on sample errors
    print("\n" + "="*60)
    print("Testing on sample terminal outputs:")
    print("="*60)
    
    for error in sample_errors[:5]:
        result = classifier.predict(error)
        print(f"\nInput: {error[:80]}...")
        print(f"Severity: {result['severity']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Inference time: {result['inference_time_ms']:.2f}ms")
    
    # Show feature importance
    print("\n" + "="*60)
    print("Top 5 Most Important Features:")
    print("="*60)
    importance = classifier.get_feature_importance()
    sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    for feature, score in sorted_features[:5]:
        print(f"  {feature}: {score:.4f}")
    
    # Save model
    classifier.save_model("models/error_classifier.pkl")


if __name__ == "__main__":
    main()