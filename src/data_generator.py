import numpy as np
from typing import Tuple, List
from feature_extractor import FeatureExtractor


# Sample terminal error messages for each severity level
SAMPLE_ERRORS = {
    "CRITICAL": [
        "FATAL ERROR: Out of memory (OOM) - process killed",
        "CRITICAL: Segmentation fault (core dumped) at 0x7fff5fbff000",
        "PANIC: Kernel panic - not syncing: Fatal exception",
        "CRITICAL: Cannot allocate memory for buffer",
        "FATAL: Database connection lost - unable to recover",
    ],
    "ERROR": [
        "ERROR: File not found: /path/to/config.json",
        "Exception in thread 'main': NullPointerException at Main.java:42",
        "ERROR 404: Resource not found",
        "Failed to connect to database: connection refused",
        "Traceback (most recent call last):\n  File 'script.py', line 15\n    ValueError: invalid literal",
        "ERROR: Permission denied for /etc/passwd",
        "Build failed with exit code 1",
    ],
    "WARNING": [
        "WARNING: Deprecated function 'old_api()' used at line 23",
        "WARN: Missing configuration file, using defaults",
        "WARNING: SSL certificate expires in 7 days",
        "DeprecationWarning: This feature will be removed in version 2.0",
        "CAUTION: High memory usage detected (89%)",
        "WARNING: Retry attempt 3 of 5 failed",
    ],
    "INFO": [
        "INFO: Server started on port 8080",
        "DEBUG: Loading configuration from config.yaml",
        "INFO: Successfully connected to database",
        "Note: Using Python 3.10.0",
        "INFO: 1000 records processed in 2.3 seconds",
        "Initialized module 'analytics' successfully",
    ]
}


def generate_sample_data(n_samples: int = 1000, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Generate synthetic training data for the error classifier.
    
    Args:
        n_samples: Number of samples to generate
        random_state: Random seed for reproducibility
    
    Returns:
        X: Feature matrix (n_samples, n_features)
        y: Labels (0=INFO, 1=WARNING, 2=ERROR, 3=CRITICAL)
        sample_messages: List of generated error messages
    """
    np.random.seed(random_state)
    
    feature_extractor = FeatureExtractor()
    
    # Severity level mapping
    severity_map = {
        "INFO": 0,
        "WARNING": 1,
        "ERROR": 2,
        "CRITICAL": 3
    }
    
    # Generate samples with balanced distribution
    samples_per_class = n_samples // 4
    
    all_features = []
    all_labels = []
    all_messages = []
    
    for severity, label in severity_map.items():
        templates = SAMPLE_ERRORS[severity]
        
        for _ in range(samples_per_class):
            # Pick random template and add variations
            template = np.random.choice(templates)
            message = _add_variations(template, severity)
            
            # Extract features
            features = feature_extractor.extract(message)
            
            all_features.append(list(features.values()))
            all_labels.append(label)
            all_messages.append(message)
    
    X = np.array(all_features)
    y = np.array(all_labels)
    
    # Shuffle the data
    shuffle_idx = np.random.permutation(len(X))
    X = X[shuffle_idx]
    y = y[shuffle_idx]
    shuffled_messages = [all_messages[i] for i in shuffle_idx]
    
    return X, y, shuffled_messages


def _add_variations(template: str, severity: str) -> str:
    """Add random variations to error messages for diversity"""
    variations = [template]
    
    # Add random numbers
    if np.random.random() < 0.3:
        variations.append(f"{template} (error code: {np.random.randint(100, 999)})")
    
    # Add timestamps
    if np.random.random() < 0.2:
        timestamp = f"[2024-01-{np.random.randint(1, 28):02d} {np.random.randint(0, 24):02d}:{np.random.randint(0, 60):02d}]"
        variations.append(f"{timestamp} {template}")
    
    # Add file paths
    if np.random.random() < 0.3 and severity in ["ERROR", "CRITICAL"]:
        paths = ["/usr/bin/app", "/home/user/script.py", "C:\\Program Files\\App\\main.exe"]
        variations.append(f"{template}\n  at {np.random.choice(paths)}:line {np.random.randint(1, 500)}")
    
    # Add multiple lines for errors
    if np.random.random() < 0.2 and severity in ["ERROR", "CRITICAL"]:
        variations.append(f"{template}\nStack trace:\n  at function1()\n  at function2()")
    
    return np.random.choice(variations)


def load_labeled_data(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load pre-labeled terminal error data from file.
    Expected format: CSV with columns 'message' and 'severity'
    
    Args:
        filepath: Path to CSV file
    
    Returns:
        X: Feature matrix
        y: Labels
    """
    import pandas as pd
    
    # Read data
    df = pd.read_csv(filepath)
    
    # Map severity to numeric labels
    severity_map = {
        "INFO": 0,
        "WARNING": 1,
        "ERROR": 2,
        "CRITICAL": 3
    }
    
    # Extract features
    feature_extractor = FeatureExtractor()
    features = []
    
    for message in df['message']:
        feat_dict = feature_extractor.extract(message)
        features.append(list(feat_dict.values()))
    
    X = np.array(features)
    y = df['severity'].map(severity_map).values
    
    return X, y


def create_sample_dataset(output_path: str, n_samples: int = 1000):
    """
    Create and save a sample labeled dataset to CSV.
    
    Args:
        output_path: Path to save CSV file
        n_samples: Number of samples to generate
    """
    import pandas as pd
    
    X, y, messages = generate_sample_data(n_samples)
    
    severity_names = {0: "INFO", 1: "WARNING", 2: "ERROR", 3: "CRITICAL"}
    
    df = pd.DataFrame({
        'message': messages,
        'severity': [severity_names[label] for label in y]
    })
    
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")
    print(f"Total samples: {len(df)}")
    print(f"Distribution:\n{df['severity'].value_counts()}")


if __name__ == "__main__":
    # Generate and save sample dataset
    create_sample_dataset("data/terminal_errors.csv", n_samples=1000)
