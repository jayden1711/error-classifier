import pytest
import numpy as np
from classifier import TerminalErrorClassifier
from feature_extractor import FeatureExtractor
from data_generator import generate_sample_data


class TestFeatureExtractor:
    """Test feature extraction functionality"""
    
    def setup_method(self):
        self.extractor = FeatureExtractor()
    
    def test_critical_keyword_detection(self):
        text = "FATAL ERROR: Out of memory"
        features = self.extractor.extract(text)
        assert features['has_critical_keyword'] > 0
    
    def test_error_keyword_detection(self):
        text = "ERROR: File not found"
        features = self.extractor.extract(text)
        assert features['has_error_keyword'] > 0
    
    def test_warning_keyword_detection(self):
        text = "WARNING: Deprecated function used"
        features = self.extractor.extract(text)
        assert features['has_warning_keyword'] > 0
    
    def test_info_keyword_detection(self):
        text = "INFO: Server started successfully"
        features = self.extractor.extract(text)
        assert features['has_info_keyword'] > 0
    
    def test_stack_trace_detection(self):
        text = 'File "script.py", line 42, in main\n  raise ValueError()'
        features = self.extractor.extract(text)
        assert features['has_stack_trace'] == 1.0
    
    def test_file_path_detection(self):
        text = "Error in /usr/local/bin/app.py"
        features = self.extractor.extract(text)
        assert features['has_file_path'] == 1.0
    
    def test_error_code_detection(self):
        text = "ERROR 404: Not found"
        features = self.extractor.extract(text)
        assert features['has_error_code'] == 1.0
    
    def test_line_number_detection(self):
        text = "Error at line 123"
        features = self.extractor.extract(text)
        assert features['has_line_number'] == 1.0
    
    def test_message_length(self):
        text = "Short error"
        features = self.extractor.extract(text)
        assert features['message_length'] == len(text)
    
    def test_uppercase_ratio(self):
        text = "ERROR"
        features = self.extractor.extract(text)
        assert features['uppercase_ratio'] == 1.0
    
    def test_feature_count(self):
        text = "Test message"
        features = self.extractor.extract(text)
        assert len(features) == 13  # Total number of features
    
    def test_batch_extraction(self):
        texts = ["ERROR: Test 1", "WARNING: Test 2"]
        results = self.extractor.extract_batch(texts)
        assert len(results) == 2
        assert all(len(r) == 13 for r in results)


class TestTerminalErrorClassifier:
    """Test classifier functionality"""
    
    def setup_method(self):
        # Generate sample data
        self.X, self.y, self.messages = generate_sample_data(n_samples=200)
        self.classifier = TerminalErrorClassifier()
    
    def test_training(self):
        metrics = self.classifier.train(self.X, self.y)
        assert 'accuracy' in metrics
        assert 'training_time_seconds' in metrics
        assert metrics['accuracy'] > 0.5  # Should be better than random
    
    def test_prediction(self):
        self.classifier.train(self.X, self.y)
        
        test_message = "CRITICAL: System crash detected"
        result = self.classifier.predict(test_message)
        
        assert 'severity' in result
        assert 'confidence' in result
        assert 'inference_time_ms' in result
        assert result['severity'] in ['INFO', 'WARNING', 'ERROR', 'CRITICAL']
        assert 0 <= result['confidence'] <= 1
    
    def test_prediction_latency(self):
        self.classifier.train(self.X, self.y)
        
        test_message = "ERROR: Test message"
        result = self.classifier.predict(test_message)
        
        # Should be under 100ms
        assert result['inference_time_ms'] < 100
    
    def test_batch_prediction(self):
        self.classifier.train(self.X, self.y)
        
        test_messages = [
            "INFO: Server started",
            "WARNING: Low disk space",
            "ERROR: Connection failed"
        ]
        
        results = self.classifier.predict_batch(test_messages)
        
        assert len(results) == 3
        assert all('severity' in r for r in results)
        assert all(r['inference_time_ms'] < 100 for r in results)
    
    def test_severity_levels(self):
        assert len(TerminalErrorClassifier.SEVERITY_LEVELS) == 4
        assert TerminalErrorClassifier.SEVERITY_LEVELS[0] == "INFO"
        assert TerminalErrorClassifier.SEVERITY_LEVELS[1] == "WARNING"
        assert TerminalErrorClassifier.SEVERITY_LEVELS[2] == "ERROR"
        assert TerminalErrorClassifier.SEVERITY_LEVELS[3] == "CRITICAL"
    
    def test_probability_sum(self):
        self.classifier.train(self.X, self.y)
        
        result = self.classifier.predict("ERROR: Test")
        probs = list(result['probabilities'].values())
        
        # Probabilities should sum to ~1.0
        assert abs(sum(probs) - 1.0) < 0.001
    
    def test_feature_importance(self):
        self.classifier.train(self.X, self.y)
        
        importance = self.classifier.get_feature_importance()
        
        assert len(importance) == 13
        assert all(score >= 0 for score in importance.values())
    
    def test_model_save_load(self, tmp_path):
        # Train model
        self.classifier.train(self.X, self.y)
        
        # Save model
        model_path = tmp_path / "test_model.pkl"
        self.classifier.save_model(str(model_path))
        
        # Load model
        new_classifier = TerminalErrorClassifier(str(model_path))
        
        # Test prediction
        result = new_classifier.predict("ERROR: Test")
        assert 'severity' in result


class TestDataGenerator:
    """Test data generation"""
    
    def test_generate_sample_data(self):
        X, y, messages = generate_sample_data(n_samples=100)
        
        assert len(X) == 100
        assert len(y) == 100
        assert len(messages) == 100
        assert X.shape[1] == 13  # Number of features
    
    def test_label_distribution(self):
        X, y, messages = generate_sample_data(n_samples=400)
        
        unique, counts = np.unique(y, return_counts=True)
        
        # Should have all 4 classes
        assert len(unique) == 4
        
        # Should be relatively balanced
        assert all(count > 50 for count in counts)
    
    def test_reproducibility(self):
        X1, y1, _ = generate_sample_data(n_samples=50, random_state=42)
        X2, y2, _ = generate_sample_data(n_samples=50, random_state=42)
        
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)


class TestEndToEnd:
    """End-to-end integration tests"""
    
    def test_full_pipeline(self):
        # Generate data
        X, y, messages = generate_sample_data(n_samples=200)
        
        # Train classifier
        classifier = TerminalErrorClassifier()
        metrics = classifier.train(X, y)
        
        # Verify training
        assert metrics['accuracy'] > 0.7  # Should achieve >70% accuracy
        
        # Test predictions
        test_cases = [
            ("CRITICAL: Out of memory", "CRITICAL"),
            ("ERROR: File not found", "ERROR"),
            ("WARNING: Deprecated", "WARNING"),
            ("INFO: Started", "INFO")
        ]
        
        correct = 0
        for message, expected in test_cases:
            result = classifier.predict(message)
            if result['severity'] == expected:
                correct += 1
        
        # Should get most test cases correct
        assert correct >= 3
    
    def test_performance_benchmark(self):
        # Generate larger dataset
        X, y, messages = generate_sample_data(n_samples=1000)
        
        # Train
        classifier = TerminalErrorClassifier()
        classifier.train(X, y)
        
        # Benchmark batch prediction
        import time
        test_messages = messages[:100]
        
        start = time.time()
        results = classifier.predict_batch(test_messages)
        elapsed = (time.time() - start) * 1000
        
        avg_latency = elapsed / len(test_messages)
        
        # Average latency should be under 10ms per prediction
        assert avg_latency < 10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])