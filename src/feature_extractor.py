import re
from typing import Dict


class FeatureExtractor:
    """
    Extract features from terminal error messages for classification.
    Engineered 10+ features including keyword extraction, stack trace detection,
    and error code patterns.
    """
    
    # Keyword patterns for different severity levels
    CRITICAL_KEYWORDS = [
        'fatal', 'critical', 'panic', 'segmentation fault', 'core dumped',
        'out of memory', 'oom', 'killed', 'aborted', 'cannot allocate'
    ]
    
    ERROR_KEYWORDS = [
        'error', 'failed', 'failure', 'exception', 'traceback', 'cannot',
        'unable to', 'not found', 'invalid', 'denied', 'refused'
    ]
    
    WARNING_KEYWORDS = [
        'warning', 'warn', 'deprecated', 'caution', 'missing', 'skipped',
        'ignored', 'fallback', 'retry'
    ]
    
    INFO_KEYWORDS = [
        'info', 'note', 'debug', 'verbose', 'starting', 'completed',
        'success', 'loaded', 'initialized'
    ]
    
    # Common error code patterns
    ERROR_CODE_PATTERNS = [
        r'\b[A-Z]+\d+\b',  # E.g., ERROR404, E001
        r'\b0x[0-9a-fA-F]+\b',  # Hex codes
        r'\bexit code:?\s*\d+\b',  # Exit codes
        r'\berror code:?\s*\d+\b',  # Error codes
    ]
    
    def __init__(self):
        """Initialize the feature extractor"""
        self.feature_names = [
            'has_critical_keyword',
            'has_error_keyword',
            'has_warning_keyword',
            'has_info_keyword',
            'has_stack_trace',
            'has_file_path',
            'has_error_code',
            'has_line_number',
            'message_length',
            'uppercase_ratio',
            'exclamation_count',
            'colon_count',
            'num_lines'
        ]
    
    def extract(self, terminal_output: str) -> Dict[str, float]:
        """
        Extract all features from terminal output.
        
        Args:
            terminal_output: Raw terminal output text
        
        Returns:
            Dictionary of feature names to values
        """
        text_lower = terminal_output.lower()
        
        features = {
            # Keyword features
            'has_critical_keyword': self._has_keywords(text_lower, self.CRITICAL_KEYWORDS),
            'has_error_keyword': self._has_keywords(text_lower, self.ERROR_KEYWORDS),
            'has_warning_keyword': self._has_keywords(text_lower, self.WARNING_KEYWORDS),
            'has_info_keyword': self._has_keywords(text_lower, self.INFO_KEYWORDS),
            
            # Structural features
            'has_stack_trace': self._has_stack_trace(terminal_output),
            'has_file_path': self._has_file_path(terminal_output),
            'has_error_code': self._has_error_code(terminal_output),
            'has_line_number': self._has_line_number(terminal_output),
            
            # Text statistics
            'message_length': len(terminal_output),
            'uppercase_ratio': self._uppercase_ratio(terminal_output),
            'exclamation_count': terminal_output.count('!'),
            'colon_count': terminal_output.count(':'),
            'num_lines': terminal_output.count('\n') + 1
        }
        
        return features
    
    def _has_keywords(self, text: str, keywords: list) -> float:
        """Check if text contains any keywords from the list"""
        count = sum(1 for keyword in keywords if keyword in text)
        return float(min(count, 3))  # Cap at 3 to avoid outliers
    
    def _has_stack_trace(self, text: str) -> float:
        """Detect presence of stack trace"""
        # Common stack trace patterns
        patterns = [
            r'File ".*", line \d+',  # Python
            r'at .*\(.*:\d+\)',  # JavaScript/Java
            r'\w+\.java:\d+',  # Java
            r'Traceback \(most recent call last\)',  # Python
            r'Stack trace:',
        ]
        
        for pattern in patterns:
            if re.search(pattern, text):
                return 1.0
        return 0.0
    
    def _has_file_path(self, text: str) -> float:
        """Detect file paths in the message"""
        # Unix/Linux paths
        unix_path = r'(?:/[\w.-]+)+/?'
        # Windows paths
        windows_path = r'[A-Z]:\\(?:[\w.-]+\\)*[\w.-]+'
        
        if re.search(unix_path, text) or re.search(windows_path, text):
            return 1.0
        return 0.0
    
    def _has_error_code(self, text: str) -> float:
        """Detect error codes in the message"""
        for pattern in self.ERROR_CODE_PATTERNS:
            if re.search(pattern, text):
                return 1.0
        return 0.0
    
    def _has_line_number(self, text: str) -> float:
        """Detect line number references"""
        patterns = [
            r'line \d+',
            r':\d+:',  # Common in compiler errors
            r'at line \d+',
        ]
        
        for pattern in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return 1.0
        return 0.0
    
    def _uppercase_ratio(self, text: str) -> float:
        """Calculate ratio of uppercase letters"""
        if not text:
            return 0.0
        
        uppercase_count = sum(1 for c in text if c.isupper())
        return uppercase_count / len(text)
    
    def get_feature_names(self) -> list:
        """Return list of feature names"""
        return self.feature_names.copy()
    
    def extract_batch(self, terminal_outputs: list) -> list:
        """Extract features from multiple outputs"""
        return [self.extract(output) for output in terminal_outputs]