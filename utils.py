import re
import numpy as np

def get_custom_features(text_series):
    features = []
    urgency_words = ['urgent', 'immediately', 'suspended', 'restricted', 'action', 'claim', 'verify', 'warning']
    
    for text in text_series:
        text_lower = str(text).lower()
        url_count = len(re.findall(r'http[s]?://', text_lower))
        urgency_score = sum(1 for word in urgency_words if word in text_lower)
        has_html = 1 if re.search(r'<[^>]+>', text_lower) else 0
        features.append([url_count, urgency_score, has_html])
        
    return np.array(features)
