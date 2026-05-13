import urllib.request
from urllib.error import HTTPError
import json

url = "http://127.0.0.1:5000/predict"

def test_api(text, label):
    data = json.dumps({"email": text}).encode('utf-8')
    req = urllib.request.Request(url, data=data)
    req.add_header('Content-Type', 'application/json')
    
    try:
        with urllib.request.urlopen(req) as response:
            res = json.loads(response.read().decode('utf-8'))
            print(f"{label} Response:", res)
    except HTTPError as e:
        print(f"Error testing {label}:", e.read().decode())
    except Exception as e:
        print(f"Error testing {label}:", e)

test_api("Hey, are we still meeting for lunch today?", "Safe Email")
test_api("URGENT: Your account has been suspended. Click here to verify immediately: http://secure-login.com", "Phishing Email")
