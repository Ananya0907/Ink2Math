import sys
import os
import requests
import time

def test_api():
    print("=" * 60)
    print("NeuralLaTeX FastAPI Verification Check")
    print("=" * 60)
    
    url = "http://127.0.0.1:8000/predict"
    img_path = "data/raw/val_images/val_0000.png"
    
    if not os.path.exists(img_path):
        print(f"Error: validation image '{img_path}' not found.")
        sys.exit(1)
        
    print(f"Pinging POST /predict with image: {img_path}...")
    
    # Wait a moment for uvicorn to settle
    time.sleep(2)
    
    try:
        # Check health endpoint first
        health = requests.get("http://127.0.0.1:8000/")
        print(f"Health check status: {health.status_code}, payload: {health.json()}")
        
        # Test image upload predict
        with open(img_path, "rb") as f:
            files = {"file": (os.path.basename(img_path), f, "image/png")}
            response = requests.post(url, files=files)
            
        print(f"Response status: {response.status_code}")
        print(f"Response JSON:   {response.json()}")
        
        assert response.status_code == 200, "API returned non-200 code!"
        assert "latex" in response.json(), "API response missing 'latex' field!"
        
        print("\n" + "=" * 60)
        print("API VERIFICATION CHECK PASSED SUCCESSFULLY!")
        print("=" * 60)
    except Exception as e:
        print(f"Verification failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    test_api()
