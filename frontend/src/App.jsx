import React, { useState, useRef, useCallback } from "react";
import Webcam from "react-webcam";
import "./App.css";

// Helper function to convert base64 Data URL to standard File object
const dataURLtoFile = (dataurl, filename) => {
  const arr = dataurl.split(",");
  const mime = arr[0].match(/:(.*?);/)[1];
  const bstr = atob(arr[1]);
  let n = bstr.length;
  const u8arr = new Uint8Array(n);
  while (n--) {
    u8arr[n] = bstr.charCodeAt(n);
  }
  return new File([u8arr], filename, { type: mime });
};

function App() {
  const [imgSrc, setImgSrc] = useState(null);
  const [fileToUpload, setFileToUpload] = useState(null);
  const [latex, setLatex] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [cameraActive, setCameraActive] = useState(false);
  const [copySuccess, setCopySuccess] = useState("");

  const webcamRef = useRef(null);
  const fileInputRef = useRef(null);

  // Webcam Capture screenshot callback
  const capture = useCallback(() => {
    const imageSrc = webcamRef.current.getScreenshot();
    if (imageSrc) {
      setImgSrc(imageSrc);
      setCameraActive(false);
      // Convert to file object for prediction payload
      const file = dataURLtoFile(imageSrc, "captured_equation.png");
      setFileToUpload(file);
    }
  }, [webcamRef]);

  // Handle uploaded files
  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setFileToUpload(file);
      setError("");
      setLatex("");
      
      // Preview using object URL
      const previewUrl = URL.createObjectURL(file);
      setImgSrc(previewUrl);
      setCameraActive(false);
    }
  };

  // Trigger file selection click
  const triggerFileSelect = () => {
    fileInputRef.current.click();
  };

  // Submit Captured or Uploaded Image to backend /predict REST endpoint
  const getPrediction = async () => {
    if (!fileToUpload) return;
    
    setLoading(true);
    setError("");
    setLatex("");
    
    const formData = new FormData();
    formData.append("file", fileToUpload);
    
    try {
      const response = await fetch("http://localhost:8000/predict", {
        method: "POST",
        body: formData,
      });
      
      if (!response.ok) {
        const errorDetail = await response.json().catch(() => ({ detail: "API prediction request failed." }));
        throw new Error(errorDetail.detail || "Server failed to transcribe image.");
      }
      
      const data = await response.json();
      setLatex(data.latex);
    } catch (err) {
      setError(err.message || "Could not connect to FastAPI server at http://localhost:8000. Is it running?");
    } finally {
      setLoading(false);
    }
  };

  // Clipboard copy action
  const copyToClipboard = () => {
    if (!latex) return;
    navigator.clipboard.writeText(latex)
      .then(() => {
        setCopySuccess("Copied!");
        setTimeout(() => setCopySuccess(""), 2000);
      })
      .catch(() => {
        setCopySuccess("Failed");
        setTimeout(() => setCopySuccess(""), 2000);
      });
  };

  // Clear all states to start fresh
  const resetApp = () => {
    setImgSrc(null);
    setFileToUpload(null);
    setLatex("");
    setError("");
    setCameraActive(false);
    setCopySuccess("");
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const videoConstraints = {
    width: 1024,
    height: 768,
    facingMode: "environment", // Prioritize rear-camera for mobiles
  };

  return (
    <div className="app-container">
      {/* App Header */}
      <h1 className="app-title">Ink2Math</h1>
      <p className="app-subtitle">Handwritten Mathematical Expression Recognition</p>

      {/* Main Panel */}
      <div className="glass-panel text-center">
        {/* Hidden File Input */}
        <input
          type="file"
          accept="image/*"
          className="d-none"
          ref={fileInputRef}
          onChange={handleFileChange}
        />

        {/* Viewfinder Panel */}
        <div className="viewfinder-container mb-4">
          {cameraActive ? (
            <Webcam
              audio={false}
              ref={webcamRef}
              screenshotFormat="image/png"
              videoConstraints={videoConstraints}
              className="webcam-view"
            />
          ) : imgSrc ? (
            <img src={imgSrc} alt="Preview" className="captured-preview" />
          ) : (
            <div className="upload-placeholder" onClick={triggerFileSelect}>
              <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="#00d2ff" strokeWidth="1.5">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M17 8l-5-5-5 5M12 3v12" strokeLinecap="round" strokeLinejoin="round"/>
              </svg>
              <h5>Upload handwritten equation image</h5>
              <p className="small text-muted">or tap to select file</p>
            </div>
          )}
        </div>

        {/* Controls Layout */}
        <div className="d-flex justify-content-center gap-3 flex-wrap mb-2">
          {cameraActive ? (
            <>
              <button className="btn btn-navy" onClick={capture}>
                Snap Photo
              </button>
              <button className="btn btn-sec" onClick={() => setCameraActive(false)}>
                Cancel
              </button>
            </>
          ) : (
            <>
              {!imgSrc && (
                <button className="btn btn-navy" onClick={() => { setCameraActive(true); setLatex(""); setError(""); }}>
                  Open Camera
                </button>
              )}
              <button className="btn btn-sec" onClick={triggerFileSelect}>
                {imgSrc ? "Replace Image" : "Upload File"}
              </button>
              {imgSrc && (
                <button className="btn btn-sec text-danger border-danger" onClick={resetApp}>
                  Reset
                </button>
              )}
            </>
          )}
        </div>

        {/* Translate Actions */}
        {imgSrc && !cameraActive && (
          <div className="mt-4">
            <button className="btn btn-navy w-100" onClick={getPrediction} disabled={loading}>
              {loading ? "Transcribing equation..." : "Recognize Equation"}
            </button>
          </div>
        )}

        {/* Loading Spinner overlay */}
        {loading && (
          <div className="spinner-container">
            <div className="custom-spinner"></div>
            <p className="status-text">Decoding visual pixels to LaTeX sequence...</p>
          </div>
        )}

        {/* Error reporting alerts */}
        {error && (
          <div className="alert alert-danger bg-dark border-danger text-danger mt-4" role="alert">
            <strong>Error:</strong> {error}
          </div>
        )}

        {/* LaTeX Transcription Results Block */}
        {latex && (
          <div className="result-box mt-4">
            <div className="result-latex">{latex}</div>
            <button className="btn-copy" onClick={copyToClipboard}>
              {copySuccess ? copySuccess : "Copy"}
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
