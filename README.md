# NeuralLaTeX

NeuralLaTeX is an end-to-end Handwritten Mathematical Expression Recognition (HMER) system. It leverages a deep encoder-decoder architecture with 2D spatial attention to transcribe handwritten equation images into precise LaTeX strings.

---

## 1. Architectural Overview

The core pipeline follows a modern encoder-decoder structure tailored for spatial-to-sequential transduction:

```mermaid
graph TD
    Image[Input Equation Image] --> Encoder[CNN Encoder]
    Encoder --> FeatureMap[2D Feature Map]
    FeatureMap --> PositionalEncoding[2D Positional Encoding]
    PositionalEncoding --> Attention[Bahdanau Additive Attention]
    Attention --> Decoder[Bi-directional LSTM Decoder]
    Decoder --> Classify[Linear Projection + Softmax]
    Classify --> LaTeX[LaTeX Code Output]
```

### Encoder (CNN)
The encoder is a deep convolutional neural network (e.g., ResNet/VGG-style backbone) that extracts high-level structural features from the raw input images. Given an input image $I \in \mathbb{R}^{H_0 \times W_0 \times 1}$ (grayscale), it outputs a 2D feature map:
$$F \in \mathbb{R}^{H \times W \times C}$$
where $H, W$ are the downsampled height and width, and $C$ is the feature channel dimension.

### 2D Spatial Positional Encoding
Since CNNs are translation-invariant and sequence decoders lack built-in spatial awareness, we inject explicit 2D positional embeddings into the feature map. We use a combination of sine and cosine functions across both the horizontal (X) and vertical (Y) axes:
$$PE(x, y)_{2i} = \sin\left(\frac{x}{10000^{4i/C}}\right), \quad PE(x, y)_{2i+1} = \cos\left(\frac{x}{10000^{4i/C}}\right)$$
These embeddings are added directly to the feature map $F$ to yield the spatially-aware representation:
$$F' = F + PE$$

### Additive Attention (Bahdanau-style)
At each decoding step $t$, the attention mechanism dynamically computes a alignment distribution $\alpha_t$ over all spatial locations $i \in \{1, \dots, H \times W\}$ in the feature map $F'$. Let $h_t$ be the current hidden state of the LSTM decoder. The energy $e_{t, i}$ and corresponding attention weight $\alpha_{t, i}$ are defined as:
$$e_{t, i} = v_a^T \tanh(W_a h_{t-1} + U_a f'_i + b_a)$$
$$\alpha_{t, i} = \frac{\exp(e_{t, i})}{\sum_{j=1}^{H \times W} \exp(e_{t, j})}$$
where $W_a$, $U_a$, and $v_a$ are learnable projection matrices/vectors, and $b_a$ is the bias. The context vector $c_t$ is then computed as the weighted sum of the features:
$$c_t = \sum_{i=1}^{H \times W} \alpha_{t, i} f'_i$$

### Decoder (LSTM)
The decoder is a Recurrent Neural Network based on Long Short-Term Memory (LSTM) cells (optionally bi-directional during specific processes, utilizing forward and backward updates). For token-by-token generation, at each step $t$, it consumes the context vector $c_t$ and the embedding of the previous ground-truth token $y_{t-1}$ (or predicted token during evaluation):
$$x_t = [\text{Embed}(y_{t-1}); c_t]$$
$$h_t, s_t = \text{LSTM}(x_t, (h_{t-1}, s_{t-1}))$$
The output probability distribution over the vocabulary is computed via a linear projection followed by a softmax:
$$P(y_t \mid y_{<t}, I) = \text{Softmax}(W_o h_t + b_o)$$

---

## 2. Training Objective

The model is trained end-to-end using standard Cross Entropy Loss, minimizing the negative log-likelihood of the target sequence:
$$\mathcal{L} = -\sum_{t=1}^{T} \log P(y_t^* \mid y_{<t}^*, I)$$
where $y^*$ represents the ground-truth LaTeX sequence. The sequence is padded with `<PAD>` tokens, which are masked out (explicitly ignored) when computing the loss. The special tokens `<SOS>` (Start of Sequence) and `<EOS>` (End of Sequence) guide the generation boundaries.

---

## 3. Directory Layout

The project follows a modular structure to separate data pipelines, model architecture, utility classes, and train/eval loops:

```
NeuralLaTeX/
├── api/               # FastAPI Server and Routing definitions
├── data/              # PyTorch Dataset and Custom Collate DataLoader
├── models/            # Neural Network architectures (Encoder, Attention, Decoder)
├── training/          # Training loop, evaluation step, validation scripts
├── utils/             # Vocabulary builders, loaders, metrics (WER/Exact Match), checkpoints
├── config.yaml        # Training and model hyperparameter configuration
├── train.py           # Orchestrates training pipeline
├── inference.py       # Inference script for a single image
├── requirements.txt   # Package dependencies specifications
├── Dockerfile         # Docker container blueprint configuration
└── README.md          # Project design documentation (this file)
```

---

## 4. REST API Documentation

NeuralLaTeX provides a web REST API interface built with FastAPI for remote transcription integration.

### Run the API Server Locally
Install the required packages and launch the server using Uvicorn:
```bash
pip install -r requirements.txt
uvicorn api.main:app --reload
```
By default, the server will bind to `http://127.0.0.1:8000`. You can inspect the interactive OpenAPI/Swagger user interface at:
`http://127.0.0.1:8000/docs`

### API Endpoints

#### A. Service Health Check
* **Method**: `GET`
* **Path**: `/`
* **Response**:
  ```json
  {
    "status": "healthy",
    "app": "NeuralLaTeX API",
    "device": "cpu"
  }
  ```

#### B. Equation Transcription
* **Method**: `POST`
* **Path**: `/predict`
* **Content-Type**: `multipart/form-data`
* **Parameters**:
  * `file`: (UploadFile, binary) - The grayscale image of the handwritten equation.
* **cURL Call Example**:
  ```bash
  curl -X POST "http://127.0.0.1:8000/predict" \
       -H "accept: application/json" \
       -H "Content-Type: multipart/form-data" \
       -F "file=@data/raw/val_images/val_0000.png"
  ```
* **Response Output**:
  ```json
  {
    "latex": "a ^ 2 - b ^ 2 = ( a - b )"
  }
  ```

---

## 5. Docker Container Deployment

### Build the Docker Image
Compile a lightweight, CPU-optimized Docker container using the provided config:
```bash
docker build -t neurallatex:latest .
```

### Run the Container
Spin up the REST server mapping container port 8000 to local port 8000:
```bash
docker run -p 8000:8000 neurallatex:latest
```
Once active, the REST endpoint is accessible at `http://localhost:8000/predict`.