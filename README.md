# Ink2Math

**Ink2Math** is a deep-learning based application that converts handwritten mathematical equations into digital LaTeX.

The idea is simple: instead of manually typing a mathematical expression in LaTeX, a user can upload a picture or take a photo of the equation, and Ink2Math tries to generate the corresponding LaTeX code automatically.

For example:

```text
Handwritten equation
        ↓
    Ink2Math
        ↓
\frac{x^2 + 1}{y}
```

## What the Project Does

Ink2Math treats handwritten math recognition as an **image-to-sequence** problem.

The image is first processed to extract useful visual information. The model then uses that information to generate the LaTeX expression one token at a time.

The main deep-learning components are:

* **CNN Encoder** – extracts visual features from the input image.
* **2D Positional Encoding** – helps the model keep track of where symbols are located.
* **Bahdanau Attention** – helps the model focus on the relevant part of the image while generating each token.
* **LSTM Decoder** – generates the LaTeX sequence step by step.

## Project Flow

The overall process looks like this:

```text
Image of handwritten equation
            ↓
      Image preprocessing
            ↓
       CNN Encoder
            ↓
   2D Positional Encoding
            ↓
    Bahdanau Attention
            ↓
       LSTM Decoder
            ↓
       LaTeX Tokens
            ↓
       Final LaTeX
```

The model continues generating tokens until it produces an **EOS (End of Sequence)** token.

## Dataset

The project is designed around the **CROHME** handwritten mathematical expression dataset format.

Each training example contains an image along with its corresponding mathematical expression.

Before the text can be given to the neural network, the LaTeX expressions are converted into numerical token IDs using a custom vocabulary.

Special tokens such as:

* `<SOS>` – Start of Sequence
* `<EOS>` – End of Sequence
* `<PAD>` – Padding

are also used during training.

## Training

The model is trained using supervised learning, meaning that the training data contains both the input image and the correct LaTeX expression.

During training:

* Images are converted into tensors.
* LaTeX expressions are converted into token IDs.
* The model predicts the next token in the sequence.
* Cross-Entropy Loss measures the prediction error.
* Backpropagation calculates the gradients.
* The Adam optimizer updates the model parameters.
* Teacher Forcing is used to make sequence learning easier during training.

Padding tokens are ignored while calculating the loss so that empty padding positions do not affect the model's learning.

## Evaluation

The model can be evaluated using metrics such as:

### Exact Match Accuracy

Checks whether the complete predicted expression exactly matches the expected expression.

### Edit-Based Error Rate

Measures how many changes are required to transform the predicted sequence into the correct sequence. This is useful because a prediction can be almost correct even when it does not get a perfect exact match.

## Project Structure

```text
Ink2Math/
│
├── models/
│   ├── encoder.py
│   ├── positional.py
│   ├── attention.py
│   ├── decoder.py
│   └── seq2seq.py
│
├── data/
│   ├── dataset.py
│   └── dataloader.py
│
├── training/
│   └── engine.py
│
├── utils/
│   ├── vocab.py
│   ├── metrics.py
│   ├── checkpoint.py
│   └── data_downloader.py
│
├── api/
│   └── main.py
│
├── frontend/
│
├── inference.py
├── train.py
├── config.yaml
├── requirements.txt
└── Dockerfile
```

## Backend

The trained model is connected to a **FastAPI** backend.

The backend provides a `/predict` endpoint that accepts an image, runs it through the trained model, and returns the generated LaTeX as a JSON response.

This allows the frontend and the machine-learning model to communicate with each other through an API.

## Frontend

The frontend is built using **React** and **Vite**.

Users can either:

* Take a picture using their device camera.
* Upload an existing image.

The image is sent to the backend, and the generated LaTeX is displayed on the screen.

A copy button is also provided so the user can easily copy the generated expression.

## Configuration

Important training settings such as:

* Learning rate
* Batch size
* Number of epochs
* Model dimensions

are stored in `config.yaml`.

Keeping these values in one place makes it easier to experiment with different settings without changing the main training code.

## Running the Project

### Install dependencies

```bash
pip install -r requirements.txt
```

### Train the model

```bash
python train.py
```

### Run inference

```bash
python inference.py
```

### Start the API

```bash
uvicorn api.main:app --reload
```

The exact dataset path and training settings can be adjusted through `config.yaml`.

## Future Improvements

Some possible improvements for Ink2Math include:

* Training on a larger and more diverse handwriting dataset.
* Improving recognition of complex mathematical layouts.
* Supporting more LaTeX symbols and expressions.
* Adding better image preprocessing.
* Improving inference speed.
* Adding confidence scores for predictions.
* Supporting real-time handwritten input.

## Technologies Used

**Machine Learning**

* Python
* PyTorch
* CNN
* LSTM
* Bahdanau Attention

**Backend**

* FastAPI

**Frontend**

* React
* Vite
* react-webcam

**Deployment**

* Docker

## Conclusion

Ink2Math combines computer vision and sequence modeling to turn handwritten mathematical expressions into usable LaTeX.

The main idea is to let the CNN understand the visual content of the equation, use attention to focus on the relevant regions, and use the LSTM decoder to generate the final LaTeX expression step by step.