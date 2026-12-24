# Advanced ML Continuous Delivery

This project serves a pretrained RoBERTa sentiment classifier through FastAPI and ONNX Runtime. It returns a positive, neutral, or negative label and a confidence score.

## What you need

- Docker Desktop running Linux containers
- Python 3.13 to run the test script from your computer
- Internet access to download the model files

## Download the model files

Run these commands in PowerShell from the project folder:

```powershell
New-Item -ItemType Directory -Force .\models | Out-Null
$modelSource = 'https://huggingface.co/Xenova/twitter-roberta-base-sentiment-latest/resolve/main'
curl.exe -fsSL "$modelSource/onnx/model_quantized.onnx" -o .\models\model.onnx
curl.exe -fsSL "$modelSource/tokenizer.json" -o .\models\tokenizer.json
curl.exe -fsSL "$modelSource/config.json" -o .\models\config.json
```

Model source: https://huggingface.co/Xenova/twitter-roberta-base-sentiment-latest

The MIT license in this repository covers the application code. See the model source for its terms.

## Build and run

```powershell
docker build -t advanced-ml-cd:1.0 .
docker run --rm -d --name sentiment-api -p 127.0.0.1:5006:8000 advanced-ml-cd:1.0
```

Once the app starts, check it and send a prediction:

```powershell
Invoke-RestMethod 'http://127.0.0.1:5006/health'
Invoke-RestMethod -Uri 'http://127.0.0.1:5006/predict' -Method Post -ContentType 'application/json' -Body '{"text":"I love this product!"}'
```

The `text` field must be a string between 1 and 2,000 characters after trimming spaces. The model uses up to 128 tokens from the input.

## Run the tests

With the container running on port 5006:

```powershell
py -3.13 .\test_api.py
```

The tests check the health endpoint, positive and negative predictions, invalid inputs, longer text, and 12 requests sent using four concurrent clients. The concurrent test prints its total runtime.

## GitHub Actions

A push to `main` downloads the model files, builds and runs the image, and tests it over HTTP. When the tests pass, the run uploads the tested Docker image and test results as an artifact.
