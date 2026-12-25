# DigitSense AI

### Handwritten Digit Recognition using PyTorch and MLflow

DigitSense AI is an interactive deep learning application that recognizes handwritten digits from 0 to 9 using a feedforward Artificial Neural Network (ANN).

The project demonstrates neural network development, model training, hyperparameter tuning, experiment tracking, model evaluation and interactive web application development.

## Features

- Interactive handwritten digit drawing canvas
- Real-time digit prediction
- Prediction confidence visualization
- Human vs AI recognition challenge
- Interactive experiment comparison
- Training and validation curves
- Confusion matrix
- Individual digit performance analysis
- Downloadable experiment results
- MLflow experiment tracking

## Dataset

The project uses the Scikit-learn Handwritten Digits Dataset.

| Property | Value |
|----------|-------|
| Total Images | 1,797 |
| Image Dimensions | 8 × 8 |
| Input Features | 64 |
| Number of Classes | 10 |
| Training Samples | 1,257 |
| Validation Samples | 270 |
| Testing Samples | 270 |
| Normalization | 0–1 |

## Model Architecture

The neural network consists of the following layers.

| Layer | Configuration |
|-------|---------------|
| Input Layer | 64 features |
| Hidden Layer | 64 neurons |
| Activation Function | ReLU |
| Output Layer | 10 neurons |
| Loss Function | CrossEntropyLoss |
| Optimizer | Adam |
| Learning Rate | 0.005 |
| Batch Size | 32 |
| Epochs | 30 |

## Hyperparameter Tuning

Six experiments were conducted using different combinations of learning rates and hidden layer sizes.

| Run | Learning Rate | Hidden Size | Validation Accuracy |
|-----|---------------|-------------|---------------------|
| 1 | 0.001 | 32 | 95.56% |
| 2 | 0.001 | 64 | 94.81% |
| 3 | 0.005 | 32 | 95.93% |
| 4 | 0.005 | 64 | 97.41% |
| 5 | 0.010 | 32 | 96.67% |
| 6 | 0.010 | 64 | 96.67% |

Run 4 achieved the highest final validation accuracy and was selected for testing.

## Final Model Performance

| Metric | Result |
|--------|--------|
| Training Accuracy | 99.92% |
| Validation Accuracy | 97.41% |
| Test Accuracy | 97.78% |
| Weighted Precision | 97.83% |
| Weighted Recall | 97.78% |
| Weighted F1 Score | 97.79% |
| Correct Predictions | 264 |
| Incorrect Predictions | 6 |

## Model Evaluation

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

### Training and Validation Curves

![Training Curves](results/run_4.png)

### Experiment Comparison

![Experiment Comparison](results/experiment_comparison.png)

### Sample Predictions

![Sample Predictions](results/sample_predictions.png)

## Technologies Used

- Python
- PyTorch
- MLflow
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- Pillow
- HTML, CSS and JavaScript

## Project Structure

| File | Purpose |
|------|---------|
| app.py | Main Streamlit application |
| style.css | Website styling |
| explore_data.py | Dataset exploration |
| data_loader.py | Data preprocessing and DataLoaders |
| model.py | Neural network architecture |
| train.py | Training and validation |
| tune.py | Hyperparameter tuning and MLflow tracking |
| evaluate.py | Final model evaluation |
| try_ai.py | Drawing canvas and prediction |
| game.py | Human vs AI challenge |
| models/ | Trained model checkpoint |
| results/ | Evaluation reports and graphs |
| requirements.txt | Project dependencies |

## Installation

Clone or download the repository and open the project directory.

### Create a virtual environment

```bash
python -m venv .venv
```

### Activate the environment on Windows Command Prompt

```cmd
.venv\Scripts\activate.bat
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Run the web application

```bash
python -m streamlit run app.py
```

The application uses the included trained model and evaluation results.

## Reproduce Model Training

Run the following commands from the project directory.

```bash
python explore_data.py
python data_loader.py
python model.py
python train.py
python tune.py
python evaluate.py
```

Close the dataset visualization window after inspecting the samples.

## MLflow Experiment Tracking

The project tracks:

- Learning rates
- Hidden layer sizes
- Training and validation accuracy
- Training and validation loss
- Test performance metrics
- Model artifacts
- Experiment graphs
- Training histories

After running the training experiments, launch MLflow using:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open http://127.0.0.1:5000 to view the experiments.

## Limitations

The model is designed for single handwritten digits from 0 to 9. Recognition performance may vary for mouse-drawn digits, unusual handwriting and multiple-digit inputs.

## Future Improvements

- Convolutional Neural Network (CNN)
- Multi-digit recognition
- Larger handwriting datasets
- Image upload support

## Developed By

## Team Members

### The Syntax Squad

| Sr. No. | Name | Roll Number |
|---------|------|-------------|
| 1 | Maryam Noor | 2025-AI-132 |
| 2 | Afia Javed | 2025-AI-128 |
| 3 | Arooj Fatima | 2025-AI-121 |
| 4 | Fizza Shabbir | 2025-AI-135 |

## Academic Information

- **University:** University of Engineering and Technology, Lahore
- **Program:** BS Artificial Intelligence
- **Section:** C
- **Course:** Programming for Artificial Intelligence
- **Project 3:** PyTorch + MLflow
- **Group:** The Syntax Squad

BS Artificial Intelligence  
University of Engineering and Technology, Lahore

**Course:** Programming for Artificial Intelligence

**Project 3:** PyTorch + MLflow