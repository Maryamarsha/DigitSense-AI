# DigitSense AI

### AI-Powered Handwritten Digit Recognition

DigitSense AI is an interactive deep learning application that recognizes handwritten digits using a PyTorch Artificial Neural Network trained on the MNIST dataset.

The system combines handwritten digit recognition, voice pronunciation, interactive visualization, experiment tracking and a Human vs AI challenge.

## Key Features

- Interactive drawing canvas
- Handwritten digit recognition
- Digit spelling and voice pronunciation
- Top three prediction probabilities
- Confidence visualization
- Drawing validation and preprocessing
- Human vs AI challenge
- Interactive analytics dashboard
- MLflow experiment tracking
- Downloadable evaluation reports

## Dataset

The project uses the MNIST handwritten digit dataset.

| Property | Value |
|----------|-------|
| Total Images | 70,000 |
| Training Images | 54,000 |
| Validation Images | 6,000 |
| Testing Images | 10,000 |
| Image Dimensions | 28 × 28 |
| Input Features | 784 |
| Output Classes | 10 |
| Pixel Normalization | 0–1 |

## Data Augmentation

The following transformations are applied to training images to improve recognition across different handwriting styles.

- Random rotation of up to 12 degrees
- Random translation
- Random scaling
- Pixel normalization

## Neural Network Architecture

| Component | Configuration |
|-----------|---------------|
| Input Layer | 784 features |
| Hidden Layer | 256 neurons |
| Activation Function | ReLU |
| Dropout | 0.2 |
| Output Layer | 10 neurons |
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |
| Learning Rate | 0.001 |
| Batch Size | 128 |
| Epochs | 30 |

## Hyperparameter Tuning

Six experiments were performed using different combinations of learning rates and hidden layer sizes.

| Experiment | Learning Rate | Hidden Neurons |
|------------|---------------|----------------|
| Run 1 | 0.001 | 128 |
| Run 2 | 0.001 | 256 |
| Run 3 | 0.003 | 128 |
| Run 4 | 0.003 | 256 |
| Run 5 | 0.005 | 128 |
| Run 6 | 0.005 | 256 |

The best checkpoint was selected using validation accuracy, with validation loss used to break ties.

## Best Model

- Best Experiment — Run 2
- Learning Rate — 0.001
- Hidden Neurons — 256
- Validation Accuracy — 98.62%
- Validation Loss — 0.0552

## Final Test Results

| Metric | Result |
|--------|--------|
| Accuracy | 98.62% |
| Weighted Precision | 98.62% |
| Weighted Recall | 98.62% |
| Weighted F1 Score | 98.62% |
| Correct Predictions | 9,862 |
| Incorrect Predictions | 138 |
| Total Test Images | 10,000 |

## Model Evaluation

### Confusion Matrix

![Confusion Matrix](mnist_results/confusion_matrix.png)

### Training and Validation Curves

![Training Curves](mnist_results/run_2.png)

### Experiment Comparison

![Comparison](mnist_results/experiment_comparison.png)

### Individual Digit Accuracy

![Digit Accuracy](mnist_results/digit_accuracy.png)

### Sample Predictions

![Predictions](mnist_results/sample_predictions.png)

### Misclassified Digits

![Incorrect Predictions](mnist_results/incorrect_predictions.png)

## Technologies Used

- Python
- PyTorch
- Torchvision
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

## Main Project Files

| File | Purpose |
|------|---------|
| app.py | Main Streamlit application |
| style.css | Website styling |
| mnist_data.py | Dataset loading and preprocessing |
| mnist_model.py | Neural network architecture |
| mnist_train.py | Training, tuning and MLflow tracking |
| mnist_evaluate.py | Final model evaluation |
| prepare_demo.py | Prediction verification and game dataset preparation |
| try_ai.py | Handwriting recognition and voice pronunciation |
| game.py | Human vs AI challenge |
| mnist_models/ | Trained model checkpoints |
| mnist_results/ | Evaluation reports and visualizations |
| requirements.txt | Project dependencies |

## Installation

Clone or download the repository and open the project directory.

### Create a virtual environment

```bash
python -m venv .venv
```

### Activate on Windows Command Prompt

```cmd
.venv\Scripts\activate.bat
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Run the website

```bash
python -m streamlit run app.py
```

The website uses the included trained model and evaluation results.

## Reproduce Model Training

```bash
python mnist_data.py
python mnist_model.py
python mnist_train.py
python mnist_evaluate.py
python prepare_demo.py
```

Close the dataset visualization window after inspecting the images.

## MLflow Experiment Tracking

The project uses MLflow to record:

- Hyperparameters
- Training and validation accuracy
- Training and validation loss
- Best checkpoints
- Evaluation metrics
- Model artifacts
- Training graphs
- CSV reports

Launch the MLflow dashboard after running the experiments.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open http://127.0.0.1:5000 and select DigitSense-MNIST.

## Limitations

The application recognizes individual handwritten digits from 0 to 9. Recognition performance may vary depending on handwriting style, stroke thickness and drawing quality.

The reported test accuracy applies to the official MNIST test dataset.

## Future Improvements

- Multi-digit recognition
- Handwritten alphabet recognition
- Convolutional Neural Networks
- Image upload support
- Feedback-based model improvement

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