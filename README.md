# News Headline Topic Classifier

A machine learning and NLP project that classifies news headlines into four AG News topic categories: **World**, **Sports**, **Business**, and **Sci/Tech**. The project compares traditional machine learning, deep learning, and transformer-based NLP approaches, then exposes the trained models through a simple Streamlit web application.

## Project Overview

This project was developed as a group NLP classification system. It includes dataset preparation, feature extraction, model training, evaluation, prediction logging, and an interactive demo interface.

The main goal is to compare how different modeling approaches perform on the same news classification task:

1. **TF-IDF + Logistic Regression** as a strong classical ML baseline
2. **TF-IDF + MLP** as a neural network approach using dense layers
3. **Fine-tuned DistilBERT** as a transformer-based NLP model

## Key Features

- Classifies headlines into `World`, `Sports`, `Business`, and `Sci/Tech`
- Uses the AG News dataset from Hugging Face Datasets
- Includes text preprocessing and TF-IDF feature extraction
- Trains and evaluates Logistic Regression, MLP, and DistilBERT models
- Saves validation and test predictions as CSV files
- Provides a Streamlit app for real-time headline classification
- Displays model confidence scores for each category

## Portfolio Readiness

This project is already suitable for a portfolio because it demonstrates a complete machine learning workflow: dataset loading, preprocessing, model training, deep learning experimentation, transformer fine-tuning, evaluation, result logging, and app-based presentation.

Current portfolio-ready strengths:

- Clear NLP classification problem with practical real-world use
- Multiple model approaches instead of only one algorithm
- Strong recorded accuracy results above 90%
- Deep learning and transformer experience through MLP and DistilBERT
- Interactive Streamlit demo for presenting predictions
- Organized output files showing validation and test predictions
- Group contribution section showing team roles and responsibilities

Recommended final polish before sharing publicly:

- Rename `FInal.py` to `news_headline_classifier.py` for a cleaner script name
- Rename `Requirement.txt` to `requirements.txt` to follow common Python convention
- Regenerate or include the `models/` folder before running the Streamlit app
- Add screenshots of the Streamlit interface to make the GitHub page more visual
- Add saved confusion matrix or model comparison images if available

These polish items are optional, but they would make the repository look more professional to recruiters, instructors, and portfolio reviewers.

## Model Performance

The recorded experiment results are saved in `outputs/results.csv`.

| Model | Evaluation Split | Accuracy |
| --- | --- | --- |
| TF-IDF + Logistic Regression | Test | 90.93% |
| TF-IDF + MLP | Validation | 91.48% |
| Fine-tuned DistilBERT | Test | 92.17% |

DistilBERT achieved the highest recorded test accuracy, showing the benefit of transformer-based language understanding for headline classification.

## Team Members and Workload Distribution

| Name | Role | Responsibilities |
| --- | --- | --- |
| Bibek Sharma | NLP Developer & Researcher | Dataset handling, TF-IDF modeling, BERT fine-tuning |
| Ankit Paudel | DL Engineer | DNN architecture, model training, evaluation |
| Sohan Lama | Frontend / Visualization Developer | Charts, model output display, Streamlit demo |

## Repository Structure

```text
.
├── app.py                 # Streamlit demo web application
├── FInal.py               # Main training and evaluation pipeline
├── Requirement.txt        # Python dependencies
├── README.md              # Project documentation
└── outputs/               # Generated prediction logs and result summaries
    ├── baseline_preds_test.csv
    ├── baseline_preds_val.csv
    ├── bert_preds_test.csv
    ├── bert_preds_val.csv
    ├── mlp_preds_val.csv
    └── results.csv
```

The `models/` directory is generated after running the training pipeline. It stores artifacts such as the TF-IDF vectorizer, Logistic Regression model, MLP model, and fine-tuned DistilBERT model.

Note: the current repository includes generated CSV results in `outputs/`. If the `models/` directory is not present after cloning, run the training pipeline first before launching the Streamlit demo.

Image files such as confusion matrices, comparison charts, or Streamlit screenshots can also be stored in `outputs/` after they are generated. At the moment, the committed result artifacts are CSV files.

## Setup

### 1. Clone the Repository

```bash
git clone <repo_url>
cd news_headline_classifier-main
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

On Windows:

```bash
venv\Scripts\activate
```

On macOS or Linux:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r Requirement.txt
```

Main libraries used:

- `scikit-learn`
- `torch`
- `transformers`
- `datasets`
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `streamlit`
- `joblib`

## Running the Training Pipeline

Run the main script to train the models, evaluate performance, and generate output files:

```bash
python FInal.py
```

The pipeline performs the following steps:

- Downloads and loads the AG News dataset
- Uses a 50,000-sample training subset
- Creates train and validation splits
- Trains the TF-IDF + Logistic Regression baseline
- Trains the TF-IDF + MLP neural network
- Fine-tunes DistilBERT for sequence classification
- Evaluates models on validation and test data
- Saves model artifacts and prediction outputs

## Running the Streamlit Demo

After the models are trained and saved, launch the web app:

```bash
streamlit run app.py
```

The app allows users to:

- Enter a custom news headline
- Select one or more models for prediction
- View the predicted topic category
- Compare confidence scores across all categories

## Output Files

The `outputs/` folder contains generated experiment artifacts:

- [`outputs/results.csv`](outputs/results.csv): final accuracy comparison for Logistic Regression, MLP, and DistilBERT
- [`outputs/baseline_preds_val.csv`](outputs/baseline_preds_val.csv): Logistic Regression validation predictions with true labels and predicted labels
- [`outputs/baseline_preds_test.csv`](outputs/baseline_preds_test.csv): Logistic Regression test predictions with true labels and predicted labels
- [`outputs/mlp_preds_val.csv`](outputs/mlp_preds_val.csv): MLP validation predictions with true labels and predicted labels
- [`outputs/bert_preds_val.csv`](outputs/bert_preds_val.csv): DistilBERT validation predictions with true labels and predicted labels
- [`outputs/bert_preds_test.csv`](outputs/bert_preds_test.csv): DistilBERT test predictions with true labels and predicted labels

## Result Images and Visualizations

The training script displays evaluation plots such as confusion matrices and model comparison charts during execution. These images are useful for portfolio presentation because they make the model performance easier to understand visually.

Recommended image artifacts to add to `outputs/`:

- `baseline_confmat_val.png`: Logistic Regression validation confusion matrix
- `mlp_confmat_val.png`: MLP validation confusion matrix
- `bert_confmat_val.png`: DistilBERT validation confusion matrix
- `bert_confmat_test.png`: DistilBERT test confusion matrix
- `model_comparison.png`: accuracy comparison across models
- `streamlit_demo.png`: screenshot of the Streamlit headline classifier demo

If these image files are generated later, they can be linked directly in this README for a stronger portfolio presentation.

## Future Improvements

- Add saved confusion matrix images for each model
- Rename `FInal.py` to `news_headline_classifier.py` for cleaner naming
- Rename `Requirement.txt` to `requirements.txt` for standard Python convention
- Add more detailed preprocessing and error analysis
- Deploy the Streamlit application online
- Add screenshots or a short demo GIF to improve the portfolio presentation

## License

This project is intended for academic and portfolio use. It may be modified and extended for learning, research, or demonstration purposes.
