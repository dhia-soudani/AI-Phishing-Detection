# AI Phishing Detection

**An AI-powered cybersecurity application for analyzing suspicious emails, URLs, and HTML content.**

AI Phishing Detection combines Machine Learning and rule-based security analysis to identify potential phishing threats, detect suspicious patterns, and provide explainable results.

**Live Demo:** [Launch AI Phishing Detection](https://ai-phishing-detection-fowaxldyfyj93s2ue2e7rm.streamlit.app/)

**GitHub Repository:** [AI-Phishing-Detection](https://github.com/dhia-soudani/AI-Phishing-Detection)

---

## Overview

Phishing attacks are becoming increasingly sophisticated, using deceptive emails, malicious links, and fraudulent web content to trick users into revealing sensitive information.

AI Phishing Detection aims to make threat analysis more accessible by combining Machine Learning techniques with cybersecurity analysis.

The application goes beyond simply classifying an email as legitimate or suspicious. It provides risk scores, identifies suspicious indicators, and explains why specific content may represent a potential security threat.

The project combines an ML-based email classifier with separate rule-based URL, HTML, and XSS detection components.

## Key Features

### 1. Email Analysis
- Analyze email subjects and body content.
- Classify emails using a Machine Learning model.
- Identify suspicious textual patterns.
- Display classification results and risk indicators.

### 2. URL Analysis
- Detect suspicious URLs and IP-based links.
- Identify URL shorteners.
- Examine suspicious redirects.
- Detect potentially misleading domains and other phishing indicators.

### 3. HTML Analysis
- Inspect HTML content for suspicious elements.
- Identify potentially dangerous HTML structures.
- Detect suspicious forms and redirection mechanisms.
- Analyze potentially deceptive webpage content.

### 4. XSS Detection
- Identify potentially dangerous JavaScript patterns.
- Detect suspicious HTML event handlers.
- Flag potentially malicious script-related content.

### 5. Explainable Results
- Display risk scores.
- Highlight detected security indicators.
- Provide detailed explanations for suspicious findings.
- Help users understand why content may be dangerous.

### 6. Interactive Dashboard
- User-friendly Streamlit interface.
- Organized analysis results.
- Clear presentation of security indicators.

## Live Demo

You can access and test the application directly:

**[AI Phishing Detection – Live Application](https://ai-phishing-detection-fowaxldyfyj93s2ue2e7rm.streamlit.app/)**

The application allows users to explore email classification, URL analysis, HTML inspection, and XSS detection.

## Machine Learning Architecture

The email classification component uses a **TF-IDF + Logistic Regression pipeline** implemented with Scikit-learn.

### Classification Workflow

1. **Email Input:** The user submits an email subject and body.
2. **Text Preprocessing:** Text is normalized, and anonymization tokens are removed.
3. **TF-IDF Vectorization:** Email text is transformed into numerical features using unigrams and bigrams.
4. **Logistic Regression:** The classifier evaluates the extracted features.
5. **Classification Output:** The email is classified as legitimate or suspicious.

### Model Configuration

| Component | Configuration |
|---|---|
| Feature Extraction | TF-IDF |
| N-gram Range | (1, 2) |
| Minimum Document Frequency | 5 |
| Maximum Document Frequency | 0.95 |
| Maximum Features | 200,000 |
| Classifier | Logistic Regression |
| Regularization Parameter (C) | 1.0 |
| Maximum Iterations | 1,000 |
| Train/Test Split | 80/20 |
| Random State | 42 |

The model is implemented as a Scikit-learn Pipeline, combining text vectorization and classification into a single workflow.

### Evaluation Strategy

The training process includes:

- Stratified train/test splitting based on both dataset source and class label.
- Duplicate removal before dataset splitting.
- Classification evaluation using precision, recall, F1-score, and support.
- Source-holdout evaluation to assess generalization across different email sources.

## Technologies Used

### Programming Language
- **Python** – Main programming language.

### Machine Learning & NLP
- **Scikit-learn** – Machine Learning pipeline implementation, feature extraction, classification, and model evaluation.
- **TF-IDF** – Text feature extraction and numerical representation.
- **Logistic Regression** – Email classification algorithm.
- **Joblib** – Model serialization and loading.

### Data Processing & Analysis
- **Pandas** – Dataset manipulation, cleaning, and analysis.
- **NumPy** – Numerical computing and array operations.
- **PyArrow** – Reading and processing Parquet datasets.
- **SciPy** – Scientific computing.
- **Matplotlib** – Data visualization.
- **Seaborn** – Statistical data visualization.
- **Regular Expressions (Regex)** – Text normalization and pattern matching.

### Cybersecurity Analysis
- URL structure and pattern analysis.
- HTML content inspection.
- JavaScript and XSS pattern detection.
- Rule-based security checks.

### Web Application & Visualization
- **Streamlit** – Interactive web application and dashboard.
- **Altair** – Interactive data visualizations.

### Development & Testing
- **Git & GitHub** – Version control and source code management.
- **Pytest** – Automated testing.

## Dataset

The email classification model is trained using **MeAJOR (Merged Email Assets from Joint Open-source Repositories), version 2.0**.

- Dataset size: 108,685 emails.
- Labels: 0 = benign, 1 = suspicious/phishing.
- License: CC BY 4.0.

The dataset is cleaned and deduplicated before model training.

Only the email `subject` and `body` are used as model inputs. The `source` column is reserved for source-aware evaluation and is never used as a model feature.

The original dataset is not redistributed in this repository.

For detailed information about the dataset, preprocessing, observations, limitations, and attribution, see [DATASET.md](docs/DATASET.md).

## Installation and Setup

### Prerequisites

- Python 3.10 or later (use a version compatible with the installed dependencies).
- Git.

### 1. Clone the Repository

```bash
git clone https://github.com/dhia-soudani/AI-Phishing-Detection.git
cd AI-Phishing-Detection
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will be available locally through the URL provided by Streamlit.

### Training the Model

If you want to reproduce the model training process, first download the dataset as described in the dataset documentation and run:

```bash
python -m src.preprocessing
```

Then train the model:

```bash
python -m src.train
```

The trained pipeline is saved to:

```text
models/phishing_pipeline.joblib
```

To evaluate the model using a source-holdout strategy, for example:

```bash
python -m src.train --holdout trec7
```

## Model Scope and Limitations

- **Language Support:** The current Machine Learning model is designed for English-language emails only. Multilingual classification is not currently supported reliably.
- **Dataset Limitations:** The training dataset contains older email corpora, dating back to the early 2000s.
- **Classification Scope:** The suspicious class may include ordinary spam in addition to phishing emails. A suspicious classification should not automatically be interpreted as a confirmed phishing attack.
- **Anonymized Data:** The dataset contains anonymization tokens. The application applies corresponding normalization to its input, but real-world emails may contain information and structures not represented in the training data.
- **Detection Reliability:** Results indicate potential threats and should not be considered a guarantee that content is malicious or safe.

URL analysis and HTML/XSS security checks are handled by separate analysis components and are not directly part of the email classification model.

## Future Improvements

- Improve multilingual email classification.
- Expand and diversify the training dataset.
- Improve classification accuracy and reduce false positives.
- Enhance explainability and analysis reports.
- Improve detection against evolving phishing techniques.
- Extend HTML and URL security analysis capabilities.

## Disclaimer

This project is developed for educational purposes and cybersecurity awareness.

It is intended to support preliminary threat analysis and should not replace professional security solutions or manual investigation.

A low-risk result does not guarantee that an email, URL, or webpage is safe.

## Author

**Dhia Soudani**

Cybersecurity Student | Interested in Artificial Intelligence, Machine Learning, and Information Security.

- GitHub: [@dhia-soudani](https://github.com/dhia-soudani)

---

If you find this project useful, feel free to explore the repository, test the live application, and share your feedback or suggestions.

**Contributions and feedback are welcome.**
