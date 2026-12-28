# AgriSense AI 🌱
### AI-Powered Crop Recommendation and Soil Analysis for Pakistan

AgriSense AI is a **Streamlit-based smart agriculture application** that helps users explore suitable crops using soil nutrient values and weather conditions. The application uses a trained machine-learning pipeline to rank crop recommendations from seven input features and provides tools for soil-report input, crop comparison, model insights, prediction history, and basic agricultural assistance.

The project includes Pakistan-focused crop profiles and regional crop filtering to make the recommendations more relevant to different agricultural regions.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Input Features](#input-features)
- [Installation and Setup](#installation-and-setup)
- [Run the Application](#run-the-application)
- [How to Use](#how-to-use)
- [Machine Learning Model](#machine-learning-model)
- [Dataset](#dataset)
- [Training the Model](#training-the-model)
- [Important Notes](#important-notes)
- [Troubleshooting](#troubleshooting)
- [Contributors](#contributors)
- [License](#license)

---

## Project Overview

Choosing a suitable crop depends on several factors, including soil nutrients, soil pH, temperature, humidity, and rainfall. AgriSense AI brings these measurements together in one application.

Users can enter field conditions manually or upload a soil report, review the crop priority results, and explore additional information through the application's dashboard and analysis pages.

**Project goal:** provide an accessible, data-driven tool for exploring crop suitability. Its predictions are intended as decision support and should not replace laboratory soil testing or advice from qualified agricultural professionals.

## Key Features

- **User access:** create an account, log in, or continue as a guest.
- **Crop recommendation:** predict and rank suitable crops using soil and weather inputs.
- **Pakistan regional crop support:** select a region and optionally include Pakistan-focused crop profiles.
- **Urdu crop names:** enable Urdu crop names in the application.
- **Soil report:** upload a TXT, CSV, PDF, PNG, JPG, or JPEG report and review the extracted readings before analysis.
- **Crop comparison:** compare selected crops using dataset-based averages and charts.
- **Dashboard:** view a summary of recent activity and crop recommendation information.
- **Model insights:** explore model evaluation information.
- **Dataset explorer:** view the crop dataset and filter records by crop.
- **Prediction history:** review previous recommendations.
- **AI Farm Assistant:** get basic, rule-based guidance about soil pH, NPK/fertilizer readings, and crop recommendations.
- **Exportable reports:** generate a PDF report for a crop recommendation.
- **Theme selection:** choose from the available application themes.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive web application |
| Pandas | Dataset handling and data analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine-learning pipeline and crop classification |
| Joblib | Saving and loading the trained model |
| Altair | Data visualizations |
| ReportLab | PDF report generation |
| pypdf | Reading PDF soil reports |
| Pillow | Image handling |
| pytesseract | OCR support for image-based reports |
| SQLite | Local database support in the authentication module |
| PostgreSQL (optional) | Database support when configured through `DATABASE_URL` |

## Project Structure

```text
AgriSense-AI/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── config.toml
├── index.html
├── agrisense_farm_background.jpg
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── prediction_history.csv
│   └── raw/
│       ├── Crop_recommendation.csv
│       └── Crop_recommendation_pk.csv
│
├── models/
│   ├── agrisense_crop_pipeline.joblib
│   ├── best_crop_pipeline.joblib
│   ├── confusion_matrix.csv
│   └── cv_metrics.json
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── scripts/
│   ├── augment_pakistan_crops.py
│   └── train_cv.py
│
└── src/
    ├── __init__.py
    ├── auth_db.py
    ├── chatbot.py
    ├── eda.py
    ├── pdf_report.py
    ├── predict.py
    └── train_pipeline.py
```

## Input Features

The crop recommendation model uses the following seven numerical features:

| Feature | Description |
|---|---|
| Nitrogen (N) | Nitrogen value in the soil |
| Phosphorus (P) | Phosphorus value in the soil |
| Potassium (K) | Potassium value in the soil |
| Temperature | Temperature of the growing environment |
| Humidity | Relative humidity |
| pH | Soil acidity or alkalinity |
| Rainfall | Rainfall measurement |

Enter values from a reliable soil test and local weather information. Use the units and value ranges expected by the supplied dataset.

## Installation and Setup

### 1. Download the project

Clone the repository:

```bash
git clone https://github.com/HTN-GROUP/AgriSense-AI.git
```

Move into the project directory:

```bash
cd AgriSense-AI
```

You can also download the repository as a ZIP file from GitHub and extract it.

### 2. Create a virtual environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install the required packages

```bash
pip install -r requirements.txt
```

The main application imports Altair for charts. If it is not installed by the requirements file, install it separately:

```bash
pip install altair
```

### 4. Run the application

From the main project directory, execute:

```bash
streamlit run app.py
```

Streamlit will show a local address in the terminal, usually:

```text
http://localhost:8501
```

Open the displayed address in your web browser.

## How to Use

1. Start AgriSense AI.
2. Continue as a guest, or create an account / log in.
3. Open the **Recommend** page.
4. Select the relevant Pakistan region, if applicable.
5. Enter the N, P, K, temperature, humidity, pH, and rainfall values.
6. Submit the readings to view the crop recommendation and priority ranking.
7. Open **Soil report** to upload a supported report file and review the readings.
8. Use **Compare crops**, **Model insights**, and **Dataset** to explore the available data.
9. Visit **History** to review previous recommendations.
10. Open **AI Farm Assistant** for basic questions about soil readings and crop recommendations.

## Machine Learning Model

The project uses a **Random Forest classification pipeline** for crop prediction.

The training workflow in `scripts/train_cv.py` includes:

1. Loading the crop recommendation dataset.
2. Preparing the original dataset and Pakistan-focused crop data.
3. Separating the input features from the target crop labels.
4. Splitting the data into training and test sets using stratification.
5. Establishing a baseline using a `DummyClassifier`.
6. Training and tuning a Random Forest pipeline with `GridSearchCV` and stratified five-fold cross-validation.
7. Evaluating the selected model on the held-out test set.
8. Saving the trained pipeline and evaluation outputs.

The trained model and evaluation files are stored in the `models/` directory.

## Dataset

The project contains the following dataset files:

- `data/raw/Crop_recommendation.csv` — original crop recommendation dataset.
- `data/raw/Crop_recommendation_pk.csv` — Pakistan-focused augmented dataset generated by the training workflow.

The dataset includes crop labels and the numerical soil and climate features used by the model. Keep the expected dataset files in their specified locations so the application and training scripts can load them.

## Training the Model

To retrain the model, activate your virtual environment and run this command from the project root:

```bash
python scripts/train_cv.py
```

The script expects the original dataset at:

```text
data/raw/Crop_recommendation.csv
```

It generates the Pakistan-focused dataset and updates the trained model and evaluation files under `models/`.

**Note:** Retraining can take some time because the training script performs cross-validation and hyperparameter search.

## Important Notes

- Crop recommendations are predictions from the supplied dataset and trained model; they are not guarantees of crop yield or success.
- Regional crop profiles and model outputs should be validated against local agricultural conditions.
- Check extracted soil-report values carefully before using them.
- Image-based OCR requires the Tesseract OCR application to be installed separately and accessible through the system PATH. Installing the Python package alone may not be sufficient.
- The authentication module can use SQLite locally. PostgreSQL support is available when a valid `DATABASE_URL` is configured.
- Keep passwords, database URLs, API credentials, and other private configuration values out of GitHub. Use environment variables or an untracked secrets file for private values.

## Troubleshooting

### `streamlit` is not recognized

Activate the virtual environment and install the dependencies:

```bash
pip install -r requirements.txt
```

Then run:

```bash
python -m streamlit run app.py
```

### `ModuleNotFoundError`

Make sure the virtual environment is active and install the missing package. For example:

```bash
pip install altair
```

### Dataset not found

Confirm that this file exists:

```text
data/raw/Crop_recommendation.csv
```

Run Streamlit from the main project directory.

### Model file not found

Check that the trained model file is present at the path expected by the application:

```text
models/agrisense_crop_pipeline.joblib
```

### Image report extraction is not working

Install Tesseract OCR on your computer and ensure that its executable is available through the system PATH. Also confirm that the uploaded image is clear and readable.

## Contributors

Add the names of all project team members here:

- **[Tayyaba Maqsood]**
- **[Hammad Ahmad]**
- **[Nawal Fatima]**

## License

No license file was found in the project. Unless a license is added, the repository does not grant an explicit open-source license for reuse or redistribution.
