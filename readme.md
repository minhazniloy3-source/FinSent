
# FinSent – Financial News Sentiment Classification

A Machine Learning-based application that classifies financial news text into **Positive, Negative, and Neutral** sentiment categories.

## Project Overview

FinSent uses Natural Language Processing (NLP) and supervised Machine Learning to identify sentiment in financial news statements.

The application provides an interactive interface built with Streamlit, allowing users to enter financial news text and receive sentiment predictions.

## Machine Learning Approach

- **Algorithm:** Linear Support Vector Machine (Linear SVM)
- **Feature Extraction:** TF-IDF Vectorization
- **N-gram Range:** Unigram (1, 1)
- **Maximum Features:** 5,000
- **Minimum Document Frequency:** 2
- **Class Weight:** Balanced
- **Regularization Parameter:** C = 0.5

## Model Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 78.93% |
| Macro F1-Score | 75.67% |

### Classification Results

| Sentiment | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Negative | 0.74 | 0.73 | 0.73 |
| Neutral | 0.83 | 0.86 | 0.84 |
| Positive | 0.71 | 0.67 | 0.69 |

## Technologies Used

- Python
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Streamlit
- Joblib

## Run Locally

1. Clone this repository.
2. Install the required dependencies:

   `pip install -r requirements.txt`

3. Run the application:

   `streamlit run app.py`

## Project Structure

- `app.py` – Streamlit application
- `finsent_final_model.pkl` – Trained Linear SVM model
- `finsent_final_tfidf.pkl` – Fitted TF-IDF vectorizer
- `requirements.txt` – Python dependencies

## Limitations

The model uses TF-IDF features and does not fully understand contextual meaning. Its predictions are classifications, not calibrated probabilities or financial recommendations.

## Disclaimer

This project was developed for academic and educational purposes as part of a Machine Learning course.
