# AI & Technology Sentiment Analysis

An NLP and Machine Learning project that analyses text and classifies its sentiment into three categories: **Positive, Negative, and Neutral**.

## Live Demo

**Streamlit Deployment:** https://ai-technology-sentiment-analysis-gzadcmzjej63djank8xm46.streamlit.app/

## Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning techniques to understand the sentiment expressed in text related to AI and technology.

The application accepts text input from users and predicts its sentiment along with the probability scores for each sentiment category.

## Technologies Used

- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Streamlit
- Plotly
- Joblib

## Project Workflow

1. **Data Preparation:** Loaded the labelled text dataset and separated input features and target labels.
2. **Text Preprocessing:** Converted text to lowercase and removed URLs, mentions, HTML tags, and extra whitespace.
3. **Tokenization:** Split text into individual words.
4. **Stopword Removal:** Removed common English stopwords while preserving important negation words.
5. **Lemmatization:** Converted words into their base forms.
6. **Feature Extraction:** Applied TF-IDF Vectorization with a maximum of 5,000 features.
7. **Model Training:** Trained a Logistic Regression classifier.
8. **Evaluation:** Evaluated model predictions using accuracy and a classification report.
9. **Deployment:** Integrated the trained model into a Streamlit application using Pickle/Joblib.

## Model Details

| Component | Technique |
|---|---|
| Text preprocessing | NLTK |
| Feature extraction | TF-IDF |
| Maximum features | 5,000 |
| Classification algorithm | Logistic Regression |
| Output classes | Positive, Negative, Neutral |

## Application Features

- User-friendly Streamlit interface.
- Text input for sentiment analysis.
- Prediction of Positive, Negative, or Neutral sentiment.
- Probability scores for all three classes.
- Visual representation of prediction probabilities.
- Display of processed text.

## Project Structure

```text
AI-Technology-Sentiment-Analysis/
│
├── app.py
├── requirements.txt
├── Model_Sentimental(1).pkl
├── README.md
└── .gitignore
```

## How to Run Locally

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**2. Navigate to the project directory**

```bash
cd AI-Technology-Sentiment-Analysis
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

**4. Activate the environment**

Windows:

```bash
venv\Scripts\activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the Streamlit application**

```bash
streamlit run app.py
```

## Future Improvements

- Expand the dataset with more AI and technology-related text.
- Experiment with additional machine learning algorithms.
- Explore advanced NLP techniques and transformer-based models.
- Improve model performance through hyperparameter tuning.

## Author

Developed as a hands-on Machine Learning and NLP project to explore text preprocessing, feature extraction, sentiment classification, and application deployment.
