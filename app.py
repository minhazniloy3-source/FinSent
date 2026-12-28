
import streamlit as st
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay



st.set_page_config(
    page_title="FinSent | Financial Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)



@st.cache_resource
def load_model():
    model = joblib.load("finsent_final_model.pkl")
    vectorizer = joblib.load("finsent_final_tfidf.pkl")
    return model, vectorizer


model, vectorizer = load_model()


st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

[data-testid="stSidebar"] {
    background-color: #101b33;
}

[data-testid="stSidebar"] * {
    color: #e6edf7;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #14284c, #2455a4);
    padding: 38px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 700;
    margin-bottom: 10px;
}

.hero p {
    color: #dbeafe;
    font-size: 17px;
}

.section-title {
    color: #14284c;
    font-size: 25px;
    font-weight: 700;
    margin-top: 20px;
}

.info-card {
    background: white;
    border: 1px solid #e1e8f0;
    border-radius: 14px;
    padding: 24px;
    min-height: 150px;
}

.info-card h3 {
    color: #183153;
    font-size: 20px;
}

.info-card p {
    color: #64748b;
    font-size: 15px;
}

.result-positive {
    background: #e8f7ee;
    border: 1px solid #a7dfbc;
    border-radius: 14px;
    padding: 25px;
    text-align: center;
    color: #166534;
    font-size: 27px;
    font-weight: 700;
}

.result-negative {
    background: #fff0f0;
    border: 1px solid #f3b4b4;
    border-radius: 14px;
    padding: 25px;
    text-align: center;
    color: #991b1b;
    font-size: 27px;
    font-weight: 700;
}

.result-neutral {
    background: #edf4ff;
    border: 1px solid #b7d2f7;
    border-radius: 14px;
    padding: 25px;
    text-align: center;
    color: #1e40af;
    font-size: 27px;
    font-weight: 700;
}

div.stButton > button {
    background-color: #2455a4;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 12px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #173e7d;
    color: white;
}

.footer {
    text-align: center;
    color: #94a3b8;
    padding-top: 25px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)



with st.sidebar:

    st.markdown("## 📈 FinSent")
    st.caption("FINANCIAL INTELLIGENCE PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Sentiment Analyzer", "Project Overview"]
    )

    st.divider()

    st.markdown("### Model Information")

    st.write("**Algorithm:** Linear SVM")
    st.write("**Sentiment Classes:** 3")
    st.write("**Test Accuracy:** 78.93%")
    st.write("**Macro F1-Score:** 75.67%")

    st.divider()

    st.caption("CSE466 | Machine Learning Project")




if page == "Sentiment Analyzer":



    st.markdown("""
    <div class="hero">
        <h1>Financial Sentiment Analyzer</h1>
        <p>
        Transform financial news into meaningful sentiment insights
        using a trained Machine Learning classification model.
        </p>
    </div>
    """, unsafe_allow_html=True)



    st.markdown(
        '<p class="section-title">Model Performance</p>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Test Accuracy", "78.93%")

    with col2:
        st.metric("Macro F1-Score", "75.67%")

    with col3:
        st.metric("Algorithm", "Linear SVM")

    st.divider()

    

    st.markdown(
        '<p class="section-title">Analyze Financial News</p>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter a financial headline or news statement "
        "to identify its predicted sentiment."
    )

    news = st.text_area(
        "Financial News Input",
        placeholder=(
            "Example: The company reported a significant "
            "increase in annual profit."
        ),
        height=160,
        key="news_input"
    )



    st.markdown("**Try an example:**")

    sample_col1, sample_col2, sample_col3 = st.columns(3)

    with sample_col1:

        if st.button("Positive Example", use_container_width=True):

            st.session_state["news_input"] = (
                "The company reported a significant increase "
                "in annual profit driven by strong sales growth."
            )

            st.rerun()

    with sample_col2:

        if st.button("Negative Example", use_container_width=True):

            st.session_state["news_input"] = (
                "The company suffered a major financial loss "
                "as declining revenue and rising costs "
                "weakened its business performance."
            )

            st.rerun()

    with sample_col3:

        if st.button("Neutral Example", use_container_width=True):

            st.session_state["news_input"] = (
                "The company announced its annual financial "
                "report today including details of revenue "
                "and business operations."
            )

            st.rerun()

   

    if st.button("Analyze Sentiment", use_container_width=True):

        news = st.session_state["news_input"]

        if not news.strip():

            st.warning(
                "Please enter some financial news before analysis."
            )

        else:

            news_tfidf = vectorizer.transform([news])

            prediction = model.predict(news_tfidf)[0]

            st.markdown(
                '<p class="section-title">Analysis Result</p>',
                unsafe_allow_html=True
            )

            if prediction == "positive":

                st.markdown("""
                <div class="result-positive">
                    POSITIVE SENTIMENT
                </div>
                """, unsafe_allow_html=True)

                st.write(
                    "The model identifies positive sentiment "
                    "in the submitted financial text."
                )

            elif prediction == "negative":

                st.markdown("""
                <div class="result-negative">
                     NEGATIVE SENTIMENT
                </div>
                """, unsafe_allow_html=True)

                st.write(
                    "The model identifies negative sentiment "
                    "in the submitted financial text."
                )

            else:

                st.markdown("""
                <div class="result-neutral">
                     NEUTRAL SENTIMENT
                </div>
                """, unsafe_allow_html=True)

                st.write(
                    "The model identifies neutral sentiment "
                    "in the submitted financial text."
                )

            st.caption(
                "Prediction generated by the trained Linear SVM model. "
                "This output is a classification, not a probability."
            )

    st.divider()

   

    st.markdown(
        '<p class="section-title">Technology & Methodology</p>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="info-card">
            <h3>Machine Learning</h3>
            <p>
            Linear Support Vector Machine<br>
            TF-IDF text feature extraction<br>
            Three-class sentiment classification<br>
            Scikit-learn implementation
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="info-card">
            <h3>Application</h3>
            <p>
            Python-based ML pipeline<br>
            Streamlit interactive interface<br>
            Joblib model serialization<br>
            Real-time text prediction
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.caption(
        "Disclaimer: This application is developed for academic "
        "and research purposes. Predictions may not fully capture "
        "financial context or complex market interpretation."
    )



elif page == "Project Overview":

 

    st.markdown("""
    <div class="hero">
        <h1>Project Overview</h1>
        <p>
        Machine Learning-Based Financial News Sentiment Classification
        </p>
        <p>
        An academic Machine Learning project focused on automated
        sentiment identification in financial news text.
        </p>
    </div>
    """, unsafe_allow_html=True)


    st.markdown(
        '<p class="section-title">01 | Project Objective</p>',
        unsafe_allow_html=True
    )

    st.write("""
    The objective of this project is to develop a Machine Learning
    system capable of automatically classifying financial news
    into Positive, Negative, and Neutral sentiment categories.

    The system uses Natural Language Processing techniques
    to convert textual information into numerical features and
    applies a supervised classification algorithm to generate
    sentiment predictions.
    """)

    

    st.markdown(
        '<p class="section-title">02 | Dataset Description</p>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Original Records", "4,846")

    with col2:
        st.metric("Sentiment Classes", "3")

    with col3:
        st.metric("Test Samples", "726")

    st.write("""
    The dataset contains financial news statements labeled
    with sentiment categories. Each record consists of
    a sentiment label and corresponding news text.

    **Sentiment categories:**

    - Positive: Favorable outcomes, growth, improvement, or profit.
    - Negative: Unfavorable outcomes, losses, decline, or difficulties.
    - Neutral: Information without clearly positive or negative sentiment.
    """)

    

    st.markdown(
        '<p class="section-title">03 | Data Preprocessing</p>',
        unsafe_allow_html=True
    )

    st.write("""
    The following preprocessing procedures were applied:

    - Removed missing records.
    - Removed leading and trailing whitespace.
    - Eliminated empty news statements.
    - Removed duplicate records.
    - Standardized sentiment labels to lowercase.
    - Identified and removed identical news texts with conflicting
      sentiment labels.
    - Split the dataset into training, validation, and test sets
      using stratified sampling.

    The TF-IDF vectorizer was fitted only on training data during
    model development to prevent validation and test data from
    influencing vocabulary construction.
    """)

    # 04 - FEATURE EXTRACTION

    st.markdown(
        '<p class="section-title">04 | Feature Extraction</p>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <h3>TF-IDF Vectorization</h3>
        <p>
        Term Frequency-Inverse Document Frequency (TF-IDF) converts
        textual news into numerical feature vectors. It assigns
        importance to words based on their frequency in a document
        and their relative rarity across the dataset.
        </p>
        <p>
        Configuration: Unigram (1, 1), maximum vocabulary size 5,000,
        minimum document frequency 2, and lowercase text processing.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # 05 - MACHINE LEARNING MODEL

    st.markdown(
        '<p class="section-title">05 | Machine Learning Model</p>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <h3>Linear Support Vector Machine</h3>
        <p>
        Linear SVM learns decision boundaries between sentiment
        classes in the numerical TF-IDF feature space.
        It is suitable for sparse, high-dimensional text data
        and is computationally efficient for traditional NLP tasks.
        </p>
        <p>
        Final configuration: C = 0.5, class_weight = balanced,
        random_state = 42, max_iter = 5000.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # 06 - MODEL DEVELOPMENT

    st.markdown(
        '<p class="section-title">06 | Model Development & Experiments</p>',
        unsafe_allow_html=True
    )

    st.write("""
    Several Machine Learning algorithms were initially evaluated:

    - Dummy Majority Classifier
    - Logistic Regression
    - Linear Support Vector Machine
    - Multinomial Naive Bayes

    Further validation experiments examined:

    - TF-IDF n-gram configurations
    - SVM regularization parameter C
    - Class weighting strategies
    - Maximum vocabulary size
    - Minimum document frequency

    Linear SVM was selected based on its validation performance,
    accuracy, and suitability for text classification.
    """)

    st.info(
        "Validation comparison: Linear SVM achieved 77.24% accuracy "
        "and 71.19% Macro F1. Logistic Regression achieved 76.41% "
        "accuracy and 71.25% Macro F1."
    )

   

    st.markdown(
        '<p class="section-title">07 | Final Model Evaluation</p>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Test Accuracy", "78.93%")

    with col2:
        st.metric("Test Macro F1", "75.67%")

    with col3:
        st.metric("Test Samples", "726")

    st.write("### Classification Report")

    report_df = pd.DataFrame({
        "Class": ["Negative", "Neutral", "Positive"],
        "Precision": [0.74, 0.83, 0.71],
        "Recall": [0.73, 0.86, 0.67],
        "F1-Score": [0.73, 0.84, 0.69],
        "Support": [91, 431, 204]
    })

    st.dataframe(
        report_df,
        use_container_width=True,
        hide_index=True
    )

    st.write("""
    Accuracy measures the overall proportion of correct predictions.

    Macro F1 calculates the F1-score for each class and averages
    them equally, providing a balanced evaluation when class
    distributions are unequal.
    """)

   

    st.markdown(
        '<p class="section-title">08 | Model Explanation - Confusion Matrix</p>',
        unsafe_allow_html=True
    )

    st.write("""
    The confusion matrix illustrates the classification performance
    of the trained Linear SVM model across the three sentiment classes.

    Rows represent actual sentiment, while columns represent
    predicted sentiment. Diagonal values indicate correct predictions.
    """)

    

    cm = np.array([
        [66, 15, 10],
        [16, 370, 45],
        [7, 60, 137]
    ])

    fig, ax = plt.subplots(figsize=(8, 5))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Negative", "Neutral", "Positive"]
    )

    disp.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title("Linear SVM - Test Confusion Matrix")
    ax.set_xlabel("Predicted Sentiment")
    ax.set_ylabel("Actual Sentiment")

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "The model performs best on Neutral sentiment and has more "
        "difficulty distinguishing Positive from Neutral news."
    )



    st.markdown(
        '<p class="section-title">09 | Error Analysis</p>',
        unsafe_allow_html=True
    )

    st.write("""
    The model correctly classified 573 out of 726 test samples.
    A total of 153 predictions were incorrect.

    The most frequent confusion occurred between Positive and
    Neutral sentiment:

    - Positive predicted as Neutral: 60 cases
    - Neutral predicted as Positive: 45 cases

    These errors indicate that financial news may contain subtle
    sentiment cues or contextual meanings that are difficult
    to capture using word-frequency-based features alone.
    """)



    st.markdown(
        '<p class="section-title">10 | Limitations</p>',
        unsafe_allow_html=True
    )

    st.write("""
    - TF-IDF mainly represents word patterns and does not fully
      understand sentence context.
    - Financial statements may contain mixed or subtle sentiment.
    - The dataset has an unequal distribution of sentiment classes.
    - Model predictions are not calibrated confidence scores.
    - The system is a text classifier, not a financial forecasting
      or investment recommendation tool.
    - The existing test set was examined during development,
      so its results should not be considered a completely
      untouched independent evaluation.
    """)

  

    st.markdown(
        '<p class="section-title">11 | Future Improvements</p>',
        unsafe_allow_html=True
    )

    st.write("""
    Potential future improvements include:

    - Evaluation on an external financial news dataset.
    - Testing character-level TF-IDF features.
    - Exploring transformer-based NLP models.
    - Improving positive and neutral sentiment discrimination.
    - Expanding the dataset with more diverse financial statements.
    - Adding prediction history and analytical visualizations.
    - Deploying the application on a public hosting platform.
    """)

    

    st.markdown(
        '<p class="section-title">12 | Technology Stack</p>',
        unsafe_allow_html=True
    )

    tech_df = pd.DataFrame({
        "Technology": [
            "Python",
            "Pandas",
            "Scikit-learn",
            "Joblib",
            "Matplotlib",
            "Streamlit"
        ],
        "Purpose": [
            "Programming language",
            "Dataset handling and preprocessing",
            "TF-IDF and Machine Learning",
            "Model saving and loading",
            "Confusion matrix visualization",
            "Interactive web application"
        ]
    })

    st.dataframe(
        tech_df,
        use_container_width=True,
        hide_index=True
    )

    # FOOTER

    st.divider()

    st.markdown("""
    <div class="footer">
        FinSent | Machine Learning-Based Financial News Sentiment Classification<br>
        CSE466 Academic Project
    </div>
    """, unsafe_allow_html=True)
