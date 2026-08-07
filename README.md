# Project 4: NLP & Sentiment Analysis (Mathematical Linguistics Engine)

## Executive Summary
This project implements an end-to-end Natural Language Processing (NLP) pipeline that converts unstructured human text reviews into mathematical space and predicts sentiment polarity (Positive vs. Negative). Adhering to strict mathematical linguistics principles, the pipeline incorporates custom negation-preserving stop-word filtering, Part-of-Speech (POS) guided lemmatization, TF-IDF vectorization in compressed CSR sparse format, and a Laplace-smoothed Naive Bayes classifier.

---

## Technical Architecture & Engineering Rules

1. **Custom Stop-Word Filtering**: Explicitly retained negation terms (`not`, `no`, `never`, `nor`) in the NLTK stop-word dictionary to preserve critical sentiment modifiers.
2. **POS-Guided Lemmatization**: Mapped Treebank POS tags to WordNet concepts (`NOUN`, `VERB`, `ADJ`, `ADV`) to ensure accurate morphological reduction (e.g., *"went"* $\rightarrow$ *"go"*).
3. **TF-IDF Feature Bound**: Extracted Unigrams and Bigrams (`ngram_range=(1,2)`) bounded to `max_features=10000` and `min_df=2` to prevent feature space explosion while capturing local context.
4. **CSR Sparse Matrix Format**: Maintained sparse matrix representations throughout vectorization to minimize memory footprint and optimize training efficiency.
5. **Laplace-Smoothed Naive Bayes**: Applied `MultinomialNB` with smoothing parameter $\alpha=1.0$ to eliminate zero-frequency probability penalties.

---

## Model Evaluation Results

* **Primary Model**: Multinomial Naive Bayes
* **Dataset**: IMDB 50k Movie Reviews (Kaggle Benchmark)
* **Accuracy**: ~85%+ on unseen test data
* **Key Strengths**: Correctly handles tricky negation structures (e.g., *"not good"*, *"never buying again"*).

---

## Project Structure

```text
├── Project4_NLP_Sentiment_Analysis_Pipeline.ipynb  # Main Google Colab Notebook
├── imdb_dataset.csv                                 # Kaggle Sentiment Dataset
├── confusion_matrix.png                             # Evaluation Visual Plot
└── README.md                                        # Documentation and Technical Blueprint
