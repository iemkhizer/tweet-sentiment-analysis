# Tweet Sentiment Analysis

Classifying tweets as **positive** or **negative** with Python, comparing three ways of
representing text: **bag of words**, **TF-IDF** and **Word2Vec embeddings** fed into a **CNN**.

Dataset: [Sentiment140](http://help.sentiment140.com/for-students), 1.6 million tweets labelled
automatically from emoticons (0 = negative, 4 = positive).

## Repository structure

```
.
├── data/                              # Sentiment140 CSVs (not committed, see below)
├── notebooks/
│   └── tweet-sentiment-analysis.ipynb
├── requirements.txt
├── LICENSE
└── README.md
```

## Workflow

### 1. Sampling and exploration
- Stratified random sample of **100,000 tweets** (50/50), label 4 mapped to 1.
- Dropped `user`, `flag`, `ids` and `date`: they carry no sentiment, and usernames could make the model
  learn *who* wrote a tweet instead of *what* it says.
- Explored class balance, tweet lengths (almost identical for both classes, about 74 characters)
  and the most frequent words per class. This also revealed noise such as URLs and HTML codes (`&quot;`, `&amp;`).

### 2. Text cleaning
- Decoded HTML entities, lower-cased, removed URLs, @mentions and the `#` sign.
- Expanded negations (`don't` → `do not`) and shortened repeated letters (`sooooo` → `soo`).
- Tokenized and removed NLTK stop words, **keeping negations** (`not`, `no`, `nor`, `never`)
  because they flip the meaning of a sentence.
- Lemmatized with WordNet (`liking` → `like`, `reasons` → `reason`).
- Dropped 494 tweets that were empty after cleaning, which left **99,506 tweets**.

### 3. Split and vectorization
- One stratified **80/20 train/test split** (79,604 / 19,902), reused for every model, including the CNN.
- **Bag of words** and **TF-IDF** with `max_features=5000` and `ngram_range=(1, 2)`, so pairs like
  *"not good"* become features. Both were fitted on the training data only.

### 4. Classic classifiers
- **Multinomial Naive Bayes** and **LinearSVC**, each trained on BoW and TF-IDF, compared with a
  majority-class baseline.
- Evaluated with confusion matrices, accuracy, precision, recall, F1, classification reports and ROC AUC.

### 5. Word2Vec + CNN
- **Word2Vec** (100 dimensions) trained on the training tweets only.
- Tweets turned into padded sequences of word IDs (length 30).
- **1D CNN**: Word2Vec embedding layer (fine-tuned), Conv1D (128 filters, 3-word window),
  global max pooling, dense layer with dropout, sigmoid output.
- Early stopping on validation loss. The best model came from epoch 2, before it started to overfit.

## Results (test set, 19,902 tweets)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| LinearSVC + BoW | 0.771 | 0.761 | 0.791 | **0.775** | 0.843 |
| LinearSVC + TF-IDF | 0.771 | 0.766 | 0.780 | 0.773 | 0.852 |
| CNN + Word2Vec | **0.779** | **0.804** | 0.736 | 0.769 | **0.859** |
| Naive Bayes + BoW | 0.766 | 0.773 | 0.751 | 0.762 | 0.839 |
| Naive Bayes + TF-IDF | 0.760 | 0.767 | 0.747 | 0.757 | 0.845 |
| Baseline (most frequent) | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 |

**Takeaways**
- All models beat the baseline by a wide margin, and they all cluster around 76–78% accuracy.
  The labels come from emoticons, so some are noisy, and that limits every model.
- The **CNN** has the best accuracy, precision and AUC, because it reads word order and knows that
  similar words are related. But the gain is small, it takes much longer to train, and it overfits quickly.
- **LinearSVC + TF-IDF** is almost as good, trains in seconds and is far simpler, so it is the
  most practical choice here.

## How to run

1. Download Sentiment140 and put `training.1600000.processed.noemoticon.csv` in `data/`.
   It is about 240 MB, so it is not committed. The file has no header and uses `latin-1` encoding.
2. Set up the environment:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

3. Open `notebooks/tweet-sentiment-analysis.ipynb` and run all cells. Data is loaded with relative
   paths (`../data/...`) and all randomness uses a fixed seed of 42.

## Tools

Python, pandas, NumPy, scikit-learn, NLTK, gensim, TensorFlow/Keras, Matplotlib, Seaborn, Jupyter.

## License

MIT, see [LICENSE](LICENSE).
