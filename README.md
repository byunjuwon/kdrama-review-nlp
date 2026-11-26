# Audience Perceptions of Korean Dramas: an NLP study

**MSc Data Science dissertation, Queen Mary University of London (2026), graded Distinction.**
Supervisor: Professor Arumugam Nallanathan.

How do international audiences talk about Korean dramas, and can the text of a review tell us how satisfied the reviewer was? This project combines **sentiment analysis, topic modelling and supervised text classification** on 10,614 MyDramaList reviews of 1,278 Korean dramas, written by 4,558 users.

## Key results

| Question | Method | Finding |
|---|---|---|
| Does review sentiment match the rating? | VADER compound score vs overall rating | 86.3% of reviews read as positive, but sentiment and rating correlate only moderately (**r = 0.395**). They measure related but different things. |
| What do people talk about? | LDA (5 topics, unigrams + bigrams) | *Acting, cast and music* is the most common topic (39.8% of reviews) with the highest sentiment (0.918). *Relationships and endings* has the lowest sentiment (0.462) and lowest average rating (6.52). |
| Can text predict satisfaction? | TF-IDF + class-weighted Logistic Regression | **89.3% accuracy, 0.872 macro-F1** on a held-out test set, against 0.416 macro-F1 for a majority-class baseline. |

### Sentiment rises with rating, but not neatly

![Average VADER sentiment by overall rating](figures/average_sentiment_by_rating.png)

### Words the classifier relies on

![Top predictive terms for High and Low satisfaction](figures/top_predictive_terms.png)

## Data

Reviews and drama metadata come from the public Kaggle dataset
[Korean Drama 2015–23 with Actor and Review (MyDramaList)](https://www.kaggle.com/datasets/chanoncharuchinda/korean-drama-2015-23-actor-and-reviewmydramalist) (Charuchinda, 2023).
The data is **not** included in this repo. Download `reviews.csv` and `korean_drama.csv` and put them in `data/raw/`.

## Pipeline

The notebooks run in order, and each one reads the previous one's output from `data/processed/`.

| Notebook | What it does |
|---|---|
| `01_Data_Inspection` | Loads the raw CSVs, checks quality, merges reviews with drama metadata (100% match on title) |
| `02_Exploratory_Data_Analysis` | Score distributions, correlations, regression of overall score on component scores (story has the strongest association) |
| `03_Text_Preprocessing` | Builds `clean_text` (for sentiment and TF-IDF) and `topic_text` (stopwords removed, lemmatised, negations kept); creates High (≥ 8) / Low (≤ 6) satisfaction labels |
| `04_Sentiment_Analysis` | VADER scoring, sentiment vs rating |
| `05_Topic_Modelling` | Count matrix + LDA, topic naming from keywords and representative reviews, rating and sentiment by topic |
| `06_Text_Classification` | Stratified 80/20 split, TF-IDF, Logistic Regression vs dummy baseline, confusion matrix, top coefficients |

## How to run

```bash
git clone https://github.com/byunjuwon/kdrama-review-nlp.git
cd kdrama-review-nlp
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
mkdir -p data/raw          # then add the two Kaggle CSVs here
jupyter notebook notebooks/
```

Run the notebooks in order (01 → 06). The required NLTK resources download automatically. All random seeds are fixed (`random_state=42`), and the full pipeline takes under 10 minutes on a laptop CPU.

## Limitations

- VADER scored lowercased, punctuation-stripped text, so capitals and exclamation marks didn't count towards intensity.
- Many titles have exactly 12 reviews, which suggests a per-title collection cap in the source data.
- Medium ratings (6.5–7.5) were excluded, so the classifier wasn't tested on borderline reviews.
- Some reviews are in Portuguese or French. They show up among the most representative reviews for two LDA topics, so language filtering would sharpen the topics.

## Next steps

- Compare a fine-tuned transformer (e.g. DistilBERT) against the TF-IDF baseline.
- Run sentiment on the original text to keep VADER's intensity cues.
- Add the Medium class to make the task three-way.

## Tech

Python · pandas · NLTK (VADER, WordNet) · scikit-learn (TF-IDF, LDA, Logistic Regression) · Matplotlib · Seaborn · Jupyter
