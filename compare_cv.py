from triage_engine import get_default_dataset, clean_text, DEFAULT_STOPWORDS
from sklearn.model_selection import cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

df = get_default_dataset()
X = df['text'].apply(clean_text).values
y_cat = df['category'].values
y_prio = df['priority'].values

configs = [
    ("Unigrams, custom stop, C=1.0", TfidfVectorizer(lowercase=True, stop_words=list(DEFAULT_STOPWORDS), ngram_range=(1, 1)), 1.0),
    ("Bigrams, custom stop, C=1.0", TfidfVectorizer(lowercase=True, stop_words=list(DEFAULT_STOPWORDS), ngram_range=(1, 2)), 1.0),
    ("Unigrams, english stop, C=1.0", TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 1)), 1.0),
    ("Bigrams, english stop, C=1.0", TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2)), 1.0),
    ("Unigrams, custom stop, C=0.5", TfidfVectorizer(lowercase=True, stop_words=list(DEFAULT_STOPWORDS), ngram_range=(1, 1)), 0.5),
    ("Unigrams, english stop, C=0.5", TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 1)), 0.5),
]

for name, vec, C in configs:
    clf = LogisticRegression(C=C, class_weight='balanced', solver='lbfgs', random_state=42)
    pipeline = Pipeline([('vec', vec), ('clf', clf)])
    scores_cat = cross_val_score(pipeline, X, y_cat, cv=5, scoring='accuracy')
    scores_prio = cross_val_score(pipeline, X, y_prio, cv=5, scoring='accuracy')
    print(f"{name}:")
    print(f"  Category CV Accuracy: {scores_cat.mean():.4f} (+/- {scores_cat.std():.4f})")
    print(f"  Priority CV Accuracy: {scores_prio.mean():.4f} (+/- {scores_prio.std():.4f})")
