from triage_engine import clean_text, get_default_dataset
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

df = get_default_dataset()
X = df['text'].apply(clean_text).values
y_cat = df['category'].values

test_text = "Urgent: database crashed and the system is down! Locked out of main application."
cleaned_test = clean_text(test_text)

# Try unigrams with C=1.0
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 1))),
    ('clf', LogisticRegression(C=1.0, class_weight='balanced', solver='lbfgs', random_state=42))
])

pipeline.fit(X, y_cat)
pred_cat = pipeline.predict([cleaned_test])[0]
probs = pipeline.predict_proba([cleaned_test])[0]

print("Unigrams (1,1), C=1.0:")
print("Predicted Category:", pred_cat)
for cat, prob in zip(pipeline.classes_, probs):
    print(f"  {cat}: {prob:.4f}")

# Try bigrams (1,2) with C=1.0
pipeline_bigram = Pipeline([
    ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2))),
    ('clf', LogisticRegression(C=1.0, class_weight='balanced', solver='lbfgs', random_state=42))
])

pipeline_bigram.fit(X, y_cat)
pred_cat_bi = pipeline_bigram.predict([cleaned_test])[0]
probs_bi = pipeline_bigram.predict_proba([cleaned_test])[0]

print("\nBigrams (1,2), C=1.0:")
print("Predicted Category:", pred_cat_bi)
for cat, prob in zip(pipeline_bigram.classes_, probs_bi):
    print(f"  {cat}: {prob:.4f}")
