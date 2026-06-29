import os
import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support

# List of common stopwords to avoid download dependencies
DEFAULT_STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd",
    'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers',
    'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
    'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
    'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
    'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
    'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should',
    "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't",
    'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't",
    'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't",
    'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"
}

def clean_text(text):
    """Basic text cleaning: lowercase, remove punctuation, strip whitespaces."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^\w\s\-\']', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_default_dataset():
    """Generates a high-quality default dataset of support tickets."""
    data = [
        # --- Technical Issue (High) ---
        {"text": "The server is down and our entire team cannot access the database. Major emergency!", "category": "Technical Issue", "priority": "High"},
        {"text": "The android mobile application crashes immediately on launch. It displays a black screen and exits.", "category": "Technical Issue", "priority": "High"},
        {"text": "CRITICAL: Database queries are timing out and returning 504 gateway errors. Production is blocked.", "category": "Technical Issue", "priority": "High"},
        {"text": "API endpoint /v1/checkout is returning 500 server errors for all incoming transactions.", "category": "Technical Issue", "priority": "High"},
        {"text": "Our payment gateway integration is throwing SSL errors, blocking all client checkouts.", "category": "Technical Issue", "priority": "High"},
        {"text": "All services are offline. Customers cannot log in or make purchases. Please fix immediately.", "category": "Technical Issue", "priority": "High"},
        {"text": "The web interface freezes and becomes completely unresponsive when loading the analytics dashboard.", "category": "Technical Issue", "priority": "High"},
        {"text": "Data loss detected. Recent user records are disappearing from the synchronization pipeline.", "category": "Technical Issue", "priority": "High"},
        {"text": "Webhook notifications are failing to trigger, causing our backend systems to fall out of sync.", "category": "Technical Issue", "priority": "High"},
        {"text": "Memory leak in the worker process is causing container restarts every ten minutes.", "category": "Technical Issue", "priority": "High"},
        
        # --- Technical Issue (Medium) ---
        {"text": "The export button is not working on the reports page. It throws an error on chrome.", "category": "Technical Issue", "priority": "Medium"},
        {"text": "Image upload fails when the file name contains spaces or special characters.", "category": "Technical Issue", "priority": "Medium"},
        {"text": "The dark mode toggle is styling the side menu incorrectly, making text unreadable.", "category": "Technical Issue", "priority": "Medium"},
        {"text": "Search results are sorting by date incorrectly. Old items are appearing at the top.", "category": "Technical Issue", "priority": "Medium"},
        {"text": "The font on the dashboard is rendering blurry on Safari browsers on MacOS.", "category": "Technical Issue", "priority": "Medium"},
        {"text": "Email notification templates are displaying template placeholders like {{user.name}} instead of actual values.", "category": "Technical Issue", "priority": "Medium"},
        {"text": "Calendar widget does not display timezone conversions correctly for eastern time zone users.", "category": "Technical Issue", "priority": "Medium"},
        {"text": "Page layout is broken on mobile viewports. Content overflows horizontally.", "category": "Technical Issue", "priority": "Medium"},
        {"text": "Filters on the user table are cleared automatically when navigating between pages.", "category": "Technical Issue", "priority": "Medium"},
        {"text": "Double scrollbars appear on the settings modal when viewing from a desktop screensize.", "category": "Technical Issue", "priority": "Medium"},

        # --- Technical Issue (Low) ---
        {"text": "Minor typo on the landing page in the second paragraph: 'recieve' should be 'receive'.", "category": "Technical Issue", "priority": "Low"},
        {"text": "The logo in the footer is slightly misaligned. It is shifted 5 pixels to the left.", "category": "Technical Issue", "priority": "Low"},
        {"text": "Favicon is missing from the admin dashboard page. Shows default browser icon.", "category": "Technical Issue", "priority": "Low"},
        {"text": "Tooltip on the info button is pointing in the wrong direction (should be top instead of bottom).", "category": "Technical Issue", "priority": "Low"},
        {"text": "Page transition animation is slightly laggy on older devices. Maybe optimize CSS transforms?", "category": "Technical Issue", "priority": "Low"},

        # --- Billing (High) ---
        {"text": "I was double charged $299 on my credit card this morning. Please reverse the duplicate payment immediately.", "category": "Billing", "priority": "High"},
        {"text": "My subscription was cancelled unexpectedly even though my payment method is valid. Restore access immediately.", "category": "Billing", "priority": "High"},
        {"text": "Fraud alert: I see unauthorized transactions from your company on my bank statement. Investigate.", "category": "Billing", "priority": "High"},
        {"text": "Payment failed but the bank has deducted the money. My account still says unpaid. Urgently resolve.", "category": "Billing", "priority": "High"},
        {"text": "We cannot upgrade our team tier because the payment page crashes. We need these features today.", "category": "Billing", "priority": "High"},

        # --- Billing (Medium) ---
        {"text": "Can you please refund our charge from last week? We forgot to cancel the trial subscription.", "category": "Billing", "priority": "Medium"},
        {"text": "I need to update my credit card info for billing but I cannot find the payment settings page.", "category": "Billing", "priority": "Medium"},
        {"text": "Please send us our invoices and tax receipts for the entire calendar year of 2025.", "category": "Billing", "priority": "Medium"},
        {"text": "My coupon code is not applying the 20% discount on checkout. It says code is invalid.", "category": "Billing", "priority": "Medium"},
        {"text": "Why did my monthly bill increase from $15 to $25? I was not notified of any price hike.", "category": "Billing", "priority": "Medium"},
        {"text": "We need to switch our billing details from credit card to ACH bank transfers.", "category": "Billing", "priority": "Medium"},
        {"text": "How do I apply a tax exemption certificate to our corporate account for future billing cycles?", "category": "Billing", "priority": "Medium"},
        {"text": "Can we change our billing cycle from monthly to annual to avail the discount?", "category": "Billing", "priority": "Medium"},
        {"text": "I see a pending charge that looks incorrect. Can you verify the details of my pending invoice?", "category": "Billing", "priority": "Medium"},
        {"text": "We were charged full price even though we downgraded to the free tier last week.", "category": "Billing", "priority": "Medium"},

        # --- Billing (Low) ---
        {"text": "Could you provide details about the payment methods you accept? Do you accept Apple Pay?", "category": "Billing", "priority": "Low"},
        {"text": "Requesting a demo of the enterprise billing dashboard and invoicing features.", "category": "Billing", "priority": "Low"},
        {"text": "Are there any volume discounts if we add more than 50 members to our subscription plan?", "category": "Billing", "priority": "Low"},
        {"text": "I wanted to know if you offer non-profit or student pricing for your services.", "category": "Billing", "priority": "Low"},
        {"text": "Is it possible to split the invoice billing across two different cost centers?", "category": "Billing", "priority": "Low"},

        # --- Account Access (High) ---
        {"text": "Urgently need access! I am locked out of my developer account due to 2FA device loss.", "category": "Account Access", "priority": "High"},
        {"text": "My account has been hacked. The password and recovery email were changed without my consent. Help!", "category": "Account Access", "priority": "High"},
        {"text": "I am not receiving the one-time verification password (OTP) to my registered mobile phone number.", "category": "Account Access", "priority": "High"},
        {"text": "Our admin user was deactivated by mistake, and now we cannot manage team permissions.", "category": "Account Access", "priority": "High"},
        {"text": "Locked out of my vault. The master recovery key is returning authentication error.", "category": "Account Access", "priority": "High"},
        {"text": "We have a security breach. Please temporarily lock our entire team workspace access immediately.", "category": "Account Access", "priority": "High"},

        # --- Account Access (Medium) ---
        {"text": "I forgot my account password and the password reset link email is not arriving in my inbox.", "category": "Account Access", "priority": "Medium"},
        {"text": "How can I change the primary email address associated with my profile? The old one is deactivated.", "category": "Account Access", "priority": "Medium"},
        {"text": "I need to reset the multi-factor authentication (MFA) settings for my account to pair a new authenticator.", "category": "Account Access", "priority": "Medium"},
        {"text": "My login session expires too quickly. I have to log back in every hour. How can I extend this?", "category": "Account Access", "priority": "Medium"},
        {"text": "Our team needs to configure Single Sign-On (SSO) login using Okta. Please enable the feature.", "category": "Account Access", "priority": "Medium"},
        {"text": "The system says my account is suspended due to inactivity, but I was active yesterday. Please reactivate.", "category": "Account Access", "priority": "Medium"},
        {"text": "We need to transfer ownership of the team account from our former manager to the new director.", "category": "Account Access", "priority": "Medium"},
        {"text": "I cannot login using the Google sign-in button. It displays an OAuth redirect error.", "category": "Account Access", "priority": "Medium"},
        {"text": "I want to delete my account and purge all my personal data. Please provide the account closure procedure.", "category": "Account Access", "priority": "Medium"},
        {"text": "Can we restrict team logins to specific IP addresses for security?", "category": "Account Access", "priority": "Medium"},

        # --- Account Access (Low) ---
        {"text": "Where can I view the login history and active device sessions for my account?", "category": "Account Access", "priority": "Low"},
        {"text": "Can I have multiple email aliases linked to a single user account for notifications?", "category": "Account Access", "priority": "Low"},
        {"text": "I want to change my profile username. Can you tell me if this is allowed?", "category": "Account Access", "priority": "Low"},
        {"text": "Does your application support hardware security keys (like YubiKey) for account logins?", "category": "Account Access", "priority": "Low"},
        {"text": "What is your account password strength policy? Is there a minimum character limit?", "category": "Account Access", "priority": "Low"},

        # --- General Query (High) ---
        {"text": "We need a custom enterprise SLA contract signed by your legal team by end of day or we cancel.", "category": "General Query", "priority": "High"},
        {"text": "Is your service GDPR and HIPAA compliant? We need documentation urgently for an audit.", "category": "General Query", "priority": "High"},
        {"text": "We are planning a massive product launch tomorrow and need to know the API rate limits immediately.", "category": "General Query", "priority": "High"},

        # --- General Query (Medium) ---
        {"text": "Do you have a public API developer documentation available? I cannot find the link.", "category": "General Query", "priority": "Medium"},
        {"text": "Is there a desktop app version of your tool or is it web-based only?", "category": "General Query", "priority": "Medium"},
        {"text": "What are your customer support working hours during holidays and weekends?", "category": "General Query", "priority": "Medium"},
        {"text": "We need to schedule a product demo with your sales team for our executive board.", "category": "General Query", "priority": "Medium"},
        {"text": "Can we integrate your platform with Slack or Microsoft Teams for notifications?", "category": "General Query", "priority": "Medium"},
        {"text": "Where is your server data hosted? Is it in the US, Europe, or Asia-Pacific region?", "category": "General Query", "priority": "Medium"},
        {"text": "Do you offer custom onboarding and training sessions for large enterprise teams?", "category": "General Query", "priority": "Medium"},
        {"text": "I want to check your privacy policy regarding data sharing with third-party LLMs.", "category": "General Query", "priority": "Medium"},
        {"text": "Are there plans to release a dark mode desktop application soon?", "category": "General Query", "priority": "Medium"},
        {"text": "Is your system compliant with SOC 2 Type II certifications?", "category": "General Query", "priority": "Medium"},

        # --- General Query (Low) ---
        {"text": "It would be great to have a feature where we can export charts directly as PNG/PDF.", "category": "General Query", "priority": "Low"},
        {"text": "Just wanted to say that your tool has saved our team hours of work. Keep up the good work!", "category": "General Query", "priority": "Low"},
        {"text": "Is there a community forum or Discord server where users can share tips?", "category": "General Query", "priority": "Low"},
        {"text": "Where can I read your product roadmap for the upcoming quarters of 2026?", "category": "General Query", "priority": "Low"},
        {"text": "Do you have a referral program or affiliate program for recommending clients?", "category": "General Query", "priority": "Low"},
        {"text": "Could you add support for markdown rendering in the ticket comments section?", "category": "General Query", "priority": "Low"},
        {"text": "Just submitting some positive feedback: the new UI updates look clean and fast.", "category": "General Query", "priority": "Low"},
        {"text": "Is there a limit on how many projects we can create on the free tier?", "category": "General Query", "priority": "Low"},
        {"text": "How do I sign up for the beta tester program to try experimental features?", "category": "General Query", "priority": "Low"},
        {"text": "Does the system support voice commands or keyboard shortcuts for navigation?", "category": "General Query", "priority": "Low"}
    ]
    return pd.DataFrame(data)

class TicketClassifier:
    def __init__(self):
        # We use pipelines with TF-IDF Vectorizer and Logistic Regression with balanced class weights
        self.category_pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                lowercase=True,
                stop_words=list(DEFAULT_STOPWORDS),
                ngram_range=(1, 2),
                max_features=2500
            )),
            ('clf', LogisticRegression(
                C=1.0,
                class_weight='balanced',
                solver='lbfgs',
                random_state=42
            ))
        ])

        self.priority_pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                lowercase=True,
                stop_words=list(DEFAULT_STOPWORDS),
                ngram_range=(1, 2),
                max_features=2500
            )),
            ('clf', LogisticRegression(
                C=1.0,
                class_weight='balanced',
                solver='lbfgs',
                random_state=42
            ))
        ])

        self.is_trained = False
        self.metrics = {}
        self.categories_list = []
        self.priorities_list = []

    def train(self, df):
        """Trains both pipelines on the provided DataFrame."""
        if len(df) < 5:
            return False, "Insufficient data to train models (need at least 5 tickets)"

        X = df['text'].apply(clean_text).values
        y_cat = df['category'].values
        y_prio = df['priority'].values

        self.categories_list = list(sorted(np.unique(y_cat)))
        self.priorities_list = list(sorted(np.unique(y_prio)))

        # Retrain pipelines on full available dataset
        self.category_pipeline.fit(X, y_cat)
        self.priority_pipeline.fit(X, y_prio)

        # Split for cross-validation stats if dataset size permits
        if len(df) >= 15:
            X_train, X_test, y_cat_train, y_cat_test, y_prio_train, y_prio_test = train_test_split(
                X, y_cat, y_prio, test_size=0.25, random_state=42, stratify=y_cat
            )
            # Temporary evaluation pipelines
            eval_cat = Pipeline(self.category_pipeline.steps)
            eval_prio = Pipeline(self.priority_pipeline.steps)
            
            eval_cat.fit(X_train, y_cat_train)
            eval_prio.fit(X_train, y_prio_train)

            cat_pred = eval_cat.predict(X_test)
            prio_pred = eval_prio.predict(X_test)

            cat_acc = accuracy_score(y_cat_test, cat_pred)
            prio_acc = accuracy_score(y_prio_test, prio_pred)

            # Precision/Recall/F1
            cat_p, cat_r, cat_f1, _ = precision_recall_fscore_support(y_cat_test, cat_pred, average='weighted', zero_division=0)
            prio_p, prio_r, prio_f1, _ = precision_recall_fscore_support(y_prio_test, prio_pred, average='weighted', zero_division=0)

            # Confusion matrices
            cat_cm = confusion_matrix(y_cat_test, cat_pred, labels=self.categories_list).tolist()
            prio_cm = confusion_matrix(y_prio_test, prio_pred, labels=self.priorities_list).tolist()
        else:
            # Fallback evaluation on self
            cat_pred = self.category_pipeline.predict(X)
            prio_pred = self.priority_pipeline.predict(X)
            cat_acc = accuracy_score(y_cat, cat_pred)
            prio_acc = accuracy_score(y_prio, prio_pred)
            cat_p, cat_r, cat_f1, _ = precision_recall_fscore_support(y_cat, cat_pred, average='weighted', zero_division=0)
            prio_p, prio_r, prio_f1, _ = precision_recall_fscore_support(y_prio, prio_pred, average='weighted', zero_division=0)
            cat_cm = confusion_matrix(y_cat, cat_pred, labels=self.categories_list).tolist()
            prio_cm = confusion_matrix(y_prio, prio_pred, labels=self.priorities_list).tolist()

        self.is_trained = True

        # Store model statistics
        self.metrics = {
            "category": {
                "accuracy": float(cat_acc),
                "precision": float(cat_p),
                "recall": float(cat_r),
                "f1_score": float(cat_f1),
                "labels": self.categories_list,
                "confusion_matrix": cat_cm
            },
            "priority": {
                "accuracy": float(prio_acc),
                "precision": float(prio_p),
                "recall": float(prio_r),
                "f1_score": float(prio_f1),
                "labels": self.priorities_list,
                "confusion_matrix": prio_cm
            },
            "training_samples": len(df)
        }

        # Calculate top words (features) indicating each category/priority
        self.metrics["category"]["top_features"] = self._get_top_features(self.category_pipeline, self.categories_list)
        self.metrics["priority"]["top_features"] = self._get_top_features(self.priority_pipeline, self.priorities_list)

        return True, "Models trained successfully"

    def _get_top_features(self, pipeline, classes, num_words=10):
        """Extracts top words associated with each class based on Logistic Regression coefficients."""
        vectorizer = pipeline.named_steps['tfidf']
        classifier = pipeline.named_steps['clf']
        feature_names = np.array(vectorizer.get_feature_names_out())
        
        top_features = {}
        
        # LogisticRegression coef_ shape depends on binary vs multiclass
        coef = classifier.coef_
        
        if len(classes) == 2:
            # Binary classification: coef is 1D or 2D (1 row)
            class_coefs = [(-coef[0], classes[0]), (coef[0], classes[1])]
            for c_coef, label in class_coefs:
                top_indices = np.argsort(c_coef)[::-1][:num_words]
                top_features[label] = [
                    {"word": str(feature_names[i]), "weight": float(c_coef[i])}
                    for i in top_indices if c_coef[i] > 0
                ]
        else:
            # Multiclass: coef shape (n_classes, n_features)
            for idx, label in enumerate(classes):
                c_coef = coef[idx]
                top_indices = np.argsort(c_coef)[::-1][:num_words]
                top_features[label] = [
                    {"word": str(feature_names[i]), "weight": float(c_coef[i])}
                    for i in top_indices if c_coef[i] > 0
                ]
                
        return top_features

    def predict(self, text):
        """Predicts category and priority and calculates token contribution highlights."""
        if not self.is_trained:
            raise ValueError("Models must be trained before predicting")

        cleaned = clean_text(text)
        if not cleaned:
            return {
                "category": "General Query", "category_prob": 1.0, "category_all_probs": {},
                "priority": "Low", "priority_prob": 1.0, "priority_all_probs": {},
                "tokens": []
            }

        # Vectorize text
        cat_vec = self.category_pipeline.named_steps['tfidf']
        cat_clf = self.category_pipeline.named_steps['clf']
        prio_vec = self.priority_pipeline.named_steps['tfidf']
        prio_clf = self.priority_pipeline.named_steps['clf']

        # Get predictions
        cat_pred = str(self.category_pipeline.predict([cleaned])[0])
        prio_pred = str(self.priority_pipeline.predict([cleaned])[0])

        # Get probabilities
        cat_probs = self.category_pipeline.predict_proba([cleaned])[0]
        prio_probs = self.priority_pipeline.predict_proba([cleaned])[0]

        cat_all_probs = {self.categories_list[i]: float(cat_probs[i]) for i in range(len(self.categories_list))}
        prio_all_probs = {self.priorities_list[i]: float(prio_probs[i]) for i in range(len(self.priorities_list))}

        # Token Contribution Calculation
        raw_tokens = text.split()
        explained_tokens = []

        cat_coef = cat_clf.coef_
        cat_feature_names = cat_vec.get_feature_names_out().tolist()
        prio_coef = prio_clf.coef_
        prio_feature_names = prio_vec.get_feature_names_out().tolist()

        # Get current class indices
        cat_idx = self.categories_list.index(cat_pred)
        prio_idx = self.priorities_list.index(prio_pred)

        # Generate local TF-IDF representation
        x_cat_tfidf = cat_vec.transform([cleaned]).toarray()[0]
        x_prio_tfidf = prio_vec.transform([cleaned]).toarray()[0]

        for token in raw_tokens:
            cleaned_token = clean_text(token)
            cat_weight = 0.0
            prio_weight = 0.0

            # Lookup word in vectorizer feature list
            if cleaned_token in cat_feature_names:
                f_idx = cat_feature_names.index(cleaned_token)
                tfidf_val = x_cat_tfidf[f_idx]
                if tfidf_val > 0:
                    if len(self.categories_list) == 2:
                        c_val = cat_coef[0][f_idx]
                        cat_weight = float(tfidf_val * (c_val if cat_idx == 1 else -c_val))
                    else:
                        cat_weight = float(tfidf_val * cat_coef[cat_idx][f_idx])

            if cleaned_token in prio_feature_names:
                f_idx = prio_feature_names.index(cleaned_token)
                tfidf_val = x_prio_tfidf[f_idx]
                if tfidf_val > 0:
                    if len(self.priorities_list) == 2:
                        p_val = prio_coef[0][f_idx]
                        prio_weight = float(tfidf_val * (p_val if prio_idx == 1 else -p_val))
                    else:
                        prio_weight = float(tfidf_val * prio_coef[prio_idx][f_idx])

            explained_tokens.append({
                "word": token,
                "cat_weight": cat_weight,
                "prio_weight": prio_weight,
                "combined_weight": cat_weight + prio_weight
            })

        return {
            "category": cat_pred,
            "category_prob": float(cat_all_probs[cat_pred]),
            "category_all_probs": cat_all_probs,
            "priority": prio_pred,
            "priority_prob": float(prio_all_probs[prio_pred]),
            "priority_all_probs": prio_all_probs,
            "tokens": explained_tokens
        }

if __name__ == "__main__":
    print("Testing ML Engine...")
    df = get_default_dataset()
    classifier = TicketClassifier()
    success, msg = classifier.train(df)
    print(msg)
    if success:
        print("Training successful!")
        print("Categories:", classifier.categories_list)
        print("Priorities:", classifier.priorities_list)
        print("Accuracy (Category):", classifier.metrics["category"]["accuracy"])
        print("Accuracy (Priority):", classifier.metrics["priority"]["accuracy"])

        # Test prediction
        test_text = "Urgent: database crashed and the system is down! Locked out of main application."
        pred = classifier.predict(test_text)
        print("\nTest Triage:")
        print("Text:", test_text)
        print("Category:", pred["category"], f"({pred['category_prob']:.2f})")
        print("Priority:", pred["priority"], f"({pred['priority_prob']:.2f})")
        print("\nWord Contributions:")
        for t in pred["tokens"]:
            if abs(t["combined_weight"]) > 0.01:
                print(f"  {t['word']}: {t['combined_weight']:.4f}")
