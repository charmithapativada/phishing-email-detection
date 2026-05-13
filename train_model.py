# -*- coding: utf-8 -*-
"""
train_model.py
--------------
Trains a Scikit-learn phishing email classifier using:
  • TF-IDF on email body text
  • Custom features: URL count, urgency word count, HTML tag presence

Outputs:
  • models/phishing_pipeline.pkl  – the full serialisable pipeline
  • dataset.csv                   – the synthetic training set (if not found)
  • Accuracy score and confusion matrix in the terminal
"""

import os
import re
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

from utils import get_custom_features   # shared with app.py

# ─────────────────────────────────────────────
# 1. Synthetic dataset
# ─────────────────────────────────────────────
PHISHING_SAMPLES = [
    "URGENT: Your account has been suspended. Click here to verify immediately: http://secure-login.com",
    "Win a $1000 Amazon gift card! Claim now at http://win-prizes.net/claim",
    "Dear customer, please update your billing info to avoid service interruption: http://netflix-update.org",
    "Security alert: Someone logged into your account from Russia. Click here: http://secure-alert.io",
    "Official IRS notification: You have an unclaimed tax refund. Apply here: http://gov-refund.com",
    "Congratulations! You've been selected for a job offer. Apply at http://job-offers.biz",
    "Your PayPal account is restricted. Please resolve the issue: http://paypal-fix.com",
    "Final warning: Pay your outstanding balance now to avoid legal action: http://debt-pay.net",
    "Check out this cool video of you! http://social-media.ly/video",
    "You have a new encrypted message. View it here: http://secure-msg.top",
    "Action required: Verify your bank account within 24 hours http://bank-verify.site",
    "Your package is held. Pay the customs fee immediately: http://customs-fee.xyz",
    "Your Apple ID is locked. Unlock it now: http://apple-id-unlock.info",
    "Claim your lottery prize of $500,000 at http://lottery-win.club before it expires!",
    "Suspicious sign-in attempt blocked. Confirm your identity: http://signin-confirm.org",
    "Dear user, your Netflix subscription has been cancelled. Renew at http://netflix-renew.biz",
    "Alert: Unauthorized access detected on your account. Verify now: http://account-verify.io",
    "You've been chosen for a free iPhone giveaway! Claim: http://free-iphone.xyz",
    "Your Facebook account will be disabled unless you verify: http://fb-verify.net",
    "Password change requested. If not you, click here immediately: http://resetpassword.biz",
    "URGENT NOTICE: Your DHL shipment requires action. Visit http://dhl-confirm.net",
    "Deactivation alert: Your email will be suspended. Act now: http://email-suspend.com",
    "Your tax return is ready. Claim your refund: http://tax-refund.xyz",
    "You owe an outstanding balance. Avoid penalty by clicking: http://pay-invoice.net",
    "LIMITED TIME: You qualify for a government relief grant. Apply: http://gov-grant.org",
]

SAFE_SAMPLES = [
    "Hey, are we still meeting for lunch at 1 PM today?",
    "Project update: The first draft of the report is ready for your review.",
    "Monthly newsletter: Check out our latest blog post on AI trends.",
    "Meeting invite: Weekly sync on Friday morning.",
    "Receipt for your recent purchase at Starbucks.",
    "Happy Birthday! Hope you have a fantastic day.",
    "Your flight to New York is confirmed for tomorrow morning.",
    "Thanks for the feedback on the new UI design.",
    "Can you send me the files for the presentation?",
    "Dinner tonight? Let's try that new Italian place.",
    "Hi team, the Q2 financial report has been uploaded to the shared drive.",
    "Just a reminder that the gym is closed this weekend for maintenance.",
    "We're pleased to confirm your appointment on Tuesday at 3pm.",
    "Your order from Amazon has been delivered to your front door.",
    "The team lunch has been moved to Wednesday at noon.",
    "Please review the attached document and share your comments by Friday.",
    "Your subscription has been renewed successfully. Thank you!",
    "Here is the agenda for tomorrow's all-hands meeting.",
    "Great job on the presentation today! The client was very impressed.",
    "I'll be working from home on Thursday and Friday this week.",
    "The library book you requested is now available for pickup.",
    "Your annual performance review is scheduled for next Monday.",
    "Hope you're doing well! Let's catch up soon over coffee.",
    "The IT team will be doing maintenance on the servers this Saturday night.",
    "Congratulations on completing your online course! Your certificate is attached.",
]


def generate_data(csv_path: str = 'dataset.csv') -> pd.DataFrame:
    """Generate a balanced synthetic dataset and save to CSV."""
    data = (
        [(t, 1) for t in PHISHING_SAMPLES] +
        [(t, 0) for t in SAFE_SAMPLES]
    ) * 20   # 20× augmentation → 1000 samples

    df = pd.DataFrame(data, columns=['text', 'label'])
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    df.to_csv(csv_path, index=False)
    print(f"[✓] Dataset saved: {csv_path}  ({len(df)} rows)")
    return df


# ─────────────────────────────────────────────
# 2. Pipeline
# ─────────────────────────────────────────────
def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ('tfidf', TfidfVectorizer(max_features=2000, ngram_range=(1, 2),
                                      stop_words='english'), 'text'),
            ('custom', FunctionTransformer(get_custom_features), 'text'),
        ]
    )
    return Pipeline([
        ('preprocessor', preprocessor),
        ('clf', LogisticRegression(max_iter=1000, C=5.0, solver='lbfgs')),
    ])


# ─────────────────────────────────────────────
# 3. Train & Evaluate
# ─────────────────────────────────────────────
def train():
    csv_path = 'dataset.csv'
    if not os.path.exists(csv_path):
        df = generate_data(csv_path)
    else:
        df = pd.read_csv(csv_path)
        # remap string labels if needed
        if df['label'].dtype == object:
            df['label'] = df['label'].map({'safe': 0, 'phishing': 1})
        print(f"[✓] Dataset loaded: {csv_path}  ({len(df)} rows)")

    X = df[['text']]   # keep as DataFrame for ColumnTransformer
    y = df['label'].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    # ── Metrics ──────────────────────────────
    acc = accuracy_score(y_test, y_pred)
    print("\n" + "═" * 50)
    print("  PHISHING EMAIL CLASSIFIER — RESULTS")
    print("═" * 50)
    print(f"  Accuracy : {acc:.2%}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=['Safe', 'Phishing']))

    cm = confusion_matrix(y_test, y_pred)
    print("  Confusion Matrix:")
    print(f"    {'':12s} Predicted Safe  Predicted Phishing")
    print(f"    {'Actual Safe':12s} {cm[0][0]:<16} {cm[0][1]}")
    print(f"    {'Actual Phish':12s} {cm[1][0]:<16} {cm[1][1]}")
    print("═" * 50)

    # ── Save ─────────────────────────────────
    os.makedirs('models', exist_ok=True)
    joblib.dump(pipeline, 'models/phishing_pipeline.pkl')
    print("\n[✓] Model saved: models/phishing_pipeline.pkl")


if __name__ == '__main__':
    train()
