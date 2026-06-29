import pandas as pd
import numpy as np
from triage_engine import TicketClassifier, get_default_dataset, clean_text

def test_pipeline():
    print("Executing Pipeline Verification Tests...")
    
    # 1. Dataset generation test
    df = get_default_dataset()
    assert isinstance(df, pd.DataFrame), "Dataset must be a pandas DataFrame"
    assert len(df) > 50, f"Expected a solid amount of training examples, got {len(df)}"
    assert set(df.columns) == {'text', 'category', 'priority'}, "Columns must be precisely: text, category, priority"
    print("[OK] Default dataset loaded successfully with", len(df), "tickets.")

    # 2. Text cleaning test
    raw_text = "Urgent: database crashed! System down; 2FA is locked."
    cleaned = clean_text(raw_text)
    assert cleaned == "urgent database crashed system down 2fa is locked", f"Cleaned text mismatch: {cleaned}"
    print("[OK] Text preprocessor successfully standardized inputs.")

    # 3. Model training test
    classifier = TicketClassifier()
    success, msg = classifier.train(df)
    assert success, f"Model training failed: {msg}"
    assert classifier.is_trained, "Classifier is_trained flag must be True"
    assert len(classifier.categories_list) == 4, "Expected 4 categories"
    assert len(classifier.priorities_list) == 3, "Expected 3 priorities"
    print("[OK] Model pipelines successfully fitted on training records.")

    # 4. Accuracy & metrics check
    cat_metrics = classifier.metrics["category"]
    prio_metrics = classifier.metrics["priority"]
    
    print(f"  Category model CV accuracy: {cat_metrics['accuracy']:.4f}")
    print(f"  Priority model CV accuracy: {prio_metrics['accuracy']:.4f}")
    
    assert cat_metrics["accuracy"] > 0.50, f"Category accuracy too low: {cat_metrics['accuracy']}"
    assert prio_metrics["accuracy"] > 0.35, f"Priority accuracy too low: {prio_metrics['accuracy']}"
    print("[OK] Model metrics are within acceptable thresholds.")

    # 5. Prediction output assertions
    test_queries = [
        ("We are getting a double credit card charge on our bank invoice.", "Billing"),
        ("I forgot my login password and the verification code email won't arrive.", "Account Access"),
        ("The web page freezes and returns a 504 server error on reports tab.", "Technical Issue"),
        ("Is your service GDPR compliant?", "General Query")
    ]
    
    for query, expected_cat in test_queries:
        res = classifier.predict(query)
        assert res["category"] == expected_cat, f"Expected {expected_cat} for query '{query}', got {res['category']}"
        assert abs(sum(res["category_all_probs"].values()) - 1.0) < 0.01, "Category probabilities must sum to 1"
        assert abs(sum(res["priority_all_probs"].values()) - 1.0) < 0.01, "Priority probabilities must sum to 1"
        assert len(res["tokens"]) > 0, "Exploration tokens list must be populated"
        
        # Word contribution check
        weights = [t["combined_weight"] for t in res["tokens"]]
        assert any(w != 0.0 for w in weights), "There should be at least one word that contributes weight"

    print("[OK] All prediction assertions and keyword contribution checks passed successfully.")
    print("==============================================")
    print("ALL TESTS PASSED SUCCESSFULLY!")
    print("==============================================")

if __name__ == "__main__":
    test_pipeline()
