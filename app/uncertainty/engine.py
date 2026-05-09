import numpy as np
from sklearn.pipeline import Pipeline

def compute_uncertainty(pipeline: Pipeline, X_test) -> dict:
    probabilities = pipeline.predict_proba(X_test)
    
    # confidence = average of highest class probability
    confidence = float(np.mean(np.max(probabilities, axis=1)))
    
    # entropy = how uncertain the model is
    entropy = float(np.mean(
        -np.sum(probabilities * np.log(probabilities + 1e-10), axis=1)
    ))
    
    # prediction spread
    predictions = pipeline.predict(X_test)
    unique, counts = np.unique(predictions, return_counts=True)
    spread = dict(zip(unique.tolist(), counts.tolist()))

    return {
        "confidence": round(confidence, 4),
        "entropy": round(entropy, 4),
        "prediction_spread": spread
    }
