from sklearn.ensemble import RandomForestClassifier

def get_model():
    """
    Returns a basic model.
    Can be modified later for tasks.
    """
    model = RandomForestClassifier(
        n_estimators=50,
        random_state=42
    )
    return model