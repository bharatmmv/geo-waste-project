from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib
import numpy as np

X = np.random.rand(10, 10)
y = np.random.randint(0, 2, 10)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression())
])

pipeline.fit(X, y)

joblib.dump({
    "pipeline": pipeline,
    "class_names": ["non_plastic", "plastic"]
}, "model.pkl")

print("Model created")