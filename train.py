import sys
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss

mlflow.set_experiment("Iris_Classification")

# Load dataset
data = load_iris()
X = data.data
y = data.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Allow n_estimators to be passed as a command-line arg so we can re-run with a different value
n_estimators = int(sys.argv[1]) if len(sys.argv) > 1 else 100
random_state = 42

# Start MLflow experiment
with mlflow.start_run(run_name=f"rf_n_estimators_{n_estimators}"):
    # Parameters
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("random_state", random_state)
    mlflow.log_param("model_type", "RandomForestClassifier")
    mlflow.log_param("test_size", 0.2)

    # Train model
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    loss = log_loss(y_test, y_prob)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("loss", loss)

    # Save model artifact
    mlflow.sklearn.log_model(model, "random_forest_model")

    print(f"n_estimators={n_estimators} | Accuracy: {accuracy:.4f} | Loss: {loss:.4f}")
    print("Experiment Logged Successfully")
