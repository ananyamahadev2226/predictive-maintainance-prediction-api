from pathlib import Path
import pandas as pd
import joblib
import mlflow
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]

# Decision threshold: an engine is flagged as "needs maintenance" when its fault probability is at least this value.
# Keep this the same as CLASSIFICATION_THRESHOLD in the notebook and in the Streamlit app.
CLASSIFICATION_THRESHOLD = 0.55

# 1. Load the train and test splits passed on by the previous job
Xtrain = pd.read_csv(ROOT / "Xtrain.csv")
Xtest = pd.read_csv(ROOT / "Xtest.csv")
ytrain = pd.read_csv(ROOT / "ytrain.csv").squeeze("columns")
ytest = pd.read_csv(ROOT / "ytest.csv").squeeze("columns")

# 2. Model pipeline: rescale the six sensors, then Gradient Boosting (no class weights)
features = ["Engine rpm", "Lub oil pressure", "Fuel pressure", "Coolant pressure", "lub oil temp", "Coolant temp"]
preprocessor = make_column_transformer((StandardScaler(), features), remainder="passthrough")
model = make_pipeline(preprocessor, GradientBoostingClassifier(random_state=42))

# 3. Hyperparameter grid (same as in development)
param_grid = {
    "gradientboostingclassifier__n_estimators": [50, 100, 150],
    "gradientboostingclassifier__max_depth": [3, 4, 5],
    "gradientboostingclassifier__learning_rate": [0.05, 0.1, 0.2]
}

# 4. Tune the model and log everything to MLflow
mlflow.set_experiment("Predictive_Maintainance")
with mlflow.start_run(run_name="Gradient_Boosting_Production_Run"):
    grid = GridSearchCV(model, param_grid, cv=5, scoring="f1", n_jobs=-1)
    grid.fit(Xtrain, ytrain)

    # Log every tuned parameter combination with its cross-validated F1
    for i, (params, score) in enumerate(zip(grid.cv_results_["params"], grid.cv_results_["mean_test_score"])):
        with mlflow.start_run(nested=True, run_name=f"trial_{i}"):
            mlflow.log_params({k.split("__")[-1]: v for k, v in params.items()})
            mlflow.log_metric("cv_f1", score)

    # Log the best settings and the decision threshold
    best_model = grid.best_estimator_
    mlflow.log_params({f"best_{k.split('__')[-1]}": v for k, v in grid.best_params_.items()})
    mlflow.log_param("classification_threshold", CLASSIFICATION_THRESHOLD)

    # Evaluate on the test set at the decision threshold
    pred = (best_model.predict_proba(Xtest)[:, 1] >= CLASSIFICATION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(ytest, pred).ravel()
    mlflow.log_metrics({
        "test_accuracy": accuracy_score(ytest, pred),
        "test_precision": precision_score(ytest, pred),
        "test_recall": recall_score(ytest, pred),
        "test_f1": f1_score(ytest, pred),
        "test_true_negatives": float(tn),
        "test_false_positives": float(fp),
        "test_false_negatives": float(fn),
        "test_true_positives": float(tp)
    })
    print("Best parameters:", grid.best_params_)
    print(f"Test set at threshold {CLASSIFICATION_THRESHOLD}: TN={tn} FP={fp} FN={fn} TP={tp}")

# 5. Save the best model (the whole pipeline, so the scaler stays with it) for the Streamlit app
deploy_path = ROOT / "predictive_maintainance" / "deployment" / "best_production_model.joblib"
deploy_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(best_model, deploy_path)
print(f"[SUCCESS] Saved production model to: {deploy_path}")
