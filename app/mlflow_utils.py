import mlflow
import os
from datetime import datetime

# Configure MLflow tracking URI (local storage for now)
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


def log_qa_run(input_type: str, question: str, context: str, answer: str):
    """
    Log each QA request as an MLflow experiment.
    """
    mlflow.set_experiment("sight-sound-agent")

    with mlflow.start_run(run_name=f"{input_type}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"):
        # Log metadata
        mlflow.log_param("input_type", input_type)  # audio or image
        mlflow.log_param("question", question)

        # Log results
        mlflow.log_text(context, "context.txt")
        mlflow.log_text(answer, "answer.txt")

        # Optionally log metrics (like token count, latency if you measure)
        mlflow.log_metric("context_length", len(context))
        mlflow.log_metric("answer_length", len(answer))
