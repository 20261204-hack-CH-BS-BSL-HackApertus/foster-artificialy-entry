"""Public competition protocol identifiers and runtime authentication."""

import os


COMPETITION = "hackapertus-artificialy"
TEAM = "Foster"
REVISION = "1519de0ae7f3d114879291810a58259966f64c99"
RPC = "https://api.kaggle.com/v1/competitions.CompetitionApiService/"
STORAGE_HOST = "storage.googleapis.com"
GOOGLE_JSON_HOST = "www.googleapis.com"


class SubmissionError(ValueError):
    """A locally authored message that is safe to display to the operator."""


def credential():
    value = os.environ.get("KAGGLE_API_TOKEN", "")
    if not value or any(char.isspace() for char in value):
        raise SubmissionError("Supply KAGGLE_API_TOKEN through the execution environment.")
    return value
