"""Centralized configuration and domain constants for top1_pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import os
from pathlib import Path

from utils.constants import Country, Currency

MODEL_ID = "swiss-ai/Apertus-v1.5-8B"
MODEL_REVISION = "1519de0ae7f3d114879291810a58259966f64c99"
TEXT_ONLY_MODEL_ID = "andreasmartin/apertus-v1.5-8b-text"
MANIFEST_SHA256 = "267c7c5bc55ea0b30c6f2148bf0a8c172143524ee112d8cec6fa9ebbb59705e4"
SCHEMA_SHA256 = "956e6fa964ebe33f48d0e9ecab225b73a6fa96e5fa276c649f02ddb7e2f7c06f"

APERTUS_EOS_TOKEN_IDS: tuple[int, ...] = (2, 68, 72)
EXPECTED_TEST_ROW_COUNT = 200
EXPECTED_TRAIN_ROW_COUNT = 400
MAX_PYTHON_FILE_LINES = 300

BUYER_UID = "CHE-030.006.295"
BUYER_UID_DIGITS = "030006295"
BUYER_NAME_TOKENS: frozenset[str] = frozenset(
    {"elsinore", "elsinore research", "elsinore research ag", "elsinore ag", "elsinore sa"}
)
BUYER_POSTAL_CODE = "8005"

VALID_COUNTRIES: frozenset[str] = frozenset(c.value for c in Country)
VALID_CURRENCIES: frozenset[str] = frozenset(c.value for c in Currency)

STATUTORY_SWISS_VAT_RATES: frozenset[Decimal] = frozenset({
    Decimal("0.0"),
    Decimal("2.5"),
    Decimal("2.6"),
    Decimal("3.7"),
    Decimal("3.8"),
    Decimal("7.7"),
    Decimal("8.0"),
    Decimal("8.1"),
})

IBAN_COUNTRY_LENGTHS: dict[str, int] = {
    "AD": 24, "AT": 20, "BE": 16, "CH": 21, "CY": 28, "CZ": 24,
    "DE": 22, "DK": 18, "EE": 20, "ES": 24, "FI": 18, "FR": 27,
    "GB": 22, "GI": 23, "GR": 27, "HR": 21, "HU": 28, "IE": 22,
    "IS": 26, "IT": 27, "LI": 21, "LT": 20, "LU": 20, "LV": 21,
    "MC": 27, "MT": 31, "NL": 18, "NO": 15, "PL": 28, "PT": 25,
    "RO": 24, "SE": 24, "SI": 19, "SK": 24, "SM": 27,
}

COUNTRY_SYNONYMS: dict[str, str] = {
    "ch": "CH", "che": "CH", "schweiz": "CH", "suisse": "CH", "svizzera": "CH",
    "switzerland": "CH", "svizra": "CH", "confederatio helvetica": "CH",
    "li": "LI", "lie": "LI", "liechtenstein": "LI", "furstentum liechtenstein": "LI",
    "de": "DE", "deu": "DE", "deutschland": "DE", "germany": "DE", "allemagne": "DE", "germania": "DE",
    "at": "AT", "aut": "AT", "osterreich": "AT", "oesterreich": "AT", "austria": "AT", "autriche": "AT",
    "fr": "FR", "fra": "FR", "france": "FR", "frankreich": "FR", "francia": "FR",
    "mc": "MC", "mco": "MC", "monaco": "MC",
    "be": "BE", "bel": "BE", "belgien": "BE", "belgique": "BE", "belgio": "BE", "belgium": "BE",
    "lu": "LU", "lux": "LU", "luxemburg": "LU", "luxembourg": "LU", "lussemburgo": "LU",
    "nl": "NL", "nld": "NL", "niederlande": "NL", "pays-bas": "NL", "netherlands": "NL", "olanda": "NL",
    "it": "IT", "ita": "IT", "italien": "IT", "italie": "IT", "italia": "IT", "italy": "IT",
    "sm": "SM", "smr": "SM", "san marino": "SM",
    "ie": "IE", "irl": "IE", "irland": "IE", "irlande": "IE", "ireland": "IE", "irlanda": "IE",
    "es": "ES", "esp": "ES", "spanien": "ES", "espagne": "ES", "spain": "ES", "espana": "ES", "spagna": "ES",
    "pt": "PT", "prt": "PT", "portugal": "PT", "portogallo": "PT",
    "fi": "FI", "fin": "FI", "finnland": "FI", "finlande": "FI", "finland": "FI", "finlandia": "FI",
    "mt": "MT", "mlt": "MT", "malta": "MT", "malte": "MT",
    "gr": "GR", "grc": "GR", "griechenland": "GR", "grece": "GR", "greece": "GR", "grecia": "GR",
}


@dataclass(frozen=True)
class Top1Config:
    """Environment-driven runtime settings without hardcoded URLs or secrets."""

    dataset_dir: Path
    work_dir: Path
    model_dir: Path
    reader_adapter_dir: Path | None = None
    auditor_adapter_dir: Path | None = None
    decision_head_path: Path | None = None
    calibration_path: Path | None = None
    render_dpi: int = 300
    ocr_workers: int = 16
    batch_size: int = 8
    max_context_tokens: int = 4096
    max_extract_new_tokens: int = 640
    max_audit_new_tokens: int = 192
    default_pay_threshold: float = 0.50
    keera_base_url: str | None = None
    keera_api_key: str | None = None
    keera_primary_model: str = "apertus-v1-5-8b"
    keera_tiebreaker_model: str = "apertus-v1-5-70b"

    @classmethod
    def from_env(cls, dataset_dir: Path, work_dir: Path, model_dir: Path) -> Top1Config:
        workers = int(os.environ.get("FOSTER_OCR_WORKERS", str(min(24, os.cpu_count() or 8))))
        base_url = (
            os.environ.get("KEERA_BASE_URL", "").strip()
            or os.environ.get("APERTUS_API_BASE_URL", "").strip()
            or None
        )
        api_key = (
            os.environ.get("KEERA_API_KEY", "").strip()
            or os.environ.get("APERTUS_API_KEY", "").strip()
            or None
        )
        m8b = os.environ.get("KEERA_MODEL_8B", "").strip() or os.environ.get(
            "APERTUS_PRIMARY_MODEL", "apertus-v1-5-8b"
        )
        m70b = os.environ.get("KEERA_MODEL_70B", "").strip() or os.environ.get(
            "APERTUS_TIEBREAKER_MODEL", "apertus-v1-5-70b"
        )
        return cls(
            dataset_dir=dataset_dir.resolve(),
            work_dir=work_dir.resolve(),
            model_dir=model_dir.resolve(),
            render_dpi=int(os.environ.get("FOSTER_RENDER_DPI", "300")),
            ocr_workers=max(1, workers),
            batch_size=int(os.environ.get("FOSTER_BATCH_SIZE", "8")),
            keera_base_url=base_url,
            keera_api_key=api_key,
            keera_primary_model=m8b,
            keera_tiebreaker_model=m70b,
        )
