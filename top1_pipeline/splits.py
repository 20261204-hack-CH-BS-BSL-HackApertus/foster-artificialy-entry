"""Zero-leakage vendor-grouped 5-fold splits (dev=240, val=80, lockbox=80 + 5-fold OOF)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from top1_pipeline.checksums import clean_iban, normalize_swiss_uid
from top1_pipeline.veto_engine import ElsinoreReadOnlyStore, _norm_company_key


def resolve_vendor_group_id(extraction_json: str, doc_id: str, store: ElsinoreReadOnlyStore) -> str:
    """Assign each training document to a canonical vendor group so no vendor spans folds."""
    try:
        ext = json.loads(extraction_json) if isinstance(extraction_json, str) else dict(extraction_json)
    except Exception:
        return f"singleton:{doc_id}"
    issuer = ext.get("issuer") or {}
    payment = ext.get("payment") or {}
    uid = issuer.get("uid")
    name = issuer.get("name")
    iban = payment.get("iban") or ext.get("iban")
    matches = store.match_vendor(uid, iban, name)
    if matches:
        return f"vk:{matches[0]['vendor_key']}"
    cu = normalize_swiss_uid(uid, allow_ocr_zero_repair=True)
    if cu:
        return f"uid:{cu}"
    ci = clean_iban(iban)
    if ci:
        return f"iban:{ci}"
    nk = _norm_company_key(name)
    if nk:
        return f"name:{nk}"
    return f"singleton:{doc_id}"


def build_vendor_grouped_folds(
    train_df: pd.DataFrame,
    store: ElsinoreReadOnlyStore,
    n_splits: int = 5,
    seed: int = 2026,
) -> pd.DataFrame:
    """Return copy of train_df with vendor_group, fold (0..4), and split_role columns.

    Fold assignment:
      - fold == 0 -> 'lockbox' (~80 docs, untouched until final verification)
      - fold == 1 -> 'val' (~80 docs, early stopping & threshold check)
      - fold in {2, 3, 4} -> 'dev' (~240 docs, primary SFT split)
    """
    df = train_df.copy().reset_index(drop=True)
    groups = [
        resolve_vendor_group_id(str(row["extraction"]), str(row["id"]), store)
        for _, row in df.iterrows()
    ]
    labels = [1 if str(row["disposition"]).strip() == "pay" else 0 for _, row in df.iterrows()]
    df["vendor_group"] = groups
    df["y_pay"] = labels

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_col = [-1] * len(df)
    for fold_idx, (_tr_idx, va_idx) in enumerate(sgkf.split(df, df["y_pay"], df["vendor_group"])):
        for i in va_idx:
            fold_col[int(i)] = fold_idx
    df["fold"] = fold_col
    df["split_role"] = df["fold"].map(
        lambda f: "lockbox" if f == 0 else ("val" if f == 1 else "dev")
    )

    # Assert strict zero vendor-group overlap across all 5 folds
    for f_a in range(n_splits):
        g_a = set(df.loc[df["fold"] == f_a, "vendor_group"])
        for f_b in range(f_a + 1, n_splits):
            g_b = set(df.loc[df["fold"] == f_b, "vendor_group"])
            if g_a & g_b:
                raise AssertionError(f"Vendor leakage detected between fold {f_a} and fold {f_b}!")
    return df
