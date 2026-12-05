"""Submit an audited Foster CSV once, or recover its official Kaggle receipt."""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import re
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib import error, parse, request

from config import COMPETITION, GOOGLE_JSON_HOST, REVISION, RPC, STORAGE_HOST, TEAM, SubmissionError, credential


COLUMNS = ["id", "extraction", "disposition"]
MAX_CSV_BYTES = 10 * 1024**2
RECEIPT_FIELDS = ("ref", "teamName", "status", "publicScore", "privateScore", "fileName",
                  "totalBytes", "date", "description")


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def ensure(condition, message):
    if not condition:
        raise SubmissionError(message)


def api(method, args):
    headers = {"Authorization": "Bearer " + credential(), "Accept": "application/json",
               "Content-Type": "application/json"}
    req = request.Request(RPC + method, json.dumps(args).encode(), headers, method="POST")
    with request.build_opener(NoRedirect()).open(req, timeout=30) as response:
        result = json.load(response)
    ensure(isinstance(result, dict) and "error" not in result and not result.get("hasError")
           and int(result.get("code", 0)) < 400, f"Kaggle rejected {method}.")
    return result


def check_audit(report, digest):
    ensure(report.get("submission_sha256") == digest, "CSV SHA-256 differs from its audit.")
    ensure(report.get("revision") == REVISION, "Unexpected Apertus model revision.")
    for split, count in (("test", 200), ("train", 8)):
        ensure(report.get("expected", {}).get(split) == report.get("accepted", {}).get(split) == count
               and report.get("failures", {}).get(split) == {}, f"Incomplete {split} verification.")
    controls = report.get("train_controls", {})
    counts = controls.get("class_counts", {})
    ensure(set(counts) == {"pay", "not_pay"} and all(type(v) is int and v > 0 for v in counts.values())
           and sum(counts.values()) == 8, "Both payment classes must appear in the eight controls.")
    metrics = [controls.get(k) for k in ("weighted_extraction", "balanced_accuracy", "product")]
    ensure(all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in metrics),
           "Invalid labeled control metrics.")


def check_candidate(path, audit_path, template):
    for candidate in (path, audit_path, template):
        ensure(candidate.is_file() and not candidate.is_symlink(), "Expected a regular input file.")
    with path.open("rb") as source:
        payload = source.read(MAX_CSV_BYTES + 1)
    ensure(len(payload) <= MAX_CSV_BYTES, "CSV exceeds the operator byte limit.")
    digest = hashlib.sha256(payload).hexdigest()
    check_audit(json.loads(audit_path.read_bytes()), digest)
    with template.open(encoding="utf-8-sig", newline="") as source:
        official = csv.DictReader(source)
        ensure(official.fieldnames == COLUMNS, "Unexpected official template columns.")
        expected = [row["id"] for row in official]
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
    ensure(reader.fieldnames == COLUMNS, "Unexpected candidate columns.")
    rows = list(reader)
    ensure(len(expected) == len(set(expected)) == 200 and expected == [row["id"] for row in rows],
           "Candidate must have every official ID exactly once, in template order.")
    for row in rows:
        ensure(len(row) == 3 and row["disposition"] in {"pay", "not_pay"}
               and isinstance(json.loads(row["extraction"]), dict), "Invalid prediction row.")
    return payload, digest


def submitted(description):
    args = {"competitionName": COMPETITION, "pageSize": 100}
    seen = set()
    while True:
        data = api("ListSubmissions", args)
        for row in data.get("submissions", []):
            if row.get("description") == description:
                return row
        page = data.get("nextPageToken")
        if not page:
            return None
        ensure(page not in seen, "Kaggle repeated a submission-history page.")
        seen.add(page)
        args["pageToken"] = page


def save_journal(path, data):
    fd, temporary = tempfile.mkstemp(prefix=".submission-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        Path(temporary).unlink(missing_ok=True)


def receipt_for(path, state, row):
    reference = int(row["ref"])
    ensure(reference > 0 and reference == int(state.get("ref", reference)), "Kaggle reference changed.")
    if row.get("teamName"):
        ensure(row["teamName"].casefold() == TEAM.casefold(), "Submission team differs from Foster.")
    if row.get("fileName"):
        ensure(row["fileName"] == "submission.csv", "Submission filename differs.")
    if row.get("totalBytes") is not None:
        ensure(int(row["totalBytes"]) == state["size"], "Submission size differs.")
    if row.get("description"):
        ensure(row["description"] == state["description"], "Submission description differs.")
    receipt = {key: row[key] for key in RECEIPT_FIELDS if key in row}
    state.update(phase="identified", ref=reference, receipt=receipt)
    save_journal(path, state)
    return state


def storage_destination(url):
    dest = parse.urlsplit(url)
    if (dest.scheme != "https" or dest.port not in (None, 443) or dest.username is not None
            or dest.password is not None or dest.fragment):
        return False
    if dest.hostname == STORAGE_HOST:
        return True
    bucket_endpoint = r"/upload/storage/v1/b/[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]/o"
    if dest.hostname != GOOGLE_JSON_HOST or not re.fullmatch(bucket_endpoint, dest.path):
        return False
    query = parse.parse_qs(dest.query, keep_blank_values=True, max_num_fields=3)
    return (set(query) == {"uploadType", "upload_id"} and query["uploadType"] == ["resumable"]
            and len(query["upload_id"]) == 1 and bool(query["upload_id"][0]))


def upload(payload, modified):
    result = api("StartSubmissionUpload", {"competitionName": COMPETITION, "fileName": "submission.csv",
                 "contentLength": len(payload), "lastModifiedEpochSeconds": int(modified)})
    ensure(storage_destination(result["createUrl"]), "Unexpected Kaggle storage origin.")
    ensure(isinstance(result.get("token"), str) and result["token"], "Kaggle file token missing.")
    req = request.Request(result["createUrl"], payload, {"Content-Length": str(len(payload))}, method="PUT")
    with request.build_opener(NoRedirect()).open(req, timeout=90) as response:
        ensure(response.status in (200, 201), "Storage did not acknowledge the upload.")
    return result["token"]


def get_state(journal, digest, size, description):
    if not journal.exists():
        return {"phase": "new", "sha256": digest, "size": size, "description": description,
                "time_utc": datetime.now(timezone.utc).isoformat()}
    ensure(journal.is_file() and not journal.is_symlink(), "Unexpected receipt file.")
    state = json.loads(journal.read_bytes())
    ensure(state.get("sha256") == digest and state.get("size") == size
           and state.get("description") == description, "Receipt belongs to another candidate.")
    ensure(state.get("phase") in {"creating", "identified"} and
           (state["phase"] == "creating" or state.get("ref")), "Invalid private receipt state.")
    return state


def reconcile_or_create(args, journal, payload, digest):
    description = "Foster — Apertus v1.5 8B invoice extraction " + digest[:16]
    state = get_state(journal, digest, len(payload), description)
    if state.get("ref"):
        row = api("GetSubmission", {"ref": int(state["ref"])})
        return receipt_for(journal, state, row)
    row = submitted(description)
    if row:
        return receipt_for(journal, state, row)
    if args.status_only or state["phase"] == "creating":
        return {"phase": state["phase"], "matched_history": False, "sha256": digest}
    limits = api("GetSubmissionLimits", {"competitionName": COMPETITION})
    ensure(int(limits.get("numAllowedNow", 0)) > 0, "Kaggle submission quota is unavailable.")
    file_token = upload(payload, args.csv.stat().st_mtime)
    state["phase"] = "creating"
    save_journal(journal, state)
    result = api("CreateSubmission", {"competitionName": COMPETITION, "blobFileTokens": file_token,
                 "submissionDescription": description})
    ensure(type(result.get("ref")) in (str, int) and int(result["ref"]) > 0,
           "Kaggle reference missing. Reconcile submission history with --status-only.")
    state.update(phase="identified", ref=int(result["ref"]))
    save_journal(journal, state)
    return state


def submit(args):
    payload, digest = check_candidate(args.csv, args.audit, args.template)
    directory = args.state_dir
    ensure(directory.is_dir() and not directory.is_symlink(), "Expected an existing private state directory.")
    attributes = directory.stat()
    ensure(attributes.st_uid == os.geteuid() and not stat.S_IMODE(attributes.st_mode) & 0o077,
           "State directory must be owned by this user and have mode 0700.")
    fd = os.open(directory / ".submission.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return reconcile_or_create(args, directory / "submission-receipt.json", payload, digest)


def main():
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument("csv", type=Path, help="CSV written by the independent verifier")
    opts.add_argument("audit", type=Path, help="Matching verifier audit JSON")
    opts.add_argument("--template", required=True, type=Path, help="Organizer's blank submission CSV")
    opts.add_argument("--state-dir", required=True, type=Path, help="Existing private receipt directory")
    opts.add_argument("--status-only", action="store_true", help="Reconcile an existing submission")
    try:
        print(json.dumps(submit(opts.parse_args())))
    except error.HTTPError as exc:
        print(f"Kaggle transport returned HTTP {exc.code}.")
    except SubmissionError as exc:
        print(str(exc))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error):
        print("The input, remote response or local receipt could not be verified.")
    else:
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
