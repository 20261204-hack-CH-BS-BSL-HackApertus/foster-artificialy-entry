"""Verify the focused entry's static prompts and published inference source without loading weights."""
import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess


EXPECTED_SHA256 = "92502deec876ef71c940ce69d14a74550c1d6bac7e1c755067ee0efd0e4fe203"
FOCUS = "ops/reproduction/focused-source/evidence/adjudicate.py"


def digest(raw):
    return sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()


def checked(raw, expected, name):
    if digest(raw) != expected:
        raise ValueError("SHA-256 mismatch for " + name)
    return raw


def read(root, name):
    path = root / name
    if path.resolve(strict=True) != path or not path.is_relative_to(root) or not path.is_file():
        raise ValueError("invalid source path: " + name)
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("source exceeds bound: " + name)
    return path.read_bytes()


def expected():
    folder = Path(__file__).resolve(strict=True).parent
    return json.loads(checked(read(folder, "expected.json"), EXPECTED_SHA256, "expected.json"))


def function(tree, name):
    return next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)


def assignment(tree, name):
    return next(node.value for node in ast.walk(tree) if isinstance(node, ast.Assign) and
                any(isinstance(target, ast.Name) and target.id == name for target in node.targets))


def prompt_hashes(files):
    adapter, recovery, chooser, focus = [ast.parse(files[name]) for name in
            ("offline/adapter.py", "worker/recovery.py", "worker/date_review.py", FOCUS)]
    shape = ast.literal_eval(assignment(adapter, "SHAPE"))
    descriptions = ast.literal_eval(assignment(focus, "DESCRIPTIONS"))

    def expand(node, field=None):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return expand(node.left, field) + expand(node.right, field)
        if isinstance(node, ast.JoinedStr):
            return "".join(expand(part, field) for part in node.values)
        if isinstance(node, ast.FormattedValue) and ast.unparse(node.value) == "DESCRIPTIONS[field]":
            return descriptions[field]
        if isinstance(node, ast.Call) and ast.unparse(node) == "json.dumps(SHAPE)":
            return json.dumps(shape)
        raise ValueError("unknown static system prompt expression")

    scope = function(focus, "review")
    select = assignment(scope, "question")
    confirmation = next(call.args[2] for call in ast.walk(scope) if isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Name) and call.func.id == "choice"
                        and isinstance(call.args[1], ast.Constant) and call.args[1].value == "confirm")
    suffix = expand(assignment(function(chooser, "native_letter"), "system").right)
    messages = {"initial_extraction": expand(assignment(adapter, "EXTRACT")),
                "final_disposition": expand(assignment(adapter, "DECIDE")),
                "disposition_recovery": expand(assignment(function(recovery, "constrained_decision"), "instruction"))}
    for field in descriptions:
        messages[field + "/select"] = expand(select, field) + suffix
        messages[field + "/confirm"] = expand(confirmation, field) + suffix
    return {name: digest(text.encode()) for name, text in messages.items()}


def model_config(files, lock):
    source = ast.parse(files["service/model.py"])
    manifest = json.loads(files["selfhost/checkpoint.json"])
    parts = manifest["files"]
    artifacts = lock["artifacts"]
    if any(set(item) != {"file", "sha256"} for item in artifacts):
        raise ValueError("invalid model artifact manifest entry")
    artifact_hashes = {item["file"]: item["sha256"] for item in artifacts}
    if len(artifact_hashes) != len(artifacts):
        raise ValueError("duplicate model artifact filename")

    def method_call(scope, method):
        return next(n for n in ast.walk(scope) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr == method)

    adapter = ast.parse(files["offline/adapter.py"])
    decision = method_call(function(adapter, "decide"), "_chat")
    selectors = [("selection_max_new_tokens", "worker/date_review.py", "native_letter"),
                 ("disposition_recovery_max_new_tokens", "worker/recovery.py", "constrained_decision")]
    quant = next(n for n in ast.walk(source) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == "BitsAndBytesConfig")
    quant_settings = {k.arg: k.value for k in quant.keywords}
    if (ast.literal_eval(quant_settings["load_in_4bit"]) is not True
            or ast.literal_eval(quant_settings["bnb_4bit_use_double_quant"]) is not True
            or ast.literal_eval(quant_settings["bnb_4bit_quant_type"]) != "nf4"):
        raise ValueError("quantization configuration changed")
    observed = {
        "repository": ast.literal_eval(assignment(source, "MODEL_ID")),
        "revision": ast.literal_eval(assignment(source, "REVISION")),
        "manifest_sha256": ast.literal_eval(assignment(source, "MANIFEST_SHA256")),
        "checkpoint_files": len(parts),
        "weight_shards": sum(name.endswith(".safetensors") for name in parts),
        "context_tokens": ast.literal_eval(assignment(source, "CONTEXT_TOKENS")),
        "primary_service_max_tokens": ast.literal_eval(assignment(source, "MAX_OUTPUT_TOKENS")),
        "primary_disposition_max_tokens": ast.literal_eval(decision.args[2]),
        "quantization": "NF4 double",
        "artifact_sha256": {name: parts[name]["sha256"] for name in artifact_hashes},
    }
    for name, path, selector in selectors:
        call = method_call(function(ast.parse(files[path]), selector), "generate")
        args = {k.arg: k.value for k in call.keywords}
        if (ast.literal_eval(args["do_sample"]) is not False or ast.literal_eval(args["num_beams"]) != 1
                or "prefix_allowed_tokens_fn" not in args):
            raise ValueError("constrained decision configuration changed")
        observed[name] = ast.literal_eval(args["max_new_tokens"])
    for name in ("repository", "revision"):
        if observed[name] != manifest[name]:
            raise ValueError("model manifest disagrees with the loader")
    if observed["manifest_sha256"] != digest(files["selfhost/checkpoint.json"]):
        raise ValueError("model manifest differs from the pinned loader")
    normalized_lock = {**lock, "artifact_sha256": artifact_hashes}
    if any(observed[name] != normalized_lock[name] for name in observed):
        raise ValueError("model configuration mismatch")
    return observed


def verify(entry_root, oci_root=None, git_history=False):
    lock = expected()
    root = Path(entry_root).resolve(strict=True)
    files = {name: checked(read(root, name), pin, name) for name, pin in lock["entry_file_sha256"].items()}
    prompts = prompt_hashes(files)
    prompt_set = digest(canonical(prompts))
    if prompts != lock["system_sha256"] or prompt_set != lock["system_map_sha256"]:
        raise ValueError("rendered static system prompts disagree")
    config = model_config(files, lock["model"])
    checked_oci = 0
    if oci_root is not None:
        image = Path(oci_root).resolve(strict=True)
        for name, pin in lock["oci_file_sha256"].items():
            raw = checked(read(image, name), pin, name)
            if name == "opt/combined/combined_run.py":
                snapshot = function(ast.parse(raw), "fresh_snapshot")
                required = {
                    "native.metadata['device']": lock["model"]["expected_device"],
                    "native.metadata['dtype']": lock["model"]["expected_compute_dtype"],
                    "native.metadata['quantization']": "NF4-double",
                }
                observed = {ast.unparse(n.left): n.comparators[0].value for n in ast.walk(snapshot)
                            if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], ast.Eq)
                            and isinstance(n.comparators[0], ast.Constant) and ast.unparse(n.left) in required}
                if observed != required:
                    raise ValueError("image no longer enforces the expected device, precision and quantization")
            checked_oci += 1
    checked_git = 0
    if git_history:
        history = lock["historical_git"]
        for name, pin in history["file_sha256"].items():
            # The allowed paths and revision come exclusively from the digest-bound manifest.
            command = ["git", "--no-replace-objects", "-C", str(root), "cat-file",
                       "blob", history["revision"] + ":" + name]
            env = {**os.environ, "GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"}
            result = subprocess.run(command, check=True, capture_output=True, env=env, timeout=15)
            checked(result.stdout, pin, name)
            checked_git += 1
    return {"source_files_verified": len(files), "static_system_messages": len(prompts),
            "system_map_sha256": prompt_set, "model_revision": config["revision"],
            "checkpoint_manifest_sha256": config["manifest_sha256"], "model_config_sha256": digest(canonical(config)),
            "oci_source_files_verified": checked_oci, "historical_git_files_verified": checked_git,
            "baseline_producer_revisions_in_original_seal": len(lock["original_producers"])}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry-root", type=Path, required=True)
    parser.add_argument("--oci-root", type=Path, help="mounted dtaq filesystem root or / inside that image")
    parser.add_argument("--git-history", action="store_true", help="verify two historical files with offline Git")
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments()
    try:
        print(json.dumps(verify(args.entry_root, args.oci_root, args.git_history), sort_keys=True))
    except (OSError, ValueError, subprocess.SubprocessError, StopIteration) as error:
        raise SystemExit("Verification failed: " + str(error)) from None
