import hashlib
import json
import math
import re

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()


REQUIRED_FILES = [
    "README.md",
    "training_manifest.json",
    "evaluation.json",
    "inventory.json",
    "adapter_model.safetensors",
    "adapter_config.json",
]

UNSAFE_EXTENSIONS = {".bin", ".pt", ".pth", ".pkl", ".pickle"}

HEX40 = re.compile(r"^[0-9a-f]{40}$")


def utf8_key(s):
    return s.encode("utf-8")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_text(text):
    return sha256_bytes(text.encode("utf-8"))


def compact_json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def is_nonempty_string(value):
    return isinstance(value, str) and len(value) > 0


def is_finite_01(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def violation_sort_key(code):
    return code.encode("utf-8")


def add_violation(violations, code):
    violations.add(code)


def parse_json_file(files, name, violations):
    if name not in files:
        return None

    value = files[name]

    if not isinstance(value, str):
        add_violation(violations, f"INVALID_FILE:{name}")
        return None

    try:
        return json.loads(value)
    except Exception:
        add_violation(violations, f"INVALID_JSON:{name}")
        return None


def extract_model_card(readme):
    """
    Locate the literal marker prefix and matching --> delimiters.

    Braces inside JSON strings are not treated specially here; only the
    HTML-style marker delimiters determine the payload boundaries.
    """
    prefix = "<!-- tds-model-card "
    suffix = "-->"

    positions = []
    start = 0

    while True:
        pos = readme.find(prefix, start)
        if pos < 0:
            break
        positions.append(pos)
        start = pos + len(prefix)

    if len(positions) == 0:
        return "missing", None

    if len(positions) > 1:
        return "count", None

    pos = positions[0]
    payload_start = pos + len(prefix)
    payload_end = readme.find(suffix, payload_start)

    if payload_end < 0:
        return "invalid", None

    payload = readme[payload_start:payload_end]

    try:
        card = json.loads(payload)
    except Exception:
        return "invalid", None

    if not isinstance(card, dict):
        return "invalid", None

    return "ok", card


@app.exception_handler(Exception)
async def unhandled_exception(request: Request, exc):
    return JSONResponse(
        status_code=500,
        content={"error": "INTERNAL_ERROR"},
    )


@app.post("/verify-bundle")
async def verify_bundle(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    policy = body.get("policy")
    files = body.get("files")

    if not isinstance(policy, dict) or not isinstance(files, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    required_slices = policy.get("requiredSlices")

    policy_valid = (
        isinstance(required_slices, list)
        and len(required_slices) > 0
        and all(isinstance(x, str) and len(x) > 0 for x in required_slices)
        and len(set(required_slices)) == len(required_slices)
        and is_nonempty_string(policy.get("license"))
        and is_nonempty_string(policy.get("intendedUse"))
        and is_nonempty_string(policy.get("limitations"))
    )

    if not policy_valid:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    violations = set()

    # ------------------------------------------------------------
    # Required files
    # ------------------------------------------------------------

    for name in REQUIRED_FILES:
        if name not in files:
            add_violation(violations, f"MISSING_FILE:{name}")

    # ------------------------------------------------------------
    # Extra / unsafe files
    # ------------------------------------------------------------

    for name in files:
        if name not in REQUIRED_FILES:
            add_violation(violations, "UNTRACKED_FILE")

        if isinstance(name, str):
            lowered = name.lower()
            for ext in UNSAFE_EXTENSIONS:
                if lowered.endswith(ext):
                    add_violation(violations, "UNSAFE_WEIGHTS")

    # ------------------------------------------------------------
    # Inventory verification
    # ------------------------------------------------------------

    inventory_obj = parse_json_file(
        files,
        "inventory.json",
        violations,
    )

    recomputed_inventory = []

    for name in sorted(
        [n for n in files.keys() if n != "inventory.json"],
        key=utf8_key,
    ):
        value = files[name]

        if not isinstance(name, str) or not isinstance(value, str):
            continue

        raw = value.encode("utf-8")

        recomputed_inventory.append(
            {
                "name": name,
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
            }
        )

    if inventory_obj is not None:
        inventory_valid = True

        if not isinstance(inventory_obj, list):
            inventory_valid = False
        else:
            # Exact key order matters.
            for entry in inventory_obj:
                if not isinstance(entry, dict):
                    inventory_valid = False
                    break

                if list(entry.keys()) != ["name", "bytes", "sha256"]:
                    inventory_valid = False
                    break

            if inventory_obj != recomputed_inventory:
                inventory_valid = False

        if not inventory_valid:
            add_violation(violations, "INVENTORY_MISMATCH")

    # inventoryDigest is always based on the recomputed inventory.
    inventory_digest = sha256_text(compact_json(recomputed_inventory))

    # ------------------------------------------------------------
    # Adapter config
    # ------------------------------------------------------------

    adapter_config = parse_json_file(
        files,
        "adapter_config.json",
        violations,
    )

    if adapter_config is not None:
        valid_config = True

        if not isinstance(adapter_config, dict):
            valid_config = False
        else:
            r = adapter_config.get("r")
            targets = adapter_config.get("target_modules")

            # Positive safe integer.
            if (
                not isinstance(r, int)
                or isinstance(r, bool)
                or r <= 0
                or r > 9007199254740991
            ):
                valid_config = False

            if (
                not isinstance(targets, list)
                or len(targets) == 0
                or not all(isinstance(x, str) and len(x) > 0 for x in targets)
                or len(set(targets)) != len(targets)
            ):
                valid_config = False

        if not valid_config:
            add_violation(violations, "INVALID_ADAPTER_CONFIG")

    # ------------------------------------------------------------
    # Training manifest
    # ------------------------------------------------------------

    manifest = parse_json_file(
        files,
        "training_manifest.json",
        violations,
    )

    manifest_valid = True

    if manifest is not None:
        if not isinstance(manifest, dict):
            manifest_valid = False
            add_violation(
                violations,
                "INVALID_TRAINING_MANIFEST",
            )
        else:
            base_revision = manifest.get("baseRevision")

            if not isinstance(base_revision, str) or not HEX40.fullmatch(base_revision):
                add_violation(
                    violations,
                    "MUTABLE_BASE_REVISION",
                )
                manifest_valid = False

            required_manifest_fields = [
                "task",
                "datasetDigest",
                "codeDigest",
                "trainingConfigDigest",
                "modelArtifactDigest",
                "evaluationArtifactDigest",
            ]

            for field in required_manifest_fields:
                if not is_nonempty_string(manifest.get(field)):
                    add_violation(
                        violations,
                        f"MISSING_MANIFEST_FIELD:{field}",
                    )
                    manifest_valid = False

    # ------------------------------------------------------------
    # Artifact digests
    # ------------------------------------------------------------

    model_digest = None
    evaluation_digest = None

    if isinstance(files.get("adapter_model.safetensors"), str):
        model_digest = sha256_text(files["adapter_model.safetensors"])

    if isinstance(files.get("evaluation.json"), str):
        evaluation_digest = sha256_text(files["evaluation.json"])

    if (
        isinstance(manifest, dict)
        and model_digest is not None
        and is_nonempty_string(manifest.get("modelArtifactDigest"))
        and manifest["modelArtifactDigest"] != model_digest
    ):
        add_violation(
            violations,
            "MODEL_ARTIFACT_MISMATCH",
        )

    if (
        isinstance(manifest, dict)
        and evaluation_digest is not None
        and is_nonempty_string(manifest.get("evaluationArtifactDigest"))
        and manifest["evaluationArtifactDigest"] != evaluation_digest
    ):
        add_violation(
            violations,
            "EVALUATION_ARTIFACT_MISMATCH",
        )

    # ------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------

    evaluation = parse_json_file(
        files,
        "evaluation.json",
        violations,
    )

    if evaluation is not None:
        if not isinstance(evaluation, dict):
            add_violation(
                violations,
                "INVALID_EVALUATION",
            )
        else:
            # Bind evaluation to model digest.
            evaluation_model_digest = evaluation.get("modelArtifactDigest")

            if model_digest is not None and evaluation_model_digest != model_digest:
                add_violation(
                    violations,
                    "EVALUATION_DIGEST_MISMATCH",
                )

            # Aggregate.
            aggregate = evaluation.get("aggregate")

            if not is_finite_01(aggregate):
                add_violation(
                    violations,
                    "INVALID_AGGREGATE",
                )

            # Required slices.
            slices = evaluation.get("slices")

            if not isinstance(slices, dict):
                for slice_name in required_slices:
                    add_violation(
                        violations,
                        f"MISSING_SLICE:{slice_name}",
                    )
            else:
                for slice_name in required_slices:
                    if slice_name not in slices:
                        add_violation(
                            violations,
                            f"MISSING_SLICE:{slice_name}",
                        )
                    elif not is_finite_01(slices[slice_name]):
                        add_violation(
                            violations,
                            f"SLICE_RANGE:{slice_name}",
                        )

    # ------------------------------------------------------------
    # Model card
    # ------------------------------------------------------------

    readme = files.get("README.md")

    if isinstance(readme, str):
        card_status, card = extract_model_card(readme)

        if card_status == "missing":
            add_violation(
                violations,
                "MISSING_MODEL_CARD",
            )

        elif card_status == "count":
            add_violation(
                violations,
                "MODEL_CARD_COUNT",
            )

        elif card_status == "invalid":
            add_violation(
                violations,
                "INVALID_MODEL_CARD",
            )

        elif card_status == "ok":
            expected_card_fields = [
                "task",
                "baseRevision",
                "datasetDigest",
                "modelArtifactDigest",
                "license",
                "intendedUse",
                "limitations",
            ]

            card_match = True

            expected_values = {
                "task": manifest.get("task") if isinstance(manifest, dict) else None,
                "baseRevision": manifest.get("baseRevision")
                if isinstance(manifest, dict)
                else None,
                "datasetDigest": manifest.get("datasetDigest")
                if isinstance(manifest, dict)
                else None,
                "modelArtifactDigest": manifest.get("modelArtifactDigest")
                if isinstance(manifest, dict)
                else None,
                "license": policy.get("license"),
                "intendedUse": policy.get("intendedUse"),
                "limitations": policy.get("limitations"),
            }

            for field in expected_card_fields:
                if field not in card:
                    card_match = False
                    break

                if card.get(field) != expected_values[field]:
                    card_match = False
                    break

            if not card_match:
                add_violation(
                    violations,
                    "MODEL_CARD_MISMATCH",
                )

    else:
        add_violation(
            violations,
            "INVALID_FILE:README.md",
        )

    # ------------------------------------------------------------
    # Final response
    # ------------------------------------------------------------

    ordered_violations = sorted(
        violations,
        key=violation_sort_key,
    )

    decision = "admit" if len(ordered_violations) == 0 else "reject"

    return {
        "decision": decision,
        "violations": ordered_violations,
        "inventoryDigest": inventory_digest,
    }


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}
