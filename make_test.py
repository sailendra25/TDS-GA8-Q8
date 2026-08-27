import hashlib
import json
import subprocess


def sha256(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


model = "VALID-SAFETENSORS-DATA"
model_digest = sha256(model)

evaluation = {
    "modelArtifactDigest": model_digest,
    "aggregate": 0.95,
    "slices": {
        "critical": 0.92
    }
}

evaluation_text = json.dumps(
    evaluation,
    ensure_ascii=False,
    separators=(",", ":")
)

evaluation_digest = sha256(evaluation_text)

manifest = {
    "baseRevision": "0123456789abcdef0123456789abcdef01234567",
    "task": "classification",
    "datasetDigest": "dataset-abc",
    "codeDigest": "code-abc",
    "trainingConfigDigest": "config-abc",
    "modelArtifactDigest": model_digest,
    "evaluationArtifactDigest": evaluation_digest
}

manifest_text = json.dumps(
    manifest,
    ensure_ascii=False,
    separators=(",", ":")
)

adapter_config = {
    "r": 8,
    "target_modules": ["q_proj", "v_proj"]
}

adapter_config_text = json.dumps(
    adapter_config,
    ensure_ascii=False,
    separators=(",", ":")
)

readme = """# Test Model

<!-- tds-model-card {"task":"classification","baseRevision":"0123456789abcdef0123456789abcdef01234567","datasetDigest":"dataset-abc","modelArtifactDigest":"%s","license":"MIT","intendedUse":"research","limitations":"none"} -->
""" % model_digest

files = {
    "README.md": readme,
    "training_manifest.json": manifest_text,
    "evaluation.json": evaluation_text,
    "adapter_model.safetensors": model,
    "adapter_config.json": adapter_config_text,
}

inventory = []

for name in sorted(files, key=lambda x: x.encode("utf-8")):
    raw = files[name].encode("utf-8")
    inventory.append({
        "name": name,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest()
    })

inventory_text = json.dumps(
    inventory,
    ensure_ascii=False,
    separators=(",", ":")
)

files["inventory.json"] = inventory_text

request = {
    "policy": {
        "requiredSlices": ["critical"],
        "license": "MIT",
        "intendedUse": "research",
        "limitations": "none"
    },
    "files": files
}

with open("valid-request.json", "w", encoding="utf-8") as f:
    json.dump(
        request,
        f,
        ensure_ascii=False,
        separators=(",", ":")
    )

print("Created valid-request.json")
print()
print("Run:")
print("curl -sS http://localhost:8002/verify-bundle -H 'Content-Type: application/json' --data-binary @valid-request.json | python3 -m json.tool")
