"""Derive the transfer amendment from the unchanged stopped contract."""
import json
from pathlib import Path

import gate
from export_initial import AMENDMENT, STOP_CONTRACT, STOP_MANIFEST, export


OUT = Path(__file__).resolve().parent
AUTH = OUT / "authority"


def build():
    gate.checked(AUTH / "stopped_contract.json", STOP_CONTRACT)
    gate.checked(AUTH / "stopped_manifest.json", STOP_MANIFEST)
    gate.checked(AUTH / "D3_INITIAL_TENSOR_TRANSFER_DECISION_2026-11-20.md", AMENDMENT)
    prior = gate.read(AUTH / "stopped_contract.json")
    transfer = export()
    new_pins = {
        "authority/stopped_contract.json": STOP_CONTRACT,
        "authority/stopped_manifest.json": STOP_MANIFEST,
        "authority/D3_INITIAL_TENSOR_TRANSFER_DECISION_2026-11-20.md": AMENDMENT,
        "authority/ACTIVE_SUPERVISOR_REVISION_ORDER_before_D3_tensor_transfer_2026-11-20.md":
            prior["authority_sha256"]["authority/ACTIVE_SUPERVISOR_REVISION_ORDER_2026-11-20.md"],
        "authority/active_tensor_transfer_ledger.md": "4c4e0d6e5525c75abba83623b189e6016719c94fe668e465b2529fe48712ad8b",
        transfer["path"]: transfer["sha256"],
        transfer["provenance_path"]: transfer["provenance_sha256"],
    }
    authority = {**prior["authority_sha256"], **new_pins}
    for name, pin in authority.items():
        gate.checked(OUT / name, pin)
    return dict(prior, schema="d3-fashion-joint-producer-seed101-v2", authority_sha256=authority,
                initial_tensor_transfer=transfer,
                initialization_provenance=("Strict import of the eight Windows CPU tensors reconstructed and verified in the locked "
                "original Packet059B seed-101 source/configuration. Their frozen hash pins are inherited from the stopped "
                "contract. The producer inventory contains no historical epoch-zero checkpoint. Colab constructor values "
                "are diagnostic. Verify actual loaded parameters on CPU and again after Tesla T4 FP32 transfer."))


if __name__ == "__main__":
    payload = (json.dumps(build(), sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path = OUT / "contract.json"
    if path.exists():
        gate.require(path.read_bytes() == payload, "Existing contract differs")
    else:
        with path.open("xb") as stream:
            stream.write(payload)
    print("Verified modified initialization source", gate.sha(path))
