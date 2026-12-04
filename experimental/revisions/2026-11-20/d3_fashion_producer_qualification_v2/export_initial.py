"""Export the eight frozen Windows CPU initialization tensors under manager authority."""
import hashlib
import importlib.metadata
import io
import json
import platform
from pathlib import Path

import gate


OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[3]
AUTH = OUT / "authority"
PAYLOAD = "authority/initial_tensors.pt"
PROVENANCE = "authority/initial_tensor_provenance.json"
STOP_CONTRACT = "12ae6d210f4990f54577e76781589bdb28030f3eedb3bdbd6365aff6ec830718"
STOP_MANIFEST = "1577ce81fa48b98bcd3b81cc5a1757f449d5c4b1397b2912e3c39c929ce16e04"
AMENDMENT = "5c51bb901458304130ea4d9ad93c497045ceaa7bd429005d1986d201bc87d88f"


def write_once(path, payload):
    if path.exists():
        gate.require(path.read_bytes() == payload, "Existing exported file differs: " + str(path))
    else:
        with path.open("xb") as stream:
            stream.write(payload)


def export():
    gate.checked(AUTH / "stopped_contract.json", STOP_CONTRACT)
    gate.checked(AUTH / "stopped_manifest.json", STOP_MANIFEST)
    gate.checked(AUTH / "D3_INITIAL_TENSOR_TRANSFER_DECISION_2026-11-20.md", AMENDMENT)
    prior = gate.read(AUTH / "stopped_contract.json")
    pins = prior["project_input_sha256"]
    sources = {name:h for name,h in pins.items() if name == gate.PRODUCER or name.startswith(("src/", "configs/"))}
    for rel, h in sources.items():
        gate.checked(PROJECT / rel, h)
    _, ns, _ = gate.load_original(PROJECT)
    torch = ns["torch"]
    torch.set_num_threads(1)
    runtime = dict(torch=str(torch.__version__), system=platform.system(), cpu_capability=torch.backends.cpu.get_cpu_capability(),
                   python=platform.python_version(), torch_num_threads=torch.get_num_threads(), dtype=str(torch.get_default_dtype()))
    gate.require(runtime == dict(torch="2.11.0+cpu", system="Windows", cpu_capability="AVX2", python="3.12.7",
                                 torch_num_threads=1, dtype="torch.float32"), "Locked Windows diagnostic runtime")
    model = ns["AvailabilityAwareLateFusion"](ns["load_late_fusion_config"](PROJECT / gate.CONFIG, dataset_id="fashion"), seed=101)
    expected = prior["initial_state_tensors"]
    gate.require(gate.independent_initialization(torch) == expected, "Independent Windows reconstruction differs")
    state = {name:tensor.detach().contiguous().clone() for name,tensor in model.state_dict().items()}
    gate.verify_tensors(torch, state, expected)
    buffer = io.BytesIO()
    torch.save(state, buffer)
    payload = buffer.getvalue()
    archive_sha = hashlib.sha256(payload).hexdigest()
    gate.verify_tensors(torch, torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu"), expected)
    write_once(OUT / PAYLOAD, payload)
    gate.load_tensor_artifact(torch, OUT / PAYLOAD, len(payload), archive_sha, expected)
    record = dict(schema="d3-fashion-windows-cpu-initial-tensors-v1", path=PAYLOAD, sha256=archive_sha,
                  size_bytes=len(payload), seed=101, source_sha256=sources, runtime=runtime,
                  package_versions={k:importlib.metadata.version(k) for k in prior["package_versions"]},
                  stopped_contract_sha256=STOP_CONTRACT, stopped_manifest_sha256=STOP_MANIFEST, decision_sha256=AMENDMENT,
                  exporter_sha256=gate.sha(Path(__file__)), original_producer_run_id=prior["original_producer_run_id"],
                  provenance="Reconstructed from registered Packet059B source on the locked Windows CPU. No historical epoch-zero checkpoint exists.",
                  state={k:dict(shape=gate.SHAPES[k], dtype="torch.float32", sha256=v) for k,v in expected.items()})
    write_once(OUT / PROVENANCE, (json.dumps(record, sort_keys=True, indent=2) + "\n").encode())
    return dict(path=PAYLOAD, sha256=archive_sha, size_bytes=len(payload), provenance_path=PROVENANCE,
                provenance_sha256=gate.sha(OUT / PROVENANCE), exporter_sha256=record["exporter_sha256"])


if __name__ == "__main__":
    print(json.dumps(export(), sort_keys=True))
