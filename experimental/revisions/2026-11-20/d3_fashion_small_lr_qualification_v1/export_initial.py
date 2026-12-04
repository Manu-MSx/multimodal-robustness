"""Export only the eight Packet 061 downstream tensors from the locked Windows CPU."""
import io
import json
import platform
from pathlib import Path

import resources as r


def export():
    gate, contract, _, ns, _, final, features, expected, imports = r.runtime(exporting=True)
    torch = ns["torch"]
    torch.set_num_threads(1)
    environment = dict(system=platform.system(), python=platform.python_version(), torch=str(torch.__version__),
                       threads=torch.get_num_threads(), cpu_capability=torch.backends.cpu.get_cpu_capability(),
                       default_dtype=str(torch.get_default_dtype()))
    r.require(environment == dict(system="Windows", python="3.12.7", torch="2.11.0+cpu", threads=1,
                                 cpu_capability="AVX2", default_dtype="torch.float32"), "Original Windows runtime required")
    joint = r.joint_model(ns)
    heads = {m: getattr(joint, m + "_head") for m in r.MODALITIES}
    empty = dict.fromkeys(r.MODALITIES)
    model = r.build_model(final, features, heads, empty, empty, None)
    state = {name: value.detach().cpu().contiguous().clone() for name, value in model.named_trainable_parameters()}
    r.verify_trainable(gate, torch, state, expected, "cpu")
    payload = io.BytesIO()
    torch.save(state, payload)
    raw = payload.getvalue()
    path = r.OUT / r.PAYLOAD
    if path.exists():
        r.require(path.read_bytes() == raw, "Existing export differs")
    else:
        r.atomic(path, lambda stream: stream.write(raw))
    r.verify_trainable(gate, torch, torch.load(path, map_location="cpu", weights_only=True), expected, "cpu")
    sources = {name: pin for name, pin in contract["project_input_sha256"].items()
               if name in imports.values() or name == gate.PRODUCER or name.startswith("configs/")}
    record = dict(schema="d3-fashion-downstream-initial-v1", path=r.PAYLOAD, sha256=r.file_sha(path),
                  bytes=len(raw), state=expected, runtime=environment, seed=101,
                  source_sha256={**sources, **r.EXTRA}, decision_sha256=r.DECISION,
                  exporter_sha256=r.file_sha(Path(__file__)),
                  reference_sha256=r.file_sha(r.PREVIOUS / "authority/initialization_reference.json"),
                  constructor="results/final/packet061_production.py::construct_final_adaptive_exact",
                  scope="Gate and classifier only. Constructed and verified on CPU without forwards or optimization.")
    r.write_record(r.OUT / r.PROVENANCE, record)
    print(json.dumps(dict(payload_sha256=record["sha256"], provenance_sha256=r.file_sha(r.OUT / r.PROVENANCE))))


if __name__ == "__main__":
    export()

