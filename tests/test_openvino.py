"""Phase 1 OpenVINO execution device verification."""

from __future__ import annotations

import numpy as np
import os
from pathlib import Path

os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
import openvino as ov


def detect_openvino_devices() -> list[dict[str, str]]:
    """Query OpenVINO Core for genuinely available execution devices."""
    core = ov.Core()
    detected: list[dict[str, str]] = []
    full_name_key = ov.properties.device.full_name()
    for device in core.available_devices:
        try:
            full_name = str(core.get_property(device, full_name_key))
        except Exception:
            full_name = "Unknown device description"
        detected.append({"device": device, "full_name": full_name})
    return detected


def verify_device_compilation(device: str) -> bool:
    """Compile and execute a minimal tensor add graph on the requested OpenVINO device."""
    core = ov.Core()
    param = ov.opset13.parameter([1, 4], ov.Type.f32, name="x")
    const = ov.opset13.constant(np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float32))
    add = ov.opset13.add(param, const)
    model = ov.Model([add], [param], "phase1_smoke_add")

    compiled = core.compile_model(model, device)
    sample = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    output = list(compiled({"x": sample}).values())[0]
    return bool(np.allclose(output, np.array([[2.0, 3.0, 4.0, 5.0]], dtype=np.float32)))


def test_openvino_cpu_device_available() -> None:
    """Verify OpenVINO detects CPU and compiles a baseline graph on CPU."""
    devices = detect_openvino_devices()
    device_names = [entry["device"] for entry in devices]

    print("\nAvailable OpenVINO devices:")
    for entry in devices:
        print(f"- {entry['device']}: {entry['full_name']}")

    assert len(devices) > 0, "No OpenVINO execution devices detected"
    assert "CPU" in device_names, f"Expected CPU device in OpenVINO devices, got: {device_names}"
    assert verify_device_compilation("CPU"), "OpenVINO CPU smoke compilation failed"


if __name__ == "__main__":
    found = detect_openvino_devices()
    print("Available OpenVINO devices:")
    for entry in found:
        ok = verify_device_compilation(entry["device"])
        status = "verified" if ok else "failed"
        print(f"- {entry['device']}: {entry['full_name']} [{status}]")
