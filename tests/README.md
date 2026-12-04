# Environment & OpenVINO Verification Tests

This directory contains Phase 1 verification tests validating that the local Python environment, core libraries, and OpenVINO runtime are properly configured.

## Test Suites

- `test_environment.py`: Verifies Python version, imports for required packages (`openvino`, `cv2`, `ultralytics`, `onnxruntime`, `fastapi`, `uvicorn`, `pydantic`, `sqlalchemy`, `psycopg`), ONNX Runtime CPU provider availability, and FastAPI app instantiation.
- `test_openvino.py`: Uses `openvino.Core` to query and report genuine available execution devices (expecting `CPU` initially; `GPU`/`NPU` only if actually detected by OpenVINO runtime).

## Running Tests

Activate the virtual environment from the project root and run `pytest`:

```powershell
.\.venv\Scripts\Activate.ps1
pytest -v -s
```
