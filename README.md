# AgriGuard

[Open the live demo](https://wiz-j-agriguard.static.hf.space/) · [Edge source](deployment/edge) · [Evaluation by class](deployment/MODEL_PARITY_REPORT.md) · [Data credits](deployment/huggingface-static/NOTICE.txt)

AgriGuard explores how farmers can check a crop photograph in the field when connectivity is unreliable. After the initial download, the Flutter app runs two small vision models locally. The experimental results help users decide what to inspect next. Consult a local agricultural expert before treating a crop.

| Home | Disease guide | Pest guide |
|---|---|---|
| ![Scan and alert shortcuts](docs/carehome.png) | ![Tomato symptom comparison](docs/caredisease-20linked.png) | ![Rice leaf folder checks](docs/carepest-2linked.png) |

## How a scan works

1. Choose a photo and crop. Disease mode covers cotton, maize, potato, rice, tomato and wheat. Pest mode covers maize and rice.
2. Dart corrects orientation, converts to RGB and normalizes using ImageNet statistics. Disease preprocessing resizes the short side to 256 and center crops to 224. Pest preprocessing resizes directly to 224 × 224.
3. MobileNetV3-Small runs through ONNX Runtime Web with WebAssembly or ONNX Runtime Android through Kotlin. Crop filtering preserves the full softmax score. A conflicting global prediction, score below 0.55, transparency or low detail triggers a warning.
4. Open the relevant offline Crop Care guide, compare symptoms and review prevention or harvest advice. Filter and delete saved reports locally. Browser storage can be cleared or evicted.

## Architecture and source map

| Path | Responsibility |
|---|---|
| [deployment/edge](deployment/edge) | Current Flutter web and Android app, local preferences, model adapters, ONNX export and static packaging |
| [deployment/supabase.sql](deployment/supabase.sql) | Optional regional alerts, private PostgreSQL tables, row-level security and restricted functions |
| [lib](lib), android, web, test | Original Flutter client for the HTTP service |
| [backend](backend) | Alternative FastAPI, PyTorch and SQLite implementation with installation-scoped history |
| [ML/dataset/training](ML/dataset/training) | Disease manifests, duplicate review, grouping, training, evaluation and diagnostics |
| [ML/pest](ML/pest) | Pest preparation, training, checkpoint checks and metrics |

Hugging Face Static Spaces serves the release. A versioned service worker caches the runtime, models and Flutter assets. Open the direct link online first and wait for offline readiness. Personal scans work without FastAPI or Supabase.

Community sharing is optional. With consent, eligible future findings send a three-digit PIN prefix, crop, mode, label, report ID and image fingerprint through an anonymous Supabase session. Photos stay local. The default feed requires three distinct reporters within seven days. Duplicate image fingerprints are suppressed within the region. Withdrawal requires connectivity. Withdraw before clearing browser data. These client-generated reports cannot establish outbreaks.

## Data and evaluation

The original disease manifest had 18,953 images, including seven minority classes with just 346 images combined. About 97% came from one source. Backgrounds differed sharply between isolated leaves and field photographs. The preparation pipeline checked decoding, exact hashes and perceptual similarity, grouped related images, quarantined conflicts and tracked external evaluation sources. The experimental training manifest contains 16,616 disease images. Pest preparation combines ICAR and IP102 with duplicate checks.

| Historical test set | Classes | Images | Accuracy | Macro F1 | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| [Disease](ML/dataset/models/experimental_v1/test_metrics.json) | 25 | 2,205 | 74.65% | 0.7314 | 82.83% |
| [Pest](ML/pest/models/test_metrics.json) | 6 | 1,751 | 94.12% | 0.7533 | 80.89% |

FP32 ONNX opset 17 matched PyTorch top predictions on all 3,956 identical inputs. This measures conversion agreement only. Device decoding can change scores. These previously examined test sets provide no fresh field validation.

Cotton lacked validation support. External Maydis and rice bacterial blight performance was weak. Two pest classes had just five test images each. Pest mode lacks a healthy class. Unrelated images can receive confident predictions. Priorities include independent field evaluation, expert labels, calibrated abstention and physical-device tests.

## Run from source

Use Flutter with Dart, Python and, for web packaging, Node.js with npm. Run commands from the repository root in PowerShell. For a quick review without weights, run the Flutter tests and database checks.

```powershell
flutter pub get
flutter test
Push-Location deployment/edge
flutter pub get
flutter analyze
flutter test
npm ci
npm install --no-save @electric-sql/pglite
node sql_test.cjs
Pop-Location
```

The SQL test simulates three identities locally. Software tests check behavior independently of classifier accuracy. During publication checks the original client passed 11 tests and Edge passed 8. Both passed static analysis.

### Edge inference and web packaging

Supply authorized disease.onnx and pest.onnx under deployment/edge/models with the matching JSON label order. To convert trusted local checkpoints instead, run python export_models.py from deployment/edge after installing the Python requirements. Its parity phase also needs the private test manifests and their referenced images.

```powershell
cd deployment/edge
Copy-Item node_modules/onnxruntime-web/dist/ort.wasm.min.js web/
Copy-Item node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs web/
Copy-Item node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm web/
flutter build web --release --no-web-resources-cdn --no-wasm-dry-run
python package.py
python -m http.server 8080 --directory ../huggingface-static
```

Open http://localhost:8080. For community features, apply the SQL once to an empty Supabase project, enable anonymous sign-ins and copy public.example.json to public.json. Set only the project URL and publishable key. Append `--dart-define-from-file=public.json` to the Flutter build command. Never put privileged keys in a client. For Android, install the Android SDK and JDK, regenerate the Gradle wrapper using the version in gradle-wrapper.properties if needed, then run `flutter run` with an emulator.

### Alternative API and ML work

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python backend/tests/community_rules.py
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

The API needs trusted best.pt files in ML/dataset/models/experimental_v1 and ML/pest/models. Run the root Flutter app separately with `flutter run` on an Android emulator. It uses 10.0.2.2:8000 by default. Installation IDs are not authentication. Keep this service local. The ML scripts require separate authorized datasets, local path configuration and generated manifests. Review acquisition paths before running. Full inference, dataset and browser fixtures are excluded.

## Attribution and scope

See the [source acknowledgements](deployment/huggingface-static/NOTICE.txt) for the 15 Crop dataset, ICAR-IASRI, IP102, external collections, TorchVision ImageNet initialization and ONNX Runtime. This repository excludes datasets, checkpoints, ONNX weights, generated site files, private databases and signing credentials. Public distribution terms for derived weights remain unresolved. The research demo grants no blanket licence over third-party material.
