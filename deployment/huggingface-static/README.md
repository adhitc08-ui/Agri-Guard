---
title: AgriGuard
sdk: static
app_file: index.html
---

# AgriGuard

AgriGuard is an experimental, non-commercial demonstration for education and research. It runs two MobileNetV3-Small classifiers locally. Open the direct Space URL for offline setup.

**Predictions are not definitive agricultural diagnoses.** Confirm findings with a qualified local agricultural expert before deciding on treatment.

## Recorded test results

| Classifier | Classes | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Disease | 25 | 74.65% | 0.7314 |
| Pest | 6 | 94.12% | 0.7533 |

These figures come from previously examined test sets. They do not establish accuracy on new farms or devices. Cotton lacked validation examples. The disease model struggled with Maydis leaf blight and rice bacterial leaf blight. Some pest classes had very few test examples. Even unrelated images can receive confident predictions.

## Distribution and attribution

Browsers download the fine-tuned ONNX weights for local inference. Original dataset images are excluded. The reviewed terms for ICAR, IP102 and TorchVision ImageNet initialization leave permission for public redistribution of these derived weights unspecified. The demo is online. Redistribution rights remain unresolved.

See [NOTICE.txt](NOTICE.txt) for citations and third-party terms. This demonstration grants no blanket licence to third-party weights. Its educational purpose does not override applicable terms.

## Rights enquiries

For attribution corrections or rights concerns, identify the affected model or dataset and include supporting references.
