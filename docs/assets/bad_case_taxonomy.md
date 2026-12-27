# VisionSleuth Tier 3 v1.0 Bad-Case Taxonomy & v1.1 Iteration Report

Total failures analyzed across all 391 locked items (`tier3_full_hybrid` v1.0, `0` runtime errors): **26 / 391**.

## 1. Failure Category Distribution (v1.0)

| Category | Count | Share | Example IDs |
| :--- | ---: | ---: | :--- |
| `early_stop` | 10 | 38.5% | `138`, `159`, `27`, `37`, `4`, `82`, `countbench_0000`, `countbench_0033`, `coun |
| `ocr_error` | 5 | 19.2% | `hr_bench_0001`, `hr_bench_0028`, `hr_bench_0080`, `hr_bench_0082`, `hr_bench_00 |
| `counting_error` | 4 | 15.4% | `countbench_0003`, `countbench_0009`, `countbench_0066`, `countbench_0094` |
| `planning_drift` | 3 | 11.5% | `116`, `142`, `55` |
| `grounding_miss` | 3 | 11.5% | `31`, `57`, `72` |
| `sandbox_bug` | 1 | 3.8% | `countbench_0030` |

## 2. Targeted v1.0 -> v1.1 Engineering Fixes (Zero Dataset Leakage)

1. **Anti-early-stop verification rule** (`src/vision_sleuth/agent/prompts.py`): requires at least one `crop_and_zoom` (or `detect_objects` + `crop_and_zoom`) before answering about small objects, fine attributes, text, or spatial relations from the 768px overview.
2. **Counting discipline** (`src/vision_sleuth/agent/prompts.py`): steers counting tasks to `detect_objects(..., overlay_som=True)` with Set-of-Mark visual verification rather than blind OpenCV thresholding / `connectedComponents` scripts in `run_python_sandbox`.
3. **Graceful error-cutoff synthesis** (`src/vision_sleuth/agent/state_machine.py`): attempts a single tool-less final synthesis call when `consecutive_tool_errors` triggers with no accumulated answer.

## 3. Exact Before / After Comparison (`v1.0 -> v1.1`, Identical SHA256 Manifests)

| Benchmark | Tier 3 v1.0 | Tier 3 v1.1 | Delta (pp) |
| :--- | ---: | ---: | ---: |
| `vstar_bench` (191) | 93.72% | 90.58% | -3.14 |
| `countbench` (100) | 91.00% | 94.00% | +3.00 |
| `hr_bench` (100) | 95.00% | 95.00% | +0.00 |
| **Overall Micro (391)** | **93.35%** | **92.58%** | **-0.77** |
| **Overall Macro** | **93.24%** | **93.19%** | **-0.05** |

## 4. Full v1.0 Failure Log

| Benchmark | Item ID | Category | Pred | Ref | Steps | Diagnosis |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| `vstar_bench` | `116` | `planning_drift` | `B` | `A` | 7 | Cropped/processed without resolving target attribute (tools=['crop_and_zoom', 'enhance_contrast', 'crop_and_zoom', 'run_python_sandbox', 'submit_answer']) |
| `vstar_bench` | `138` | `early_stop` | `B` | `A` | 2 | Answered from 768px overview with no visual tool calls (stop=concluded) |
| `vstar_bench` | `142` | `planning_drift` | `A` | `B` | 7 | Cropped/processed without resolving target attribute (tools=['crop_and_zoom', 'run_python_sandbox', 'run_python_sandbox', 'run_python_sandbox', 'submit_answer']) |
| `vstar_bench` | `159` | `early_stop` | `B` | `A` | 2 | Answered from 768px overview with no visual tool calls (stop=concluded) |
| `vstar_bench` | `27` | `early_stop` | `D` | `B` | 2 | Answered from 768px overview with no visual tool calls (stop=concluded) |
| `vstar_bench` | `31` | `grounding_miss` | `B` | `C` | 6 | Detection present but wrong final selection (tools=['detect_objects', 'read_text', 'crop_and_zoom', 'submit_answer']) |
| `vstar_bench` | `37` | `early_stop` | `D` | `C` | 2 | Answered from 768px overview with no visual tool calls (stop=concluded) |
| `vstar_bench` | `4` | `early_stop` | `A` | `C` | 2 | Answered from 768px overview with no visual tool calls (stop=concluded) |
| `vstar_bench` | `55` | `planning_drift` | `A` | `D` | 4 | Cropped/processed without resolving target attribute (tools=['crop_and_zoom']) |
| `vstar_bench` | `57` | `grounding_miss` | `D` | `C` | 4 | Detection present but wrong final selection (tools=['detect_objects', 'submit_answer']) |
| `vstar_bench` | `72` | `grounding_miss` | `D` | `C` | 5 | Detection present but wrong final selection (tools=['detect_objects', 'crop_and_zoom', 'submit_answer']) |
| `vstar_bench` | `82` | `early_stop` | `B` | `D` | 2 | Answered from 768px overview with no visual tool calls (stop=concluded) |
| `countbench` | `countbench_0000` | `early_stop` | `9` | `10` | 2 | Answered from 768px overview with no visual tool calls (stop=concluded) |
| `countbench` | `countbench_0003` | `counting_error` | `24` | `8` | 6 | Blind sandbox thresholding/counting without detect_objects (tools=['run_python_sandbox', 'run_python_sandbox', 'run_python_sandbox', 'submit_answer']) |
| `countbench` | `countbench_0009` | `counting_error` | `8` | `9` | 6 | Blind sandbox thresholding/counting without detect_objects (tools=['run_python_sandbox', 'crop_and_zoom', 'run_python_sandbox', 'submit_answer']) |
| `countbench` | `countbench_0030` | `sandbox_bug` | `Unable to complete investigation before ` | `2` | 6 | Aborted on consecutive tool errors (tools=['run_python_sandbox', 'run_python_sandbox', 'run_python_sandbox']) |
| `countbench` | `countbench_0033` | `early_stop` | `15` | `5` | 2 | Answered from 768px overview with no visual tool calls (stop=concluded) |
| `countbench` | `countbench_0052` | `early_stop` | `13` | `10` | 2 | Answered from 768px overview with no visual tool calls (stop=concluded) |
| `countbench` | `countbench_0066` | `counting_error` | `12` | `6` | 7 | Blind sandbox thresholding/counting without detect_objects (tools=['run_python_sandbox', 'run_python_sandbox', 'crop_and_zoom', 'run_python_sandbox', 'submit_answer']) |
| `countbench` | `countbench_0067` | `early_stop` | `12` | `10` | 2 | Answered from 768px overview with no visual tool calls (stop=concluded) |
| `countbench` | `countbench_0094` | `counting_error` | `7` | `6` | 5 | Blind sandbox thresholding/counting without detect_objects (tools=['run_python_sandbox', 'crop_and_zoom', 'submit_answer']) |
| `hr_bench` | `hr_bench_0001` | `ocr_error` | `Frieng` | `FRIEND` | 4 | OCR/transcription mismatch pred='Frieng' vs ref='FRIEND' |
| `hr_bench` | `hr_bench_0028` | `ocr_error` | `Ula` | `zula` | 7 | OCR/transcription mismatch pred='Ula' vs ref='zula' |
| `hr_bench` | `hr_bench_0080` | `ocr_error` | `Gasp` | `Crisp` | 10 | OCR/transcription mismatch pred='Gasp' vs ref='Crisp' |
| `hr_bench` | `hr_bench_0082` | `ocr_error` | `Kind` | `KiDS` | 4 | OCR/transcription mismatch pred='Kind' vs ref='KiDS' |
| `hr_bench` | `hr_bench_0093` | `ocr_error` | `CORONADO` | `CORONAD` | 4 | OCR/transcription mismatch pred='CORONADO' vs ref='CORONAD' |
