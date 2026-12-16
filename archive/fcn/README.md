# Archived legacy FCN stack

This directory keeps the pre-DETR YOLO26/FCN implementation for provenance. The active code is the NuLite-DETR model under `raycasted/model/`. Do not import from `archive/fcn/` in active code.

## Contents

- `raycasted/model/blocks/head.py` — `RayCastDetect` polygon head and `RayRefinementBlock`
- `raycasted/model/blocks/dcn.py`, `dcn_blocks.py` — DCNv2 head blocks
- `raycasted/model/blocks/resoconv.py` — wavelet downsampling blocks
- `raycasted/model/blocks/yolo11_fpn.py` — YOLO11-FPN backbone alternative
- `raycasted/model/builder.py`, `head.py`, `loss.py`, `tal.py`, `predict.py`, `register.py` — legacy model construction, loss, assigner, predictor, and Ultralytics registration
- `raycasted/model/nulite_model.py` — `NuLiteRayCastModel` (FCN head over NuLite)
- `raycasted/export/dcn_strip.py`, `onnx_export.py`, `postprocess.py` — FCN export and ONNX post-processing helpers
- `raycasted/evals/{eval_onnx,eval_jetson,visual_inference,visualize_predictions}.py` — FCN-era evaluation and visualization scripts
- `raycasted/deploy/gradio/` — legacy Gradio inference wrapper
- `raycasted/cfg/yolo26*.yaml` — YOLO26 model configurations
- `main/pannuke-{l,m,n}.yaml` — legacy recipes without `architecture: nulite_detr`
- `tests/phase_4`, `phase_5`, `phase_6`, `phase_7`, `phase_8`, `phase_9`, `phase_11`, and legacy `phase_10` tests — tests for the archived stack

## History

The code was moved out of `raycasted/` on the `cleanup` branch after the mechanism audit. Git history before that branch contains the complete original layout.
