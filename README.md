# Cone / Barrier / Stop-Sign Detection with Distance Estimation

A YOLOv8 detector for traffic cones, barriers and stop signs, with distance estimated from
pinhole geometry, and measurements of how far model optimization gets on a laptop CPU and GPU.

![Annotated detections (left: YOLOv8s FP32, right: YOLOv8s INT8)](results/examples/nu_n013-2018-08-02-15-07-28+0800__CAM_BACK_RIGHT__1533194062178054.jpg)

## Summary

- **Detection:** YOLOv8s reaches mAP50 0.792 / mAP50-95 0.540 on 3 classes.
- **Distance:** `d = f_px * H_real / h_px`, using each camera's real intrinsics.
- **Speed:** YOLOv8n is 2.05x faster on CPU (47.9 vs 23.4 FPS) for 0.041 lower mAP50.
  ONNX Runtime and 30% pruning did not speed up this CPU or GPU.
- **Also explored:** a stereo disparity-depth derivation and Lucas-Kanade cone tracking.

## 1. Data

BDD100K was the first choice but it cannot be used on its own: it has no cone or barrier class, and stop signs are\
lumped into "traffic sign". I merged two sources into `0 cone`, `1 barrier`, `2 stop_sign`:

- **nuImages**: `trafficcone` and `barrier`, official train/val split, randomly capped to
  8,000 train and 1,500 val images. Provides per-camera intrinsics.
- **COCO 2017**: `stop sign` images.

Train: 9,584 images (24,624 cone, 25,211 barrier, 1,794 stop-sign boxes).
Val: 1,719 images (4,706 cone, 5,111 barrier, 264 stop-sign boxes).

## 2. Detection

YOLOv8 (COCO-pretrained), fine-tuned 30 epochs:

| Model | Params | GFLOPs | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLOv8s | 11.1M | 28.4 | 0.792 | 0.540 |
| YOLOv8n | 3.1M | 8.6 | 0.750 | 0.503 |

YOLOv8s per class (mAP50): cone 0.800, barrier 0.732, stop sign 0.843.

## 3. Distance estimation

    d = f_px * H_real / h_px

`f_px` is `fy` from the nuImages calibration, `H_real` an assumed real height (cone 0.70 m,
stop sign 0.75 m, barrier 1.0 m), `h_px` the box height in pixels.

Worked example (CAM_BACK frame, fy = 868.17 px): a barrier with a 52 px box gives
868.17 * 1.0 / 52 = 16.7 m, matching the printed label. Error grows for small boxes: one pixel
of box height is worth about 1.8 m at a 22 px box (39 m away) but about 0.3 m at 52 px (17 m).

Focal length differs by camera (about 1270 px front, 868 px for the CAM_BACK frames checked),
so intrinsics are read per image. COCO images have none and use an assumed 65 degree FOV.
For a cone or barrier cut off at the top of the image, a ground-plane fallback
`d = f_px * h_cam / (y_bottom - c_y)` with an assumed `h_cam` = 1.5 m is used.

nuImages has no ground-truth distances, so I verified distances only by recomputing labels by
hand and checking that nearer objects get smaller values.

![Front camera](results/examples/compare_2.jpg)
![Front-right camera](results/examples/compare_3.jpg)

## 4. Optimization and further experiments

### 4.1 ONNX conversion and pruning

I wanted to see whether changes that don't need retraining could make YOLOv8s cheaper to
run. Everything below uses the same trained weights, batch 1, 200 val frames, end to end
(resize + inference + NMS). CPU: Ryzen 7 6800H. GPU: RTX 3070 Ti Laptop.
`s` = YOLOv8s, `n` = YOLOv8n.

| Run | Device | ms/img | FPS | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| s_fp32_gpu | GPU | 7.06 | 141.6 | 0.791 | 0.541 |
| s_fp16_gpu | GPU | 7.49 | 133.5 | 0.792 | 0.540 |
| n_fp32_gpu | GPU | 7.17 | 139.5 | 0.750 | 0.504 |
| s_pruned30_gpu | GPU | 7.47 | 133.8 | 0.790 | 0.541 |
| s_fp32_cpu | CPU | 42.80 | 23.4 | 0.791 | 0.542 |
| n_fp32_cpu | CPU | 20.90 | 47.9 | 0.750 | 0.505 |
| s_pruned30_cpu | CPU | 44.75 | 22.3 | 0.790 | 0.541 |
| s_onnx_fp32_cpu | CPU | 61.62 | 16.2 | 0.793 | 0.543 |

Benchmark rows are re-validated at batch 1 and differ from the training-time numbers in
section 2 by up to 0.001.

**Baselines.** A smaller model helps on CPU: `n` is 2.05x faster than `s` for 0.041 lower
mAP50. On GPU, neither FP16 nor `n` gave a speedup at batch 1 (about 134 to 142 FPS for all
three).

**ONNX conversion.** I exported YOLOv8s to ONNX (opset 17, 640 px) and ran it with ONNX
Runtime's CPU provider, to check whether a runtime separate from PyTorch would be faster on
this CPU. It was not: 16.2 FPS against 23.4 FPS in PyTorch, with the same accuracy (mAP50
0.793 vs 0.791).

**Pruning.** The GPU didn’t get anything out of FP16 or the smaller model, while the CPU gain from `n` was obtained with a different, smaller model. I did some pruning to find out if the trained YOLOv8s had superfluous weights. I zeroed out 30% of the convolutional layer weights by L1 magnitude (45 convolutional layers, 2,700,547 out of 9,001,824 weights, head of detection kept intact),
without any subsequent fine-tuning. The accuracy remained the same (mAP50 0.790 vs 0.791, mAP50-95 0.541 vs 0.541), but the speed hasn’t been improved either (133.8 vs 141.6 FPS on GPU, 22.3 vs 23.4 FPS on CPU).
The pruned weights are simply zeroed out; the model keeps multiplying by them. The actual improvement requires more advanced techniques like structured pruning (removing entire channels) or sparsity of the kernels.

### 4.2 Depth from stereo (derivation)

For rectified cameras with focal length f (px) and baseline B, a point projects to
`x_left = f*X/Z` and `x_right = f*(X-B)/Z`, so disparity `d = x_left - x_right = f*B/Z` and
`Z = f*B/d`. Example: f = 1000 px, B = 0.12 m, d = 24 px gives Z = 1000 * 0.12 / 24 = 5.0 m.
Depth error is `Z^2 / (f*B)` per pixel of disparity (25 / 120 = 0.21 m at Z = 5 m), growing
with Z squared. This is a derivation only: as far as I know nuImages has no calibrated stereo
pairs, so I did not run it on data.

### 4.3 Tracking cones with optical flow

I applied the Lucas-Kanade optical flow (window size 31 px, 4 pyramid layers, forward-backward
check) to unlabeled nuImages sweep frames captured 0.5 seconds apart. For every cone identified
by YOLOv8s, I choose points within its bounding box and trace them in the following frame.
The box is then translated by the median offset of these points. In 10 subsequent frame
pairs of one sequence, there were 46 detections and 31 cones could be tracked. Among those
31 cones, 24 (77%) were matched with a detection in the next frame (IoU of at least 0.3;
median IoU 0.73, median displacement 28.5 px). This means only the agreement of tracking
and detection, not accuracy of tracking relative to ground truth, and was done in one single
sequence.

![Cone tracking: orange = detections in next frame, green = tracked box](results/optical_flow/n008-2018-09-18-14-18-33-0400__CAM_FRONT__pair00.jpg)
![Cone tracking, second pair](results/optical_flow/n008-2018-09-18-14-18-33-0400__CAM_FRONT__pair06.jpg)

## 5. Limitations and possible next steps

Limitations:
- **Label noise:** nuImages does not label stop signs and COCO does not label cones or
  barriers, so each source teaches the model that the other's classes are background.
- **Imbalance:** stop signs are 3.5% of training boxes (1,794 of 51,629).
- **Stop-sign validation is COCO-only** (219 images), so it does not measure driving scenes.
- **Distances are unverified** against ground truth, and assumed real heights vary in practice.
- **Optical flow** was tested on one scene, and the GPU result at batch 1 was not profiled.

Possible next steps: structured pruning, fine-tuning after pruning, a ground-plane
homography for a bird's-eye view, and re-labeling missing classes with pseudo-labels.

## 6. Reproduce

Python 3.12 venv, repo root: `uv pip install -r requirements.txt`

    python src/prepare_coco_stop.py --max-train 0
    python src/prepare_nuimages.py      # nuImages metadata/samples folders, see --help
    python src/merge_data.py
    yolo detect train model=yolov8s.pt data=configs/data.yaml epochs=30 imgsz=640 batch=16 device=0 project=runs name=baseline_s
    yolo export model=<s weights>.pt format=onnx imgsz=640 opset=17
    python src/prune.py --src <s weights>.pt --dst <pruned>.pt --amount 0.3
    python src/annotate.py --weights <weights> --source <images> --out <dir>
    python src/benchmark.py --model <weights> --label <name> --device 0 --map
    python src/list_sweeps.py && python src/track_flow.py

Datasets, weights and runs are not committed. nuImages needs a free registration at
nuscenes.org and has its own license terms.