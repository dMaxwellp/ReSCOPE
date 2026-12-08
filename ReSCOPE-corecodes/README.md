# ReSCOPE

ReSCOPE adapts forward-looking sonar target recognition online by updating an input prompt for each incoming frame while keeping the segmentation network frozen. This reviewer release provides the core adaptation and source calibration code, along with six sample sonar frames collected by an AUV in an enclosed pool.

- `rescope.py` implements reference-consistent measurement, persistent–local fusion and frame-by-frame prediction.
- `source_calibration.py` estimates the fusion scales from source images at a fixed adaptation step size.
- `samples/` contains six input-only example frames from distinct episodes of the paper's closed-pool dataset, at their original image dimensions.

The code uses PyTorch. To use it with your own model, supply a trained binary segmentation network with affine `BatchNorm2d` layers in `model.encoder` and a spatial logits output with one or two channels. Convert input frames to RGB, resize to 480 × 480 with bilinear interpolation, scale to [0, 1], and apply ImageNet channel normalization. Keep each tensor at `[1, 3, 480, 480]` on the same device as the model. The measurement wrapper replaces the supplied model's encoder BN layers, so pass a dedicated source model instance.

```python
from rescope import ReSCOPE, ReferenceConsistentMeasurement
from source_calibration import calibrate_from_source

# Supply your trained source model and normalized source/target frame tensors.
rcm = ReferenceConsistentMeasurement(source_model)
calibration = calibrate_from_source(rcm, source_frames, eta=0.03)
adapter = ReSCOPE(rcm, calibration, eta=0.03)

adapter.reset()  # At the beginning of each independent target stream.
for frame in target_frames:
    foreground_probability = adapter.step(frame)[0, 1]
```

The paper uses 32 source images for calibration and 48 prompt coordinates. Pass the same calibration and step size to inference, and call `step` outside `torch.inference_mode()` so it can compute the prompt gradient. This release is a code reference and sample gallery. Running sonar inference requires a separate trained source checkpoint, and the example above additionally requires source frames to compute calibration.

The Fourier prompt and normalization-moment alignment build on [VPTTA (Chen et al., CVPR 2024)](https://github.com/Chen-Ziyang/VPTTA). Its MIT notice is included in `LICENSE-VPTTA`.
