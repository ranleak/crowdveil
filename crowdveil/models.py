"""Detector / embedding model wrappers (GPU-side).

Importable without torch/cv2 — heavy imports happen inside constructors so
CPU-only dev machines can still import downstream modules.
"""

from __future__ import annotations

from pathlib import Path


class YuNetDetector:
    """Thin wrapper over cv2.FaceDetectorYN (YuNet, MIT-licensed model)."""

    def __init__(self, model_path: str | Path, input_size=(640, 640)):
        import cv2

        self._cv2 = cv2
        self.model_hint = str(model_path)
        self.detector = cv2.FaceDetectorYN.create(str(model_path), "", (input_size[0], input_size[1]))

    def detect(self, frame, threshold: float = 0.6) -> list[dict]:
        """Return [{'box': (x,y,w,h), 'confidence': float}, ...]."""

        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        ret, faces = self.detector.detect(frame)
        if faces is None or len(faces) == 0:
            return []
        out: list[dict] = []
        for f in faces:
            x, y, bw, bh = f[0], f[1], f[2], f[3]
            conf = float(f[-1]) if f[-1] is not None and f[-1] > 1e-3 else 1.0
            if conf < threshold:
                continue
            out.append(
                {
                    "box": (int(max(0, x)), int(max(0, y)), int(max(1, bw)), int(max(1, bh))),
                    "confidence": conf,
                }
            )
        return out


class EmbeddingModel:
    """Batched 512-D face embeddings (facenet-pytorch InceptionResnetV1)."""

    def __init__(self, weights_path: str | Path, device: str = "cuda"):
        import torch
        from facenet_pytorch import InceptionResnetV1

        self.torch = torch
        self.device = device
        model = InceptionResnetV1(pretrained=None)
        state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
        model.eval()
        if device.startswith("cuda"):
            model = model.half()
        model.to(device)
        self.model = model

    def embed(self, crops_rgb: list) -> list[list[float]]:
        import cv2
        import numpy as np

        if not crops_rgb:
            return []
        torch = self.torch
        tensors = []
        for crop in crops_rgb:
            if crop is None or len(crop) == 0:
                tensors.append(None)
                continue
            arr = crop
            if arr.shape[:2] != (112, 112):
                arr = cv2.resize(arr, (112, 112), interpolation=cv2.INTER_LINEAR)
            norm = (arr.astype(np.float32) - 127.5) / 127.5
            t = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0)
            tensors.append(t)

        valid = [t for t in tensors if t is not None]
        if not valid:
            return [None] * len(crops_rgb)

        batch = torch.cat(valid, dim=0)
        if self.device.startswith("cuda"):
            batch = batch.to(self.device)
            if self.device.startswith("cuda"):
                batch = batch.half()
        with torch.inference_mode():
            emb = self.model(batch)
        emb = torch.nn.functional.normalize(emb, dim=1)
        emb_np = emb.float().cpu().numpy().tolist()

        out: list[list[float]] = []
        cursor = 0
        for crop in crops_rgb:
            if crop is None:
                out.append([])
            else:
                out.append(emb_np[cursor])
                cursor += 1
        return out
