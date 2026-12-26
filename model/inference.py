import os
import json
import torch
import cv2
import subprocess
from model import FineTunedCLIP
from PIL import Image
import math
from timeline import cut_video
from config import DEFAULT_MODEL_PATH


class HighlightGenerator:
    def __init__(self, model_path=DEFAULT_MODEL_PATH, batch_size=32):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = FineTunedCLIP().to(self.device)
        # map_location 兼容 CPU/GPU；weights_only 规避 PyTorch 2.6 默认值变更告警（权重是 state_dict）
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device, weights_only=True)
        )
        self.model.eval()
        self.preprocess = self.model.preprocess
        self.batch_size = batch_size
        # 推理阈值：优先读取与模型同目录的 best_threshold.json，否则回退到 0.5（与训练评估一致）
        self.threshold = self._load_threshold(model_path, default=0.5)

    @staticmethod
    def _load_threshold(model_path, default=0.5):
        thr_path = os.path.join(os.path.dirname(model_path), "best_threshold.json")
        try:
            with open(thr_path, "r", encoding="utf-8") as f:
                return float(json.load(f)["threshold"])
        except (OSError, KeyError, ValueError, TypeError):
            return default

    def detect_shots(self, video_path, threshold=None):
        """按秒采样帧并分批推理，返回被判为射门的秒位列表。"""
        if threshold is None:
            threshold = self.threshold

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0:
            cap.release()
            return []

        shot_times = []
        batch_tensors = []
        batch_secs = []

        def flush():
            if not batch_tensors:
                return
            batch = torch.stack(batch_tensors).to(self.device)
            with torch.no_grad():
                logits = self.model(batch).squeeze(-1)
                probs = torch.sigmoid(logits)
            for sec, p in zip(batch_secs, probs.tolist()):
                if p >= threshold:
                    shot_times.append(sec)
            batch_tensors.clear()
            batch_secs.clear()

        for sec in range(0, math.ceil(total_frames / fps), 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
            ret, frame = cap.read()
            if not ret:
                break

            # 预处理（攒批，统一上 GPU 做一次前向）
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            batch_tensors.append(self.preprocess(Image.fromarray(frame)))
            batch_secs.append(sec)

            if len(batch_tensors) >= self.batch_size:
                flush()

        flush()
        cap.release()
        return sorted(shot_times)


    def generate_highlight(self, video_path, shot_times, output_path, clip_duration=5.0):
        return cut_video(video_path, shot_times, output_path, clip_duration)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("output")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    generator = HighlightGenerator(args.model)
    shots = generator.detect_shots(args.video)
    if not shots:
        raise SystemExit("No shots detected")
    generator.generate_highlight(args.video, shots, args.output)
