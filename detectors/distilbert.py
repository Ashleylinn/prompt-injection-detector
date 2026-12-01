"""Fine-tuned DistilBERT detector (lab only; not shipped in the demo image).

Loading rules:
* only from the local folder models/distilbert_final (local_files_only=True,
  so nothing is downloaded from the Hugging Face Hub);
* weights only from model.safetensors (use_safetensors=True), never from a
  pickle-based .bin file. training_args.bin in that folder is never read.
"""

from pathlib import Path

from detectors.base import INJECTION, REPO_ROOT, require_inside_repo

DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "distilbert_final"

# Same truncation length as training (MAX_LENGTH in the notebook). Text past
# 256 tokens is never seen by the model; this is a known limitation for long
# emails with an injection near the end.
MAX_LENGTH = 256


class DistilBertDetector:
    name = "distilbert"

    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR, device: str = "cpu"):
        # Imported here, not at module level, so `import detectors` works
        # without torch/transformers installed.
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = require_inside_repo(model_dir)
        self._torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True
        )
        self.model.to(device)
        self.model.eval()  # turn off dropout so scores are deterministic

        # config.json maps 0 -> "Benign", 1 -> "Direct Injection". Check that
        # the saved model agrees with the 0/1 convention used everywhere else.
        if self.model.config.id2label.get(INJECTION, "").lower() == "benign":
            raise ValueError("Unexpected label mapping in the saved DistilBERT config.")

    def scan(self, text: str) -> tuple[int, float]:
        torch = self._torch
        inputs = self.tokenizer(
            text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1)
        label = int(torch.argmax(probs).item())
        score = float(probs[INJECTION].item())
        return label, score
