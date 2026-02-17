import json
import os
from torch.utils.data import Dataset
from PIL import Image


class DisasterDataset(Dataset):

    def __init__(self, json_path, processor):
        with open(json_path, "r") as f:
            self.samples = json.load(f)

        self.processor = processor
        self.base_dir = "data"   # root folder for images

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        sample = self.samples[idx]

        # ---------- FIX PATHS ----------
        pre_path = os.path.join(
            self.base_dir,
            sample["pre_image_path"]
        )

        post_path = os.path.join(
            self.base_dir,
            sample["post_image_path"]
        )

        pre_img = Image.open(pre_path).convert("RGB")
        post_img = Image.open(post_path).convert("RGB")

        # ---------- HANDLE PROMPT ----------
        # prompts is a list → take first instruction
        instruction_text = sample["prompts"][0]

        # ---------- PAPER-STYLE INSTRUCTION ----------
        instruction = (
            f"Task: {sample['task']}\n"
            f"Image Type: {sample['post_image_type']}\n"
            f"Instruction: {instruction_text}"
        )

        # ---------- PROCESS INPUT ----------
        model_inputs = self.processor(
            text=instruction,
            images=post_img,
            return_tensors="pt"
        )

        # ---------- LABELS ----------
        labels = self.processor.tokenizer(
            sample["training_answer"],
            return_tensors="pt",
            truncation=True
        ).input_ids[0]

        model_inputs["labels"] = labels

        return {k: v.squeeze(0) for k, v in model_inputs.items()}
