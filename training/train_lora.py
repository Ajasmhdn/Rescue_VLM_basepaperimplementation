import yaml
import torch
from torch.utils.data import DataLoader
from transformers import AdamW

from datasets.disaster_dataset import DisasterDataset
from models.load_model import load_model

# ---- Load config ----
config = yaml.safe_load(open("configs/train_config.yaml"))

# ---- Load model ----
model, processor = load_model()
model.train()

# ---- Dataset ----
dataset = DisasterDataset(config["train_json"], processor)

loader = DataLoader(
    dataset,
    batch_size=config["batch_size"],
    shuffle=True
)

optimizer = AdamW(
    model.parameters(),
    lr=float(config["learning_rate"])
)

device = "cuda"

# ---- Training loop ----
for epoch in range(config["epochs"]):

    print(f"\nEpoch {epoch+1}")

    for step, batch in enumerate(loader):

        batch = {k: v.to(device) for k, v in batch.items()}

        outputs = model(**batch)
        loss = outputs.loss

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if step % 1 == 0:
            print(f"Step {step} | Loss: {loss.item():.4f}")

# ---- Save LoRA adapter ----
model.save_pretrained(config["save_dir"])

print("✅ Training Finished")
