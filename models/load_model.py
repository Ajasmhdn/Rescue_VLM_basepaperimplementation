import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
from peft import LoraConfig, get_peft_model

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

def load_model():

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    model = AutoModelForVision2Seq.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    # Freeze vision encoder (paper strategy)
    for name, param in model.named_parameters():
        if "vision" in name:
            param.requires_grad = False

    # LoRA configuration (paper Appendix B)
    lora_config = LoraConfig(
        r=64,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"]
    )

    model = get_peft_model(model, lora_config)

    model.print_trainable_parameters()

    return model, processor