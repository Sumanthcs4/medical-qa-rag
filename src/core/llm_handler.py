import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    pipeline,
    BitsAndBytesConfig
)
from peft import PeftModel
from langchain_community.llms import HuggingFacePipeline

from src.config.settings import (
    USE_SMALL_MODEL,
    SMALL_MODEL_NAME,
    FINE_TUNED_MODEL_DIR
)

_llm_instance = None


def get_llm():
    """
    DEV  -> TinyLlama (fast)
    PROD -> Llama2 7B + LoRA (8bit + offload)

    Controlled ONLY by USE_SMALL_MODEL.
    No settings changes required.
    """

    global _llm_instance

    if _llm_instance:
        return _llm_instance

    # =================================================
    # 🚀 DEV MODE (Tiny model)
    # =================================================
    if USE_SMALL_MODEL:
        print("🚀 DEV MODE → Loading TinyLlama")

        tokenizer = AutoTokenizer.from_pretrained(SMALL_MODEL_NAME)

        model = AutoModelForCausalLM.from_pretrained(
            SMALL_MODEL_NAME,
            device_map="auto"
        )

    # =================================================
    # 🔥 PROD MODE (7B + your LoRA adapter)
    # =================================================
    else:
        print("🔥 PROD MODE → Loading Llama2 7B (8bit + offload)")

        tokenizer = AutoTokenizer.from_pretrained(FINE_TUNED_MODEL_DIR)

        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_enable_fp32_cpu_offload=True
        )

        # ✅ hardcoded base model here (no settings dependency)
        base_model = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-2-7b-hf",
            quantization_config=bnb_config,
            device_map="auto",
            max_memory={0: "3.2GB", "cpu": "16GB"}
        )

        base_model.resize_token_embeddings(len(tokenizer))

        model = PeftModel.from_pretrained(
            base_model,
            FINE_TUNED_MODEL_DIR
        )

    # =================================================
    # shared pipeline
    # =================================================
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=40,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id
    )

    _llm_instance = HuggingFacePipeline(pipeline=pipe)

    return _llm_instance
