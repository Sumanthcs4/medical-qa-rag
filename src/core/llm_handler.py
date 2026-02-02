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
    FINE_TUNED_MODEL_DIR,
    FORCE_CPU      # ⭐ NEW
)

_llm_instance = None


def get_llm():
    """
    Modes:

    USE_SMALL_MODEL=True   → tiny model
    FORCE_CPU=True        → 7B CPU
    GPU available         → 7B quantized
    fallback              → CPU

    Zero code changes needed for deployment.
    """

    global _llm_instance

    if _llm_instance:
        return _llm_instance

    HAS_GPU = torch.cuda.is_available()

    # =================================================
    # 🚀 DEV MODE
    # =================================================
    if USE_SMALL_MODEL:
        print("🚀 DEV MODE → Small model")

        tokenizer = AutoTokenizer.from_pretrained(SMALL_MODEL_NAME)

        model = AutoModelForCausalLM.from_pretrained(
            SMALL_MODEL_NAME,
            device_map="auto"
        )

    # =================================================
    # 🖥️ FORCE CPU (manual override)
    # =================================================
    elif FORCE_CPU:
        print("🖥️ FORCE CPU → 7B fp16")

        tokenizer = AutoTokenizer.from_pretrained(FINE_TUNED_MODEL_DIR)

        base_model = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-2-7b-hf",
            device_map="cpu",
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True
        )
        base_model.resize_token_embeddings(len(tokenizer))

        model = PeftModel.from_pretrained(base_model, FINE_TUNED_MODEL_DIR)

    # =================================================
    # 🔥 GPU MODE (quantized)
    # =================================================
    elif HAS_GPU:
        print("🔥 GPU MODE → quantized 7B")

        tokenizer = AutoTokenizer.from_pretrained(FINE_TUNED_MODEL_DIR)

        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_enable_fp32_cpu_offload=True
        )

        base_model = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-2-7b-hf",
            quantization_config=bnb_config,
            device_map="auto"
        )
        base_model.resize_token_embeddings(len(tokenizer))

        model = PeftModel.from_pretrained(base_model, FINE_TUNED_MODEL_DIR)

    # =================================================
    # fallback safety
    # =================================================
    else:
        print("🖥️ Fallback CPU → 7B fp16")

        tokenizer = AutoTokenizer.from_pretrained(FINE_TUNED_MODEL_DIR)

        base_model = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-2-7b-hf",
            device_map="cpu",
            torch_dtype=torch.float16
        )
        base_model.resize_token_embeddings(len(tokenizer))

        model = PeftModel.from_pretrained(base_model, FINE_TUNED_MODEL_DIR)

    # =================================================
    # ⚡ FAST PIPELINE
    # =================================================
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=25,           # ⭐ faster for CPU
        do_sample=False,
        use_cache=True,
        return_full_text=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id
    )

    _llm_instance = HuggingFacePipeline(pipeline=pipe)

    return _llm_instance
