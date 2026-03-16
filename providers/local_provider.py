"""
providers/local_provider.py — Local VLM/LLM dùng HuggingFace models.

Hỗ trợ: Florence-2, Moondream2, Qwen2-VL-2B, MiniCPM-V 2.6, PaliGemma 3B.
Mỗi model có loader + captioner riêng. Thêm model mới = thêm functions + registry entry.
"""
import torch
from PIL import Image

from .base import VLMProvider, LLMProvider
from .model_manager import MODEL_REGISTRY


class LocalProvider(VLMProvider, LLMProvider):
    """
    Provider dùng local model cho cả VLM (captioning) và LLM (text generation).
    Model được load 1 lần, dùng chung cho cả 2 chức năng.
    """

    def __init__(self, model_key: str):
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Model '{model_key}' không có trong registry")

        self._model_key = model_key
        self._info = MODEL_REGISTRY[model_key]
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._dtype = torch.float16 if self._device == "cuda" else torch.float32
        self._model = None
        self._processor = None  # processor hoặc tokenizer tùy model
        self._loaded = False

    def load(self, progress_callback=None):
        """Load model vào memory. Gọi riêng để có thể track progress."""
        loader_name = self._info["loader"]
        loader_fn = _LOADERS.get(loader_name)
        if not loader_fn:
            raise ValueError(f"Loader '{loader_name}' chưa được implement")

        if progress_callback:
            progress_callback(50, f"Đang load {self._info['name']} vào {self._device}...")

        self._model, self._processor = loader_fn(
            self._info["hf_id"], self._device, self._dtype
        )
        self._loaded = True

        if progress_callback:
            progress_callback(100, f"{self._info['name']} sẵn sàng!")

        print(f"[LocalProvider] ✅ Loaded {self._info['name']} on {self._device}")

    # === VLMProvider ===

    def caption(self, image: Image.Image, prompt: str) -> str:
        if not self._loaded:
            raise RuntimeError("Model chưa được load. Gọi load() trước.")

        captioner_fn = _CAPTIONERS.get(self._info["loader"])
        if not captioner_fn:
            return "[Error] Captioner chưa implement cho model này"

        try:
            return captioner_fn(self._model, self._processor, image, prompt, self._device)
        except Exception as e:
            return f"[VLM Error] {e}"

    # === LLMProvider ===

    def generate(self, prompt: str, json_mode: bool = False) -> str:
        if not self._loaded:
            raise RuntimeError("Model chưa được load.")

        if not self._info.get("supports_text_only"):
            raise NotImplementedError(
                f"{self._info['name']} không hỗ trợ text-only generation. "
                "Sẽ dùng keyword detection thay thế."
            )

        generator_fn = _GENERATORS.get(self._info["loader"])
        if not generator_fn:
            raise NotImplementedError(f"Generator chưa implement cho {self._info['loader']}")

        return generator_fn(self._model, self._processor, prompt, self._device)

    def is_ready(self) -> bool:
        return self._loaded

    def get_name(self) -> str:
        return self._info["name"]

    def unload(self):
        """Giải phóng model khỏi memory."""
        if self._model is not None:
            del self._model
            del self._processor
            self._model = None
            self._processor = None
            self._loaded = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[LocalProvider] Unloaded {self._info['name']}")


# ============================================================
# MODEL-SPECIFIC LOADERS
# ============================================================

def _load_florence(hf_id: str, device: str, dtype):
    from transformers import AutoModelForCausalLM, AutoProcessor
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, torch_dtype=dtype, trust_remote_code=True
    ).to(device).eval()
    processor = AutoProcessor.from_pretrained(hf_id, trust_remote_code=True)
    return model, processor


def _load_moondream(hf_id: str, device: str, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, trust_remote_code=True, torch_dtype=dtype,
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    return model, tokenizer


def _load_qwen2vl(hf_id: str, device: str, dtype):
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        hf_id, torch_dtype=dtype,
    ).to(device).eval()
    processor = AutoProcessor.from_pretrained(hf_id)
    return model, processor


def _load_minicpm(hf_id: str, device: str, dtype):
    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(
        hf_id, trust_remote_code=True,
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    return model, tokenizer


def _load_paligemma(hf_id: str, device: str, dtype):
    from transformers import PaliGemmaForConditionalGeneration, AutoProcessor
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        hf_id, torch_dtype=dtype,
    ).to(device).eval()
    processor = AutoProcessor.from_pretrained(hf_id)
    return model, processor


_LOADERS = {
    "florence": _load_florence,
    "moondream": _load_moondream,
    "qwen2vl": _load_qwen2vl,
    "minicpm": _load_minicpm,
    "paligemma": _load_paligemma,
}


# ============================================================
# MODEL-SPECIFIC CAPTIONERS (image → text)
# ============================================================

def _caption_florence(model, processor, image: Image.Image, prompt: str, device: str) -> str:
    """Florence-2 dùng task tokens thay vì free-form prompt."""
    task = "<DETAILED_CAPTION>"
    inputs = processor(text=task, images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        generated = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=512,
            num_beams=3,
        )
    text = processor.batch_decode(generated, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(
        text, task=task, image_size=(image.width, image.height)
    )
    return parsed.get(task, text)


def _caption_moondream(model, tokenizer, image: Image.Image, prompt: str, device: str) -> str:
    """Moondream2 dùng encode_image + answer_question."""
    enc_image = model.encode_image(image).to(device)
    caption = model.answer_question(enc_image, prompt, tokenizer)
    return caption


def _caption_qwen2vl(model, processor, image: Image.Image, prompt: str, device: str) -> str:
    """Qwen2-VL dùng chat template."""
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]}
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # Process inputs
    from qwen_vl_utils import process_vision_info
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=256)
    output = processor.batch_decode(
        generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
    )[0]
    return output


def _caption_minicpm(model, tokenizer, image: Image.Image, prompt: str, device: str) -> str:
    """MiniCPM-V dùng model.chat()."""
    msgs = [{"role": "user", "content": [image, prompt]}]
    answer = model.chat(image=None, msgs=msgs, tokenizer=tokenizer)
    return answer


def _caption_paligemma(model, processor, image: Image.Image, prompt: str, device: str) -> str:
    """PaliGemma dùng task prefix."""
    inputs = processor(text="caption en", images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=256)
    caption = processor.decode(generated[0], skip_special_tokens=True)
    # Bỏ prefix "caption en" nếu có
    if caption.lower().startswith("caption en"):
        caption = caption[len("caption en"):].strip()
    return caption


_CAPTIONERS = {
    "florence": _caption_florence,
    "moondream": _caption_moondream,
    "qwen2vl": _caption_qwen2vl,
    "minicpm": _caption_minicpm,
    "paligemma": _caption_paligemma,
}


# ============================================================
# MODEL-SPECIFIC TEXT GENERATORS (text → text, cho event detection/query)
# Chỉ cho models có supports_text_only = True
# ============================================================

def _generate_qwen2vl(model, processor, prompt: str, device: str) -> str:
    """Qwen2-VL text-only generation."""
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=1024)
    output = processor.batch_decode(
        generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
    )[0]
    return output


def _generate_minicpm(model, tokenizer, prompt: str, device: str) -> str:
    """MiniCPM-V text-only generation."""
    msgs = [{"role": "user", "content": prompt}]
    answer = model.chat(image=None, msgs=msgs, tokenizer=tokenizer)
    return answer


_GENERATORS = {
    "qwen2vl": _generate_qwen2vl,
    "minicpm": _generate_minicpm,
}
