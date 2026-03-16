"""
providers/model_manager.py — Quản lý download và cache local models.
"""
import os
import shutil
from pathlib import Path

# Registry tất cả local models được hỗ trợ
MODEL_REGISTRY = {
    "florence-2": {
        "name": "Florence-2 (Base)",
        "hf_id": "microsoft/Florence-2-base",
        "size": "0.23B",
        "vram": "~1GB",
        "loader": "florence",
        "supports_text_only": False,
    },
    "moondream2": {
        "name": "Moondream2 (1.8B)",
        "hf_id": "vikhyatk/moondream2",
        "size": "1.8B",
        "vram": "~4GB",
        "loader": "moondream",
        "supports_text_only": False,
    },
    "qwen2-vl-2b": {
        "name": "Qwen2-VL 2B Instruct",
        "hf_id": "Qwen/Qwen2-VL-2B-Instruct",
        "size": "2B",
        "vram": "~5GB",
        "loader": "qwen2vl",
        "supports_text_only": True,
    },
    "minicpm-v-2.6-int4": {
        "name": "MiniCPM-V 2.6 (Int4)",
        "hf_id": "openbmb/MiniCPM-V-2_6-int4",
        "size": "2.6B",
        "vram": "~4GB",
        "loader": "minicpm",
        "supports_text_only": True,
    },
    "paligemma-3b": {
        "name": "PaliGemma (3B)",
        "hf_id": "google/paligemma-3b-pt-224",
        "size": "3B",
        "vram": "~6GB",
        "loader": "paligemma",
        "supports_text_only": False,
    },
}


class ModelManager:
    """Quản lý download, cache, và trạng thái local models."""

    @staticmethod
    def list_models() -> list[dict]:
        """Trả về danh sách models + trạng thái download."""
        result = []
        for key, info in MODEL_REGISTRY.items():
            result.append({
                "id": key,
                "name": info["name"],
                "size": info["size"],
                "vram": info["vram"],
                "supports_text_only": info["supports_text_only"],
                "downloaded": ModelManager.is_downloaded(key),
            })
        return result

    @staticmethod
    def is_downloaded(model_key: str) -> bool:
        """Kiểm tra toàn bộ model weights đã tải về HuggingFace cache chưa."""
        if model_key not in MODEL_REGISTRY:
            return False
        hf_id = MODEL_REGISTRY[model_key]["hf_id"]
        try:
            from huggingface_hub import snapshot_download
            # local_files_only=True sẽ ném lỗi nếu thiếu bất kì file weights/config nào
            snapshot_download(repo_id=hf_id, local_files_only=True)
            return True
        except Exception:
            return False

    @staticmethod
    def download_model(model_key: str, progress_callback=None) -> bool:
        """
        Tải model về HuggingFace cache.

        Args:
            model_key: Key trong MODEL_REGISTRY
            progress_callback: callable(percent: float, message: str)

        Returns:
            True nếu tải thành công
        """
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Model '{model_key}' không tồn tại trong registry")

        info = MODEL_REGISTRY[model_key]
        hf_id = info["hf_id"]

        if progress_callback:
            progress_callback(0, f"Bắt đầu tải {info['name']}...")

        try:
            from huggingface_hub import snapshot_download

            # snapshot_download tải toàn bộ repo về cache
            snapshot_download(
                repo_id=hf_id,
                local_dir=None,  # Dùng HF cache mặc định
            )

            if progress_callback:
                progress_callback(100, f"Đã tải xong {info['name']}!")

            return True
        except Exception as e:
            if progress_callback:
                progress_callback(-1, f"Lỗi tải {info['name']}: {e}")
            raise

    @staticmethod
    def get_gpu_info() -> dict:
        """Thông tin GPU (CUDA available, tên GPU, VRAM).
        Ưu tiên dùng torch, fallback sang nvidia-smi."""
        info = {"cuda_available": False, "gpu_name": "", "vram_gb": 0, "torch_installed": False}

        # Cách 1: Dùng torch (chính xác nhất)
        try:
            import torch
            info["torch_installed"] = True
            if torch.cuda.is_available():
                info["cuda_available"] = True
                info["gpu_name"] = torch.cuda.get_device_name(0)
                vram = torch.cuda.get_device_properties(0).total_mem
                info["vram_gb"] = round(vram / (1024 ** 3), 1)
                return info
        except ImportError:
            pass

        # Cách 2: Fallback nvidia-smi (khi chưa cài torch)
        try:
            import subprocess
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0 and result.stdout.strip():
                line = result.stdout.strip().split("\n")[0]
                parts = [p.strip() for p in line.split(",")]
                info["cuda_available"] = True
                info["gpu_name"] = parts[0] if len(parts) > 0 else "NVIDIA GPU"
                info["vram_gb"] = round(int(parts[1]) / 1024, 1) if len(parts) > 1 else 0
                if not info["torch_installed"]:
                    info["note"] = "GPU phát hiện qua nvidia-smi. Cài PyTorch để dùng: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
                return info
        except Exception:
            pass

        # Không tìm thấy GPU
        if not info["torch_installed"]:
            info["error"] = "Chưa cài PyTorch và không tìm thấy nvidia-smi"
        return info

    @staticmethod
    def check_dependencies() -> dict:
        """Kiểm tra các dependencies cần thiết cho local models."""
        deps = {}
        for pkg in ["torch", "transformers", "accelerate", "Pillow", "bitsandbytes"]:
            try:
                __import__(pkg if pkg != "Pillow" else "PIL")
                deps[pkg] = True
            except ImportError:
                deps[pkg] = False
        return deps
