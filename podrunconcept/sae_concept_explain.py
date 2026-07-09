"""
sae_concept_explain.py — Standalone Pod Script for SAE Concept Extraction
==========================================================================
Dual-path activation extraction (mirrors pipeline.py strategy):
  • Path A: TransformerLens (HookedTransformer) — for registered models (e.g., GPT-2)
  • Path B: HuggingFace (AutoModelForCausalLM + register_forward_hook) — auto-fallback
            for unregistered models (e.g., DeepSeek-R1-Distill-Qwen-1.5B)

Designed for:  accelerate launch --num_processes=N sae_concept_explain.py
Isolation:     Zero imports from local repo files (pipeline.py, registry.py, config.py)
Deadlock-free: Symmetric barriers, balanced rank workloads
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from dotenv import load_dotenv
load_dotenv()
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "")

import pathlib
from pathlib import Path
import gc
import time
import torch
import json
import numpy as np
from collections import defaultdict
from datetime import timedelta
from tqdm import tqdm
from accelerate import Accelerator, InitProcessGroupKwargs
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from sae_lens import SAE

# ── TransformerLens: 可选导入（兼容 GPT-2 等已注册模型）──────────────────────
try:
    from transformer_lens import HookedTransformer
    TL_AVAILABLE = True
except ImportError:
    TL_AVAILABLE = False

# ==========================================
# 📂 目录与日志配置（全线重构为 pathlib 绝对路径）
# ==========================================
TOTAL_TOKENS_TARGET = 20_000_000
SEQ_LEN = 1024
BATCH_SIZE = 48
MIN_FIRING_COUNT = 15  
PRUNE_INTERVAL = 10    
PRUNE_MIN_CNT = 3   

OUTPUT_DIR = Path(f"./output_results_{TOTAL_TOKENS_TARGET//1000000}M").resolve()    
FLAG_DIR = Path(f"./trained_flags_{TOTAL_TOKENS_TARGET//1000000}M").resolve()       
TEMP_DIR = Path("./temp_shards").resolve()         
LOCAL_MODELS_DIR = Path("./models").resolve()      
ERROR_LOG_PATH = Path("./error_manifest.log").resolve()
DIST_TIMEOUT_SECONDS = int(os.getenv("DIST_TIMEOUT_SECONDS", "3600"))
SHARD_WAIT_TIMEOUT_SECONDS = int(os.getenv("SHARD_WAIT_TIMEOUT_SECONDS", "7200"))
SHARD_WAIT_POLL_SECONDS = int(os.getenv("SHARD_WAIT_POLL_SECONDS", "5"))
FILTER_BINDING_TOKENS = os.getenv("FILTER_BINDING_TOKENS", "1") != "0"
FILTER_STOPWORDS = os.getenv("FILTER_STOPWORDS", "1") != "0"
FILTER_PUNCTUATION = os.getenv("FILTER_PUNCTUATION", "1") != "0"
SYMBOL_BINDING_MARKER = os.getenv("SYMBOL_BINDING_MARKER", "[SYMBOL]")

BINDING_STOPWORDS = {
    "a", "an", "the",
    "of", "to", "in", "on", "at", "by", "for", "from", "with", "without",
    "as", "into", "onto", "over", "under", "between", "among", "through",
    "and", "or", "but", "if", "then",
    "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those",
    "it", "its", "he", "she", "they", "we", "you", "i",
}

BINDING_ESCAPE_TOKENS = {
    "\\n", "\\r", "\\t", "\\r\\n",
    "\\v", "\\f", "\\0",
    "\\\"", "\\'", "\\\\",
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FLAG_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)

def log_error(msg):
    with open(ERROR_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

def safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name)

def normalize_binding_token(token: str) -> str:
    return token.strip().lower()

def is_punctuation_or_symbol_token(token: str) -> bool:
    if not token:
        return True
    return all((not c.isalnum()) and (not "\u4e00" <= c <= "\u9fff") for c in token)

def is_escape_literal_token(token: str) -> bool:
    normalized = normalize_binding_token(token)
    unquoted = normalized.strip("'\"")
    return normalized in BINDING_ESCAPE_TOKENS or unquoted in BINDING_ESCAPE_TOKENS

def is_skipped_symbol_token(token: str) -> bool:
    normalized = normalize_binding_token(token)
    return (
        not normalized
        or is_escape_literal_token(normalized)
        or is_punctuation_or_symbol_token(normalized)
    )

def get_special_token_set(tokenizer):
    tokens = set(getattr(tokenizer, "all_special_tokens", []) or [])
    for attr in ("bos_token", "eos_token", "pad_token", "unk_token", "sep_token", "cls_token", "mask_token"):
        tok = getattr(tokenizer, attr, None)
        if tok:
            tokens.add(tok)
    return {normalize_binding_token(tok) for tok in tokens if isinstance(tok, str)}

def is_bindable_token(token: str, special_tokens) -> bool:
    if not FILTER_BINDING_TOKENS:
        return True

    normalized = normalize_binding_token(token)
    if not normalized:
        return False
    if normalized in special_tokens:
        return False
    if is_escape_literal_token(normalized):
        return False
    if FILTER_STOPWORDS and normalized in BINDING_STOPWORDS:
        return False
    if FILTER_PUNCTUATION and is_punctuation_or_symbol_token(normalized):
        return False

    return True

def write_json_atomic(path: Path, data):
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)

def wait_for_files(paths, timeout_seconds, poll_seconds, desc):
    start = time.monotonic()
    paths = [Path(p) for p in paths]
    while True:
        missing = [p for p in paths if not p.exists()]
        if not missing:
            return

        elapsed = time.monotonic() - start
        if elapsed >= timeout_seconds:
            sample = ", ".join(str(p) for p in missing[:5])
            raise TimeoutError(
                f"Timeout waiting for {desc}; missing {len(missing)} files. "
                f"Examples: {sample}"
            )

        time.sleep(poll_seconds)

# ==========================================
# ⚙️ 🔄 完整的模型字典配置（已整合你的 dataset_path）
# ==========================================
CONFIGS = {
    # —— GPT-2 Small ──────────────────────────────────────────────────────────
    "gpt2-small-l4": {
        "display_name":  "GPT-2(Layer 4)",
        "sae_release":   "gpt2-small-res-jb",
        "sae_id":        "blocks.4.hook_resid_pre",
        "hf_model_name": "gpt2",
        "hook_point":    "blocks.4.hook_resid_pre",
        "hook_layer":    4,
        "concept-json":  "gpt2_concept_to_token",  
        "dataset_path":  "openwebtext",
    },
    "gpt2-small-l8": {
        "display_name":  "GPT-2(Layer 8)",
        "sae_release":   "gpt2-small-res-jb",
        "sae_id":        "blocks.8.hook_resid_pre",
        "hf_model_name": "gpt2",
        "hook_point":    "blocks.8.hook_resid_pre",
        "hook_layer":    8,
        "concept-json":  "gpt2_concept_to_token",  
        "dataset_path":  "openwebtext",
    },
    "gpt2-small-l11": {
        "display_name":  "GPT-2(Layer 11)",
        "sae_release":   "gpt2-small-res-jb",
        "sae_id":        "blocks.11.hook_resid_pre",
        "hf_model_name": "gpt2",
        "hook_point":    "blocks.11.hook_resid_pre",
        "hook_layer":    11,
        "concept-json":  "gpt2_concept_to_token", 
        "dataset_path":  "openwebtext", 
    }, 

    # —— Google Gemma 3  ───────────────────────────────────────────────────────
    "gemma-3-l4": {
        "display_name":  "Gemma 3 (Layer 4)",
        "sae_release":   "chanind/gemma-3-1b-batch-topk-matryoshka-saes-w-32k-l0-40",
        "sae_id":        "blocks.4.hook_resid_post",
        "hf_model_name": "google/gemma-3-1b-pt",
        "hook_point":    "blocks.4.hook_resid_post",
        "hook_layer":    4,
        "np_model_id":   "gemma-3-1b-pt",
        "np_sae_id":     "4-res-jb",
        "dataset_path":  "gemma_c4_30m_openwebmath_10m_shuffled_40m",
    }, 
    "gemma-3-l8": {
        "display_name":  "Gemma 3 (Layer 8)",
        "sae_release":   "chanind/gemma-3-1b-batch-topk-matryoshka-saes-w-32k-l0-40",
        "sae_id":        "blocks.8.hook_resid_post",
        "hf_model_name": "google/gemma-3-1b-pt",
        "hook_point":    "blocks.8.hook_resid_post",
        "hook_layer":    8,
        "np_model_id":   "gemma-3-1b-pt",
        "np_sae_id":     "8-res-jb",
        "dataset_path":  "gemma_c4_30m_openwebmath_10m_shuffled_40m",
    }, 
    "gemma-3-l12": {
        "display_name":  "Gemma 3 (Layer 12)",
        "sae_release":   "chanind/gemma-3-1b-batch-topk-matryoshka-saes-w-32k-l0-40",
        "sae_id":        "blocks.12.hook_resid_post",
        "hf_model_name": "google/gemma-3-1b-pt",
        "hook_point":    "blocks.12.hook_resid_post",
        "hook_layer":    12,
        "np_model_id":   "gemma-3-1b-pt",
        "np_sae_id":     "12-res-jb",
        "dataset_path":  "gemma_c4_30m_openwebmath_10m_shuffled_40m",
    },  

    # ── Google Gemma-4 E2B (decoderesearch SAEs) ──────────────────────────────
    "gemma-4-e2b-l6": {
        "display_name":  "Gemma-4 (Layer 6)",
        "sae_release":   "decoderesearch/gemma-4-saes",
        "sae_id":        "gemma-4-e2b/btk-mat-layer-6-k-100",
        "hf_model_name": "google/gemma-4-E2B-it",
        "hook_point":    "blocks.6.hook_resid_post",
        "hook_layer":    6,
        "dataset_path":  "gemma_c4_30m_openwebmath_10m_shuffled_40m",
    },
    "gemma-4-e2b-l17": {
        "display_name":  "Gemma-4 (Layer 17)",
        "sae_release":   "decoderesearch/gemma-4-saes",
        "sae_id":        "gemma-4-e2b/btk-mat-layer-17-k-100",
        "hf_model_name": "google/gemma-4-E2B-it",
        "hook_point":    "blocks.17.hook_resid_post",
        "hook_layer":    17,
        "dataset_path":  "gemma_c4_30m_openwebmath_10m_shuffled_40m",
    },
    "gemma-4-e2b-l28": {
        "display_name":  "Gemma-4 (Layer 28)",
        "sae_release":   "decoderesearch/gemma-4-saes",
        "sae_id":        "gemma-4-e2b/btk-mat-layer-28-k-100",
        "hf_model_name": "google/gemma-4-E2B-it",
        "hook_point":    "blocks.28.hook_resid_post",
        "hook_layer":    28,
        "dataset_path":  "gemma_c4_30m_openwebmath_10m_shuffled_40m",
    },

    # ── Meta Llama 3.2 1B ─────────────────────────────────────────────────────
    "llama-3.2-1b-l4": {
        "display_name":  "Llama 3.2 (Layer 4)",
        "sae_release":   "chanind/sae-llama-3.2-1b-topk-res",
        "sae_id":        "blocks.4.hook_resid_post/l0-10",
        "hf_model_name": "meta-llama/Llama-3.2-1B",
        "hook_point":    "blocks.4.hook_resid_post",
        "hook_layer":    4,
        "dataset_path":  "llama3_finewebedu_32m_fineweb_8m_shuffled_40m",
    },
    "llama-3.2-1b-l8": {
        "display_name":  "Llama 3.2 (Layer 8)",
        "sae_release":   "chanind/sae-llama-3.2-1b-topk-res",
        "sae_id":        "blocks.8.hook_resid_post/l0-10",
        "hf_model_name": "meta-llama/Llama-3.2-1B",
        "hook_point":    "blocks.8.hook_resid_post",
        "hook_layer":    8,
        "dataset_path":  "llama3_finewebedu_32m_fineweb_8m_shuffled_40m",
    }, 
    "llama-3.2-1b-l12": {
        "display_name":  "Llama 3.2 (Layer 12)",
        "sae_release":   "chanind/sae-llama-3.2-1b-topk-res",
        "sae_id":        "blocks.12.hook_resid_post/l0-10",
        "hf_model_name": "meta-llama/Llama-3.2-1B",
        "hook_point":    "blocks.12.hook_resid_post",
        "hook_layer":    12,
        "dataset_path":  "llama3_finewebedu_32m_fineweb_8m_shuffled_40m",
    },

   # ── Qwen 3.5 0.8B (decoderesearch SAEs) ──────────────────────────────────
    "qwen-3.5-0.8b-l5": {
        "display_name":  "Qwen 3.5 (Layer 5)",
        "sae_release":   "decoderesearch/qwen-3.5-saes",
        "sae_id":        "qwen-3.5-0.8b/btk-mat-layer-5-k-100",
        "hf_model_name": "Qwen/Qwen3.5-0.8B",
        "hook_point":    "blocks.5.hook_resid_post",
        "hook_layer":    5,
        "dataset_path":  "qwen_skypile_10m_finewebedu_30m_shuffled_40m",
    }, 
    "qwen-3.5-0.8b-l11": {
        "display_name":  "Qwen 3.5 (Layer 11)",
        "sae_release":   "decoderesearch/qwen-3.5-saes",
        "sae_id":        "qwen-3.5-0.8b/btk-mat-layer-11-k-100",
        "hf_model_name": "Qwen/Qwen3.5-0.8B",
        "hook_point":    "blocks.11.hook_resid_post",
        "hook_layer":    11,
        "dataset_path":  "qwen_skypile_10m_finewebedu_30m_shuffled_40m",
    },
    "qwen-3.5-0.8b-l17": {
        "display_name":  "Qwen 3.5 (Layer 17)",
        "sae_release":   "decoderesearch/qwen-3.5-saes",
        "sae_id":        "qwen-3.5-0.8b/btk-mat-layer-17-k-100",
        "hf_model_name": "Qwen/Qwen3.5-0.8B",
        "hook_point":    "blocks.17.hook_resid_post",
        "hook_layer":    17,
        "dataset_path":  "qwen_skypile_10m_finewebedu_30m_shuffled_40m",
    },  

    # ── DeepSeek R1 ───────────────────────────────────────────────────────────
    "deepseek-r1-l16": {
        "display_name":  "DeepSeek R1",
        "sae_release":   "Farmerobot/deepseek-r1-1.5b-sae-l16-topk32-v2",
        "sae_id":        "deepseek_base_l16_topk32_0M",
        "hf_model_name": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "hook_point":    "blocks.16.hook_resid_post",
        "hook_layer":    16,
        "dataset_path":  "deepseek_openwebmath_10m_finewebedu_30m_shuffled_40m",
    },
}   

# ==========================================
# 🛠️ 辅助函数与分布式状态同步器
# ==========================================
def get_mem_gb():
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / (1024 * 1024) 
    except: pass
    return 0.0

def sync_bool(val: bool, accelerator: Accelerator) -> bool:
    if accelerator.num_processes <= 1:
        return val
    tensor = torch.tensor(1 if val else 0, device=accelerator.device)
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MIN)
    return bool(tensor.item() == 1)

def get_dataloader(tokenizer, batch_size, file_path, rank=0, world_size=1):
    target_file = Path(__file__).parent / "sae_jsonl_dataset" / f"{file_path}.jsonl"
    if not target_file.exists():
        raise FileNotFoundError(f"❌ 未找到数据集文件：{target_file}")
        
    class TokenDataset(torch.utils.data.IterableDataset):
        def __init__(self, file_path, tokenizer, rank=0, world_size=1):
            self.file_path, self.tokenizer, self.rank, self.world_size = file_path, tokenizer, rank, world_size
        def __iter__(self):
            buffer = []
            with open(self.file_path, "r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    if idx % self.world_size != self.rank: continue
                    if not line.strip(): continue
                    try:
                        text = json.loads(line).get("text", "")
                        if not text: continue
                        tokens = self.tokenizer.encode(text)
                        buffer.extend(tokens)
                        while len(buffer) >= SEQ_LEN:
                            yield {"input_ids": torch.tensor(buffer[:SEQ_LEN])}
                            buffer = buffer[SEQ_LEN:]
                    except Exception as e: continue
            gc.collect()
    return DataLoader(TokenDataset(target_file, tokenizer, rank, world_size), batch_size=batch_size)

# ==========================================
# 🏗️ Path B 工具函数：架构无关的层级查找与激活提取
# ==========================================
def _find_hf_layer(model, layer_idx):
    """
    Locate transformer block `layer_idx` across common HF architectures.
    Self-contained — no imports from pipeline.py or registry.py.

    Supported architecture routing tree:
      Gemma-4 (multimodal)               → model.model.language_model.layers[n]
      (fallback multimodal)              → model.language_model.layers[n]
      Llama / Gemma / Qwen / DeepSeek    → model.model.layers[n]
      GPT-NeoX / Pythia                  → model.gpt_neox.layers[n]
      GPT-2                              → model.transformer.h[n]
      OPT                                → model.model.decoder.layers[n]
      (misc)                             → model.transformer.blocks[n]
    """
    candidates = [
        lambda m, n: m.model.language_model.layers[n],
        lambda m, n: m.language_model.layers[n],
        lambda m, n: m.model.layers[n],
        lambda m, n: m.gpt_neox.layers[n],
        lambda m, n: m.transformer.h[n],
        lambda m, n: m.model.decoder.layers[n],
        lambda m, n: m.transformer.blocks[n],
    ]
    for fn in candidates:
        try:
            layer = fn(model, layer_idx)
            if layer is not None:
                return layer
        except (AttributeError, IndexError, TypeError):
            continue
    raise RuntimeError(
        f"Cannot locate layer {layer_idx} in {type(model).__name__}. "
        "Add its attribute path to _find_hf_layer() in sae_concept_explain.py."
    )


def _parse_hook_type(hook_point):
    """
    Parse TransformerLens-style hook_point string to determine capture semantics.
    
    'blocks.4.hook_resid_pre'  → 'pre'  (capture block INPUT  = residual before block)
    'blocks.4.hook_resid_post' → 'post' (capture block OUTPUT = residual after block)
    """
    if "hook_resid_pre" in hook_point:
        return "pre"
    return "post"


def _extract_hidden_states(model, tokens, layer_idx, hook_type, device):
    """
    Path B core: register_forward_hook on target transformer block, run forward
    pass, capture hidden states and immediately offload to CPU.

    Hook semantics (mathematically equivalent to TransformerLens):
      hook_type='pre'  → captures inp[0]  (block input  = hook_resid_pre)
      hook_type='post' → captures out[0]  (block output = hook_resid_post)

    Instant VRAM offloading: hidden.detach().clone().cpu() inside hook closure
    prevents asynchronous GPU memory accumulation during massive batch eval.

    Args:
        model:     HuggingFace AutoModelForCausalLM instance (on device)
        tokens:    input_ids tensor [batch, seq] on device
        layer_idx: target transformer block index
        hook_type: 'pre' or 'post'
        device:    current accelerator device (for reference only)

    Returns:
        Tensor [batch, seq, d_model] on CPU
    """
    captured = {}

    def hook_fn(module, inp, out):
        if hook_type == "pre":
            # Capture input to the block (residual stream before processing)
            hidden = inp[0] if isinstance(inp, tuple) else inp
        else:
            # Capture output of the block (residual stream after processing)
            hidden = out[0] if isinstance(out, (tuple, list)) else out
        # 🔑 Instant VRAM offload: clone to CPU, free GPU copy immediately
        captured["hidden"] = hidden.detach().clone().cpu()

    target_layer = _find_hf_layer(model, layer_idx)
    handle = target_layer.register_forward_hook(hook_fn)

    with torch.no_grad():
        model(input_ids=tokens)
    handle.remove()

    if "hidden" not in captured:
        raise RuntimeError(
            f"Hook did not fire on layer {layer_idx} — no activations captured. "
            f"Model type: {type(model).__name__}"
        )

    return captured["hidden"]  # [batch, seq, d_model] on CPU


# ==========================================
# 🚀 主控制流
# ==========================================
def main():
    accelerator = Accelerator(
        kwargs_handlers=[
            InitProcessGroupKwargs(timeout=timedelta(seconds=DIST_TIMEOUT_SECONDS))
        ]
    )
    device = accelerator.device
    rank = accelerator.process_index
    world_size = accelerator.num_processes

    accelerator.print(
        f"\n🚀 sae_concept_explain 启动"
        f" | TL_AVAILABLE={TL_AVAILABLE}"
        f" | device={device}"
        f" | world_size={world_size}"
    )
    
    # 按基础模型归类任务
    grouped_tasks = defaultdict(list)
    for cfg_key, info in CONFIGS.items():
        grouped_tasks[info["hf_model_name"]].append((cfg_key, info))
        
    for model_name, tasks in grouped_tasks.items():
        accelerator.print(f"\n" + "="*50)
        
        local_model_folder = Path(model_name).name
        local_model_path = LOCAL_MODELS_DIR / local_model_folder
        accelerator.print(f"🎯 开始评估基础模型群组: {model_name} (本地路径: {local_model_path})")
        
        # 1. 检查完工证明
        active_tasks = []
        for cfg_key, info in tasks:
            flag_path = FLAG_DIR / f"{cfg_key}.done"
            if flag_path.exists():
                accelerator.print(f"  ⏭️ [跳过] {cfg_key} (已存在完工证明)")
            else:
                active_tasks.append((cfg_key, info))
                
        if not active_tasks:
            accelerator.print(f"  🎉 该模型下的所有任务均已完成，跳过。")
            continue

        accelerator.print("  ⏳ 所有 rank 同步后开始加载 Tokenizer/Model...")
        accelerator.wait_for_everyone()

        # ================================================================
        # 2. 多阶段加载: Tokenizer (local → online) + Model (TL → HF)
        # ================================================================
        model_load_success = False
        activation_path = None   # "transformer_lens" or "huggingface_hook"
        tokenizer = None
        model = None

        # ── Step 2a: Tokenizer (local-first → online fallback) ───────────
        try:
            accelerator.print(f"  ⏳ [Tokenizer] 尝试本地加载: {local_model_path}")
            tokenizer = AutoTokenizer.from_pretrained(
                str(local_model_path),
                local_files_only=True,
                trust_remote_code=True,
            )
            accelerator.print(f"  ✅ [Tokenizer] 本地加载成功")
        except Exception as e:
            accelerator.print(f"  ⚠️ [Tokenizer] 本地失败: {e}")
            try:
                accelerator.print(f"  🌐 [Tokenizer] 降级到线上加载: {model_name}")
                tokenizer = AutoTokenizer.from_pretrained(
                    model_name,
                    trust_remote_code=True,
                )
                accelerator.print(f"  ✅ [Tokenizer] 线上加载成功")
            except Exception as e2:
                err = f"[Tokenizer Load Error] {model_name}: {e2}"
                accelerator.print(f"  ❌ {err}")
                if accelerator.is_main_process:
                    log_error(err)

        # Tokenizer 加载失败 → 同步跳过该模型组
        if tokenizer is None:
            if not sync_bool(False, accelerator):
                continue

        # 防止缺少 pad_token 的模型在 DataLoader 中报错
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # ── Step 2b: Model — Path A (TransformerLens) → Path B (HuggingFace) ─
        #
        # Path A: TransformerLens (兼容已注册模型如 GPT-2)
        # Path B: HuggingFace AutoModelForCausalLM (通用后备)
        #   B-1: 本地路径 (local_files_only=True)
        #   B-2: 线上 HuggingFace Hub
        #
        # ⚠️ 关键: Path B 禁止 device_map="auto"，使用 .to(device) 手动挂载

        if TL_AVAILABLE:
            try:
                accelerator.print(f"  🔬 [Path A | TL] 尝试 TransformerLens: {model_name}")
                model = HookedTransformer.from_pretrained(
                    model_name, device=str(device)
                )
                model.eval()
                activation_path = "transformer_lens"
                model_load_success = True
                accelerator.print(f"  ✅ [Path A | TL] TransformerLens 加载成功")
            except Exception as e:
                accelerator.print(
                    f"  ⚠️ [Path A | TL] TransformerLens 失败 (模型可能未注册): {e}"
                )
                accelerator.print(f"  ↓  自动降级到 Path B (HuggingFace)...")
                model = None

        if model is None:
            # B-1: 本地 HuggingFace 加载
            try:
                accelerator.print(f"  🤗 [Path B-1 | HF] 尝试本地 HF 模型: {local_model_path}")
                model = AutoModelForCausalLM.from_pretrained(
                    str(local_model_path),
                    local_files_only=True,
                    trust_remote_code=True,
                    torch_dtype=torch.float32,
                    device_map=None,
                )
                model.to(device)
                model.eval()
                activation_path = "huggingface_hook"
                model_load_success = True
                accelerator.print(f"  ✅ [Path B-1 | HF] 本地 HF 模型加载成功")
            except Exception as e:
                accelerator.print(f"  ⚠️ [Path B-1 | HF] 本地 HF 失败: {e}")
                # B-2: 线上 HuggingFace 降级
                try:
                    accelerator.print(f"  🌐 [Path B-2 | HF] 降级到线上 HF: {model_name}")
                    model = AutoModelForCausalLM.from_pretrained(
                        model_name,
                        trust_remote_code=True,
                        torch_dtype=torch.float32,
                        device_map=None,
                    )
                    model.to(device)
                    model.eval()
                    activation_path = "huggingface_hook"
                    model_load_success = True
                    accelerator.print(f"  ✅ [Path B-2 | HF] 线上 HF 模型加载成功")
                except Exception as e2:
                    err = f"[Model Load Error] All paths exhausted for {model_name}: TL→HF-local→HF-online all failed. Last: {e2}"
                    accelerator.print(f"  ❌ {err}")
                    if accelerator.is_main_process:
                        log_error(err)

        # 所有 rank 同步检查模型加载结果，任一 rank 失败则全部跳过
        if not sync_bool(model_load_success, accelerator):
            continue

        accelerator.print(f"  📍 激活提取路径确定: {activation_path}")

        # ================================================================
        # 3. 🧠 智能本地优先 + 线上映射代号动态降级加载 SAE
        # ================================================================
        sae_dict = {}
        successful_tasks = []
        for cfg_key, info in active_tasks:
            sae_load_success = False
            local_load_ok = False
            try:
                local_sae_folder = Path(info["sae_release"]).name
                local_sae_path = LOCAL_MODELS_DIR / local_sae_folder
                
                # A 计划：检查 models/ 目录下是否存在真实的物理文件夹
                if local_sae_path.exists() and local_sae_path.is_dir():
                    if accelerator.is_main_process:
                        print(f"  --> [本地优先] 检测到物理目录，从本地加载 SAE: {info['display_name']} ({local_sae_path})")
                    try:
                        sae_result = SAE.from_pretrained(
                            local_files_only=True,
                            release=info["sae_release"],  # 不能传路径字符串
                            cache_dir=str(LOCAL_MODELS_DIR), # 指向本地模型根目录
                            sae_id=info["sae_id"], 
                            device=str(device)
                        )
                        local_load_ok = True
                    except Exception as e:
                        if accelerator.is_main_process:
                            print(f"  ⚠️ [本地 SAE 加载失败] {local_sae_path}: {e}")
                            print(f"      ⏳ 主进程尝试线上加载 SAE: {info['sae_release']} ...")
                else:
                    # B 计划：本地找不到物理目录，说明这是一个内置快捷代号（例如 gpt2-small-res-jb）
                    local_load_ok = False

                if not local_load_ok:
                    if accelerator.is_main_process:
                        print(f"  🌐 [线上加载] 主进程尝试从 HuggingFace Hub 下载 SAE: {info['sae_release']} ...")
                    
                        # 🛡️ 临时为主进程注入网络代理
                        os.environ["HTTP_PROXY"] = "http://127.0.0.1:7890"
                        os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"
                    
                        _ = SAE.from_pretrained(
                            release=info["sae_release"], 
                            sae_id=info["sae_id"], 
                            device=str(device)
                        )
                        
                        os.environ.pop("HTTP_PROXY", None)
                        os.environ.pop("HTTPS_PROXY", None)

                    # 🧱 关键阻断：所有副进程在这一行死等，直到主进程线上下载/缓存完毕
                    accelerator.wait_for_everyone()
                    
                    sae_result = SAE.from_pretrained(
                        release=info["sae_release"], 
                        sae_id=info["sae_id"], 
                        device=str(device)
                    )
                
                sae_dict[cfg_key] = sae_result[0] if isinstance(sae_result, tuple) else sae_result
                sae_load_success = True
            except Exception as e:
                err = f"[SAE Load Error] Key {cfg_key} | Release {info['sae_release']}: {e}"
                accelerator.print(f"  ⚠️ {err}")
                if accelerator.is_main_process: log_error(err)

            if sync_bool(sae_load_success, accelerator):
                successful_tasks.append((cfg_key, info))
            else:
                if cfg_key in sae_dict: del sae_dict[cfg_key]
                
        if not successful_tasks:
            accelerator.print(f"  ❌ 该模型下所有 SAE 均加载失败，清空模型内存并跳过。")
            del model, tokenizer
            gc.collect(); torch.cuda.empty_cache()
            accelerator.wait_for_everyone()
            continue

        if accelerator.is_main_process:
            merge_done_path = TEMP_DIR / f"merge_done_{safe_name(model_name)}.done"
            merge_done_path.unlink(missing_ok=True)
            for cfg_key, _ in successful_tasks:
                for r in range(world_size):
                    (TEMP_DIR / f"shard_feat_{cfg_key}_rank_{r}.json").unlink(missing_ok=True)
                    (TEMP_DIR / f"shard_glob_{cfg_key}_rank_{r}.json").unlink(missing_ok=True)
                    (TEMP_DIR / f"shard_done_{cfg_key}_rank_{r}.done").unlink(missing_ok=True)

        accelerator.wait_for_everyone()
        
        # ========================================================
        # ⚡ 核心特征提取与向量化（高并发多路复用）
        # ========================================================
        local_reduced_feature = {k: defaultdict(lambda: defaultdict(lambda: {"sum": 0.0, "cnt": 0})) for k, _ in successful_tasks}
        local_reduced_global = {k: defaultdict(lambda: {"sum": 0.0, "cnt": 0}) for k, _ in successful_tasks}
        
        vocab_size = max(tokenizer.vocab_size, len(tokenizer)) 
        tokens_per_batch = BATCH_SIZE * SEQ_LEN
        max_batches = (TOTAL_TOKENS_TARGET // tokens_per_batch) // world_size

        # 👇 核心改动：针对当前成功加载的 SAE，独立创建各自的数据加载器，防止多层数据集不匹配
        dataloaders_dict = {}
        for cfg_key, info in successful_tasks:
            current_dataset = info.get("dataset_path", "openwebtext")
            dataloaders_dict[cfg_key] = iter(get_dataloader(tokenizer, BATCH_SIZE, current_dataset, rank=rank, world_size=world_size))

        accelerator.print(
            f"🔥 开始并行提取特征 (共 {len(successful_tasks)} 个 SAE 层同时运行)"
            f" | activation_path={activation_path}"
        )
        pbar = tqdm(total=max_batches, disable=not accelerator.is_main_process, desc=f"Processing {model_name}")
        
        for batch_idx in range(max_batches):
            with torch.no_grad():
                for cfg_key, info in successful_tasks:
                    # 动态从该层独有的 dataloader 里吐出一个 batch 的数据
                    try:
                        batch = next(dataloaders_dict[cfg_key])
                    except StopIteration:
                        # 数据不够了则重新初始化循环读取
                        current_dataset = info.get("dataset_path", "openwebtext")
                        dataloaders_dict[cfg_key] = iter(get_dataloader(tokenizer, BATCH_SIZE, current_dataset, rank=rank, world_size=world_size))
                        batch = next(dataloaders_dict[cfg_key])

                    tokens = batch["input_ids"].to(device)
                    
                    # ── 双路径激活提取 ────────────────────────────────
                    if activation_path == "transformer_lens":
                        # Path A: TransformerLens run_with_cache
                        _, cache = model.run_with_cache(
                            tokens, names_filter=[info["hook_point"]]
                        )
                        hidden_states = cache[info["hook_point"]]
                        del cache
                    else:
                        # Path B: HuggingFace register_forward_hook
                        # 隐层在 hook 内部即刻 clone→CPU，防止 VRAM 异步累积
                        hidden_states = _extract_hidden_states(
                            model, tokens, info["hook_layer"],
                            _parse_hook_type(info["hook_point"]), device
                        )
                        # 从 CPU 送回设备进行 SAE 编码
                        hidden_states = hidden_states.to(device)
                    # ──────────────────────────────────────────────────

                    sae_acts = sae_dict[cfg_key].encode(hidden_states)
                    del hidden_states  # 编码完毕即刻释放
                    
                    activated_indices = torch.nonzero(sae_acts > 1e-2)
                    if activated_indices.numel() == 0: 
                        del sae_acts
                        continue
                    
                    batch_idx_t = activated_indices[:, 0]
                    seq_idx_t = activated_indices[:, 1]
                    feat_idx_t = activated_indices[:, 2]
                    
                    act_vals = sae_acts[batch_idx_t, seq_idx_t, feat_idx_t].cpu().numpy()
                    tok_ids = tokens[batch_idx_t, seq_idx_t].cpu().numpy().astype(np.int64)
                    feat_ids = feat_idx_t.cpu().numpy().astype(np.int64)
                    
                    del sae_acts, activated_indices, batch_idx_t, seq_idx_t, feat_idx_t
                    
                    g_sums = np.bincount(tok_ids, weights=act_vals, minlength=vocab_size)
                    g_cnts = np.bincount(tok_ids, minlength=vocab_size)
                    for tid in np.nonzero(g_cnts)[0]:
                        local_reduced_global[cfg_key][int(tid)]["sum"] += float(g_sums[tid])
                        local_reduced_global[cfg_key][int(tid)]["cnt"] += int(g_cnts[tid])
                    
                    combined = feat_ids * vocab_size + tok_ids
                    sort_idx = np.argsort(combined)
                    combined_sorted = combined[sort_idx]
                    act_sorted = act_vals[sort_idx]
                    
                    unique_keys, first_idx, group_cnts = np.unique(combined_sorted, return_index=True, return_counts=True)
                    group_sums = np.add.reduceat(act_sorted, first_idx)
                    
                    unique_fids = unique_keys // vocab_size
                    unique_tids = unique_keys % vocab_size
                    
                    for i in range(len(unique_keys)):
                        fid, tid = int(unique_fids[i]), int(unique_tids[i])
                        local_reduced_feature[cfg_key][fid][tid]["sum"] += float(group_sums[i])
                        local_reduced_feature[cfg_key][fid][tid]["cnt"] += int(group_cnts[i])
                        
            pbar.update(1)
            
            if (batch_idx + 1) % PRUNE_INTERVAL == 0:
                pruned_total = 0
                for cfg_key, _ in successful_tasks:
                    feat_dict = local_reduced_feature[cfg_key]
                    fids_to_remove = []
                    for fid in list(feat_dict.keys()):
                        tok_dict = feat_dict[fid]
                        tids_to_remove = [tid for tid, d in tok_dict.items() if d["cnt"] < PRUNE_MIN_CNT]
                        pruned_total += len(tids_to_remove)
                        for tid in tids_to_remove: del tok_dict[tid]
                        if len(tok_dict) == 0: fids_to_remove.append(fid)
                    for fid in fids_to_remove: del feat_dict[fid]
                gc.collect()
                accelerator.print(
                    f"🧹 [Batch {batch_idx+1}/{max_batches}] "
                    f"已清理 {pruned_total} 个低频条目 | RSS: {get_mem_gb():.1f} GB"
                )
        pbar.close()

        local_reduced_feature = {k: {f: dict(t) for f, t in v.items()} for k, v in local_reduced_feature.items()}
        local_reduced_global = {k: dict(v) for k, v in local_reduced_global.items()}

        accelerator.print(f"💾 [Rank {rank}] 开始按层写入临时分片磁盘 (RSS: {get_mem_gb():.1f} GB)")
        for cfg_key, _ in successful_tasks:
            write_json_atomic(
                TEMP_DIR / f"shard_feat_{cfg_key}_rank_{rank}.json",
                local_reduced_feature[cfg_key],
            )
            write_json_atomic(
                TEMP_DIR / f"shard_glob_{cfg_key}_rank_{rank}.json",
                local_reduced_global[cfg_key],
            )
            with open(TEMP_DIR / f"shard_done_{cfg_key}_rank_{rank}.done", "w", encoding="utf-8") as f:
                f.write("done\n")
                
        del local_reduced_feature, local_reduced_global, dataloaders_dict
        gc.collect()

        shard_done_paths = [
            TEMP_DIR / f"shard_done_{cfg_key}_rank_{r}.done"
            for cfg_key, _ in successful_tasks
            for r in range(world_size)
        ]
        accelerator.print(f"⏳ [Rank {rank}] 等待所有 rank 完成 shard 落盘（文件哨兵同步）...")
        wait_for_files(
            shard_done_paths,
            SHARD_WAIT_TIMEOUT_SECONDS,
            SHARD_WAIT_POLL_SECONDS,
            "rank shard writes",
        )

        # ========================================================
        # 🧮 主进程合并汇总并落盘最终结果
        # ========================================================
        if accelerator.is_main_process:
            accelerator.print("🧮 [主进程] 开始合并分片并写入最终结果...")
            
            for cfg_key, info in successful_tasks:
                try:
                    final_concept_to_token = {}
                    final_token_to_concept = defaultdict(lambda: {"highest_activation_feature": None, "all_activated_features": []})
                    
                    master_feature_stats = defaultdict(lambda: defaultdict(lambda: {"sum": 0.0, "cnt": 0}))
                    master_global_stats = defaultdict(lambda: {"sum": 0.0, "cnt": 0})
                    
                    for r in range(world_size):
                        with open(TEMP_DIR / f"shard_feat_{cfg_key}_rank_{r}.json", "r") as f:
                            shard_feat = json.load(f)
                        for f_id, tokens_dict in shard_feat.items():
                            for t_id, data in tokens_dict.items():
                                master_feature_stats[f_id][t_id]["sum"] += data["sum"]
                                master_feature_stats[f_id][t_id]["cnt"] += data["cnt"]
                                
                        with open(TEMP_DIR / f"shard_glob_{cfg_key}_rank_{r}.json", "r") as f:
                            shard_glob = json.load(f)
                        for t_id, data in shard_glob.items():
                            master_global_stats[t_id]["sum"] += data["sum"]
                            master_global_stats[t_id]["cnt"] += data["cnt"]

                    special_tokens = get_special_token_set(tokenizer)
                    for f_id, tokens_dict in master_feature_stats.items():
                        best_token, max_score, best_avg_act, best_count = None, -1, 0.0, 0
                        fallback_token, fallback_score, fallback_avg_act, fallback_count = None, -1, 0.0, 0
                        for t_id, data in tokens_dict.items():
                            if data["cnt"] < MIN_FIRING_COUNT: continue
                            avg_act = data["sum"] / data["cnt"]
                            global_avg = master_global_stats[t_id]["sum"] / master_global_stats[t_id]["cnt"]
                            score = avg_act / (global_avg + 1e-4)

                            try:
                                decoded_token = tokenizer.decode([int(t_id)])
                            except:
                                decoded_token = f"<unk_{t_id}>"

                            if score > fallback_score:
                                fallback_token, fallback_score = decoded_token, score
                                fallback_avg_act, fallback_count = avg_act, data["cnt"]
                            
                            if is_bindable_token(decoded_token, special_tokens) and score > max_score:
                                best_token, max_score = decoded_token, score
                                best_avg_act, best_count = avg_act, data["cnt"]

                        if best_token is None and fallback_token is not None:
                            if is_skipped_symbol_token(fallback_token):
                                best_token = SYMBOL_BINDING_MARKER
                            else:
                                best_token = fallback_token
                            max_score = fallback_score
                            best_avg_act = fallback_avg_act
                            best_count = fallback_count
                                
                        if best_token:
                            final_concept_to_token[str(f_id)] = {
                                "top_bound_token": best_token,
                                "enrichment_score": round(max_score, 2),
                                "avg_activation": round(best_avg_act, 2),
                                "firing_count": best_count
                            }
                            
                    del master_feature_stats, master_global_stats
                    
                    for f_id, info_dict in final_concept_to_token.items():
                        tok = info_dict["top_bound_token"]
                        final_token_to_concept[tok]["all_activated_features"].append({
                            "feature_id": int(f_id), "score": info_dict["enrichment_score"], "avg_act": info_dict["avg_activation"]
                        })
                        
                    for tok, tok_info in final_token_to_concept.items():
                        tok_info["all_activated_features"].sort(key=lambda x: x["score"], reverse=True)
                        tok_info["highest_activation_feature"] = tok_info["all_activated_features"][0]["feature_id"]

                    res_path_1 = OUTPUT_DIR / f"{cfg_key}_concept_to_token.json"
                    res_path_2 = OUTPUT_DIR / f"{cfg_key}_token_to_concept.json"
                    
                    with open(res_path_1, "w", encoding="utf-8") as f:
                        json.dump(final_concept_to_token, f, indent=2, ensure_ascii=False)
                    with open(res_path_2, "w", encoding="utf-8") as f:
                        json.dump(final_token_to_concept, f, indent=2, ensure_ascii=False)
                        
                    with open(FLAG_DIR / f"{cfg_key}.done", "w") as f:
                        f.write("Success")
                        
                    accelerator.print(f"  ✅ [成功] {cfg_key} 合并并落盘完毕！")
                    
                    for r in range(world_size):
                        (TEMP_DIR / f"shard_feat_{cfg_key}_rank_{r}.json").unlink(missing_ok=True)
                        (TEMP_DIR / f"shard_glob_{cfg_key}_rank_{r}.json").unlink(missing_ok=True)

                except Exception as e:
                    err = f"[Merge Error] Key {cfg_key}: {e}"
                    accelerator.print(f"  ❌ {err}")
                    log_error(err)

            with open(TEMP_DIR / f"merge_done_{safe_name(model_name)}.done", "w", encoding="utf-8") as f:
                f.write("done\n")
        else:
            wait_for_files(
                [TEMP_DIR / f"merge_done_{safe_name(model_name)}.done"],
                SHARD_WAIT_TIMEOUT_SECONDS,
                SHARD_WAIT_POLL_SECONDS,
                "main-rank merge",
            )

        del model, tokenizer, sae_dict
        gc.collect()
        torch.cuda.empty_cache()

    if accelerator.is_main_process:
        accelerator.print("\n🏁 全局执行完毕！检查 `error_manifest.log` 查看是否有加载失败的层或模型。")

if __name__ == "__main__":
    main()
