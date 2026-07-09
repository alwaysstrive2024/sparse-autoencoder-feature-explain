import os
os.environ["TOKENIZERS_PARALLELISM"] = "false" 
from dotenv import load_dotenv

load_dotenv()

os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "")
import pathlib
from pathlib import Path
import gc
import torch
import json
import numpy as np
from collections import defaultdict
from tqdm import tqdm
from accelerate import Accelerator
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from transformer_lens import HookedTransformer
from sae_lens import SAE

# ==========================================
# 📂 目录与日志配置（全线重构为 pathlib 绝对路径）
# ==========================================
OUTPUT_DIR = Path("./output_results").resolve()    
FLAG_DIR = Path("./trained_flags").resolve()       
TEMP_DIR = Path("./temp_shards").resolve()         
LOCAL_MODELS_DIR = Path("./models").resolve()      
ERROR_LOG_PATH = Path("./error_manifest.log").resolve()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FLAG_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)

def log_error(msg):
    with open(ERROR_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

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

TOTAL_TOKENS_TARGET = 2_000_000
SEQ_LEN = 1024
BATCH_SIZE = 16  
MIN_FIRING_COUNT = 15  
PRUNE_INTERVAL = 10    
PRUNE_MIN_CNT = 3      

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
# 🚀 主控制流
# ==========================================
def main():
    accelerator = Accelerator()
    device = accelerator.device
    rank = accelerator.process_index
    world_size = accelerator.num_processes
    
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
            
        # 2. 纯本地安全加载基座模型与 Tokenizer
        model_load_success = False
        try:
            accelerator.print(f"  ⏳ 正在从本地加载 Tokenizer 和 模型 {local_model_path}...")
            tokenizer = AutoTokenizer.from_pretrained(
                str(local_model_path), 
                local_files_only=True, 
                trust_remote_code=True
            )
            
            model = HookedTransformer.from_pretrained(
                str(local_model_path), 
                device=device,
                local_files_only=True
            )
            model_load_success = True
        except Exception as e:
            err = f"[Model Load Error] {model_name} at {local_model_path}: {e}"
            accelerator.print(f"  ❌ {err}")
            if accelerator.is_main_process: log_error(err)
            
        if not sync_bool(model_load_success, accelerator):
            continue
            
        # 3. 🧠 升级版：智能本地优先 + 线上映射代号动态降级加载 SAE
        sae_dict = {}
        successful_tasks = []
        for cfg_key, info in active_tasks:
            sae_load_success = False
            try:
                local_sae_folder = Path(info["sae_release"]).name
                local_sae_path = LOCAL_MODELS_DIR / local_sae_folder
                
                # A 计划：检查 models/ 目录下是否存在真实的物理文件夹
                if local_sae_path.exists() and local_sae_path.is_dir():
                    if accelerator.is_main_process:
                        print(f"  --> [本地优先] 检测到物理目录，从本地加载 SAE: {info['display_name']} ({local_sae_path})")
                    sae_result = SAE.from_pretrained(
                        release=str(local_sae_path), 
                        sae_id=info["sae_id"], 
                        device=str(device)
                    )
                else:
                    # B 计划：本地找不到物理目录，说明这是一个内置快捷代号（例如 gpt2-small-res-jb）
                    if accelerator.is_main_process:
                        print(f"  --> [动态降级] 未找到本地目录 {local_sae_path}，判定为快捷映射代号。")
                        print(f"      ⏳ 主进程正在通过别名进行线上安全校验/动态下载: {info['sae_release']} ...")
                        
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

        accelerator.print(f"🔥 开始并行提取特征 (共 {len(successful_tasks)} 个 SAE 层同时运行)...")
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
                    
                    # 针对该特定层进行向前传播和特征提取
                    _, cache = model.run_with_cache(tokens, names_filter=[info["hook_point"]])
                    hidden_states = cache[info["hook_point"]]
                    sae_acts = sae_dict[cfg_key].encode(hidden_states)
                    
                    activated_indices = torch.nonzero(sae_acts > 1e-2)
                    if activated_indices.numel() == 0: 
                        del cache; continue
                    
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
                    
                    del cache
                        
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
            with open(TEMP_DIR / f"shard_feat_{cfg_key}_rank_{rank}.json", "w") as f:
                json.dump(local_reduced_feature[cfg_key], f)
            with open(TEMP_DIR / f"shard_glob_{cfg_key}_rank_{rank}.json", "w") as f:
                json.dump(local_reduced_global[cfg_key], f)
                
        del local_reduced_feature, local_reduced_global, dataloaders_dict
        gc.collect()
        accelerator.wait_for_everyone()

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
                            
                    for f_id, tokens_dict in master_feature_stats.items():
                        best_token, max_score, best_avg_act, best_count = None, -1, 0.0, 0
                        for t_id, data in tokens_dict.items():
                            if data["cnt"] < MIN_FIRING_COUNT: continue
                            avg_act = data["sum"] / data["cnt"]
                            global_avg = master_global_stats[t_id]["sum"] / master_global_stats[t_id]["cnt"]
                            score = avg_act / (global_avg + 1e-4)
                            
                            if score > max_score:
                                max_score, best_avg_act, best_count = score, avg_act, data["cnt"]
                                try: best_token = tokenizer.decode([int(t_id)])
                                except: best_token = f"<unk_{t_id}>"
                                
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

        del model, tokenizer, sae_dict
        gc.collect()
        torch.cuda.empty_cache()
        accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        accelerator.print("\n🏁 全局执行完毕！检查 `error_manifest.log` 查看是否有加载失败的层或模型。")

if __name__ == "__main__":
    main()
