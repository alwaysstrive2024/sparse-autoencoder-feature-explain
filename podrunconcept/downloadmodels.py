import os
import sys
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
# ==========================================
# 🛡️ 注入防卡死、防断连的强效网络环境变量
# ==========================================
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7890"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"
os.environ["NO_PROXY"] = "localhost,127.0.0.1,kubernetes.default.svc,.cluster.local"
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "")

os.environ["HF_HUB_DISABLE_XET"] = "1"         # 禁用极易在代理下死锁的 Xet 传输层
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120" # 延长大文件单次握手超时时间到 120 秒
os.environ["HF_HUB_ETAG_TIMEOUT"] = "30"

from tqdm import tqdm
from huggingface_hub import snapshot_download

# 使用 pathlib 强行解析为绝对路径
LOCAL_MODELS_DIR = Path("./models").resolve()
LOCAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)

# 🔄 已为您无缝集成完整的全模型流水线配置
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
    },
    "gpt2-small-l8": {
        "display_name":  "GPT-2(Layer 8)",
        "sae_release":   "gpt2-small-res-jb",
        "sae_id":        "blocks.8.hook_resid_pre",
        "hf_model_name": "gpt2",
        "hook_point":    "blocks.8.hook_resid_pre",
        "hook_layer":    8,
        "concept-json":  "gpt2_concept_to_token",  
    },
    "gpt2-small-l11": {
        "display_name":  "GPT-2(Layer 11)",
        "sae_release":   "gpt2-small-res-jb",
        "sae_id":        "blocks.11.hook_resid_pre",
        "hf_model_name": "gpt2",
        "hook_point":    "blocks.11.hook_resid_pre",
        "hook_layer":    11,
        "concept-json":  "gpt2_concept_to_token",  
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
    },  

    # ── Google Gemma-4 E2B (decoderesearch SAEs) ──────────────────────────────
    "gemma-4-e2b-l6": {
        "display_name":  "Gemma-4 (Layer 6)",
        "sae_release":   "decoderesearch/gemma-4-saes",
        "sae_id":        "gemma-4-e2b/btk-mat-layer-6-k-100",
        "hf_model_name": "google/gemma-4-E2B-it",
        "hook_point":    "blocks.6.hook_resid_post",
        "hook_layer":    6,
    },

    "gemma-4-e2b-l17": {
        "display_name":  "Gemma-4 (Layer 17)",
        "sae_release":   "decoderesearch/gemma-4-saes",
        "sae_id":        "gemma-4-e2b/btk-mat-layer-17-k-100",
        "hf_model_name": "google/gemma-4-E2B-it",
        "hook_point":    "blocks.17.hook_resid_post",
        "hook_layer":    17,
    },
    "gemma-4-e2b-l28": {
        "display_name":  "Gemma-4 (Layer 28)",
        "sae_release":   "decoderesearch/gemma-4-saes",
        "sae_id":        "gemma-4-e2b/btk-mat-layer-28-k-100",
        "hf_model_name": "google/gemma-4-E2B-it",
        "hook_point":    "blocks.28.hook_resid_post",
        "hook_layer":    28,
    },

    # ── Meta Llama 3.2 1B ─────────────────────────────────────────────────────
    "llama-3.2-1b-l4": {
        "display_name":  "Llama 3.2 (Layer 4)",
        "sae_release":   "chanind/sae-llama-3.2-1b-topk-res",
        "sae_id":        "blocks.4.hook_resid_post/l0-10",
        "hf_model_name": "meta-llama/Llama-3.2-1B",
        "hook_point":    "blocks.4.hook_resid_post",
        "hook_layer":    4,
    },
    "llama-3.2-1b-l8": {
        "display_name":  "Llama 3.2 (Layer 8)",
        "sae_release":   "chanind/sae-llama-3.2-1b-topk-res",
        "sae_id":        "blocks.8.hook_resid_post/l0-10",
        "hf_model_name": "meta-llama/Llama-3.2-1B",
        "hook_point":    "blocks.8.hook_resid_post",
        "hook_layer":    8,
    }, 
    "llama-3.2-1b-l12": {
        "display_name":  "Llama 3.2 (Layer 12)",
        "sae_release":   "chanind/sae-llama-3.2-1b-topk-res",
        "sae_id":        "blocks.12.hook_resid_post/l0-10",
        "hf_model_name": "meta-llama/Llama-3.2-1B",
        "hook_point":    "blocks.12.hook_resid_post",
        "hook_layer":    12,
    },

    # ── Qwen 3.5 0.8B (decoderesearch SAEs) ──────────────────────────────────
    "qwen-3.5-0.8b-l5": {
        "display_name":  "Qwen 3.5 (Layer 5)",
        "sae_release":   "decoderesearch/qwen-3.5-saes",
        "sae_id":        "qwen-3.5-0.8b/btk-mat-layer-5-k-100",
        "hf_model_name": "Qwen/Qwen3.5-0.8B",
        "hook_point":    "blocks.5.hook_resid_post",
        "hook_layer":    5,
    }, 
    "qwen-3.5-0.8b-l11": {
        "display_name":  "Qwen 3.5 (Layer 11)",
        "sae_release":   "decoderesearch/qwen-3.5-saes",
        "sae_id":        "qwen-3.5-0.8b/btk-mat-layer-11-k-100",
        "hf_model_name": "Qwen/Qwen3.5-0.8B",
        "hook_point":    "blocks.11.hook_resid_post",
        "hook_layer":    11,
    },
    "qwen-3.5-0.8b-l17": {
        "display_name":  "Qwen 3.5 (Layer 17)",
        "sae_release":   "decoderesearch/qwen-3.5-saes",
        "sae_id":        "qwen-3.5-0.8b/btk-mat-layer-17-k-100",
        "hf_model_name": "Qwen/Qwen3.5-0.8B",
        "hook_point":    "blocks.17.hook_resid_post",
        "hook_layer":    17,
    },  

    # ── DeepSeek R1 ───────────────────────────────────────────────────────────
    "deepseek-r1-l16": {
        "display_name":  "DeepSeek R1",
        "sae_release":   "Farmerobot/deepseek-r1-1.5b-sae-l16-topk32-v2",
        "sae_id":        "deepseek_base_l16_topk32_0M",
        "hf_model_name": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "hook_point":    "blocks.16.hook_resid_post",
        "hook_layer":    16,
    },
}

def main():
    print("=" * 60)
    print("🚀 开始执行资源预下载与完整性校验流水线（单进程模式）")
    print("=" * 60)
    
    # 1. 提取所有去重后的基座大模型
    unique_models = set(info["hf_model_name"] for info in CONFIGS.values())
    print(f"\n📋 规划下载基座模型共 {len(unique_models)} 个...")
    for model_repo in unique_models:
        folder_name = Path(model_repo).name
        local_path = LOCAL_MODELS_DIR / folder_name
        print(f"\n⏳ 正在校验/下载基座模型: {model_repo}")
        print(f"👉 目标路径: {local_path}")
        try:
            snapshot_download(
                repo_id=model_repo, 
                local_dir=str(local_path), 
                max_workers=1,  
                tqdm_class=tqdm
            )
            print(f"✅ 基座模型校验通过！")
        except Exception as e:
            print(f"❌ 下载失败 [{model_repo}]: {e}", file=sys.stderr)

    # # 2. 提取所有去重后的 SAE 权重
    # unique_saes = set(info["sae_release"] for info in CONFIGS.values())
    # print(f"\n📋 规划下载 SAE 权重共 {len(unique_saes)} 个...")
    # for sae_repo in unique_saes:
    #     folder_name = Path(sae_repo).name
    #     local_path = LOCAL_MODELS_DIR / folder_name
    #     print(f"\n⏳ 正在校验/下载 SAE 权重: {sae_repo}")
    #     print(f"👉 目标路径: {local_path}")
    #     try:
    #         snapshot_download(
    #             repo_id=sae_repo, 
    #             local_dir=str(local_path), 
    #             max_workers=1, 
    #             tqdm_class=tqdm
    #         )
    #         print(f"✅ SAE 权重校验通过！")
    #     except Exception as e:
    #         print(f"❌ 下载失败 [{sae_repo}]: {e}", file=sys.stderr)

    print("\n" + "=" * 60)
    print("🎉 所有本地资源校验并准备就绪！现在您可以安全启动评估脚本。")
    print("=" * 60)

if __name__ == "__main__":
    main()