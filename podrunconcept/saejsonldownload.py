import os
import json
import random
import pathlib
from dataclasses import dataclass
from dotenv import load_dotenv 
from datasets import load_dataset
from tqdm import tqdm

load_dotenv()

os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "") 

DEFAULT_SEED = int(os.getenv("DATASET_SHUFFLE_SEED", "20260708"))
DEFAULT_SHUFFLE_BUFFER = int(os.getenv("DATASET_SHUFFLE_BUFFER", "10000"))

# ==========================================
# 核心配置字典：定义模型、输出文件、及多数据集混合采样配比
# ==========================================
DATASETS_CONFIG = [
    {
        "model_target": "c4-baseline",
        "output_file": "c4_40m_shuffled.jsonl",
        "sources": [
            {
                "desc": "通用英文网页 (C4)",
                "short_name": "c4",
                "repo": "allenai/c4",
                "name": "en",
                "text_col": "text",
                "char_to_token_ratio": 4.0,
                "target_tokens": 40_000_000
            }

        ]
    },
    {
        "model_target": "gpt2",
        "output_file": "openwebtext.jsonl",
        "sources": [
            {
                "desc": "通用英文网页 (C4)",
                "short_name": "openwebtext",
                "repo": "Skylion007/openwebtext",
                "name": None,
                "text_col": "text",
                "char_to_token_ratio": 4.0,
                "target_tokens": 40_000_000
            }

        ]
    },

    {
        "model_target": "llama3",
        "output_file": "llama3_finewebedu_32m_fineweb_8m_shuffled_40m.jsonl",
        "sources": [
            {
                "desc": "高质量教育语料 (FineWeb-Edu)",
                "short_name": "finewebedu",
                "repo": "HuggingFaceFW/fineweb-edu",
                "name": "sample-10BT",
                "text_col": "text",
                "char_to_token_ratio": 4.0,
                "target_tokens": 32_000_000
            },
            {
                "desc": "通用英文网页 (FineWeb)",
                "short_name": "fineweb",
                "repo": "HuggingFaceFW/fineweb",
                "name": "sample-10BT",
                "text_col": "text",
                "char_to_token_ratio": 4.0,
                "target_tokens": 8_000_000
            }

        ]
    },

    {
        "model_target": "gemma",
        "output_file": "gemma_c4_30m_openwebmath_10m_shuffled_40m.jsonl",
        "sources": [
            {
                "desc": "通用英文网页 (C4)",
                "short_name": "c4",
                "repo": "allenai/c4",
                "name": "en",
                "text_col": "text",
                "char_to_token_ratio": 4.0,
                "target_tokens": 30_000_000
            },
            {
                "desc": "数学逻辑 (OpenWebMath)",
                "short_name": "openwebmath",
                "repo": "open-web-math/open-web-math",
                "name": None,
                "text_col": "text",
                "char_to_token_ratio": 3.5,
                "target_tokens": 10_000_000
            }
        ]
    },
    {
        "model_target": "deepseek-r1",
        "output_file": "deepseek_openwebmath_10m_finewebedu_30m_shuffled_40m.jsonl",
        "sources": [
            {
                "desc": "深度数学与推理 (OpenWebMath)",
                "short_name": "openwebmath",
                "repo": "open-web-math/open-web-math",
                "name": None,
                "text_col": "text",
                "char_to_token_ratio": 3.5,
                "target_tokens": 10_000_000
            },
            {
                "desc": "高质量学术英文 (FineWeb-Edu)",
                "short_name": "finewebedu",
                "repo": "HuggingFaceFW/fineweb-edu",
                "name": "sample-10BT",
                "text_col": "text",
                "char_to_token_ratio": 4.0,
                "target_tokens": 30_000_000
            }
        ]
    },
    {
        "model_target": "qwen3.5",
        "output_file": "qwen_skypile_10m_finewebedu_30m_shuffled_40m.jsonl",
        "sources": [
            {
                "desc": "高质量中文开源语料 (SkyPile)",
                "short_name": "skypile",
                "repo": "Skywork/SkyPile-150B",
                "name": None,
                "text_col": "text",
                "char_to_token_ratio": 1.5, # 中文密度高
                "target_tokens": 10_000_000
            },
            {
                "desc": "高质量英文语料 (FineWeb-Edu)",
                "short_name": "finewebedu",
                "repo": "HuggingFaceFW/fineweb-edu",
                "name": "sample-10BT",
                "text_col": "text",
                "char_to_token_ratio": 4.0,
                "target_tokens": 30_000_000
            }
        ]
    }
]


@dataclass
class SourceState:
    source: dict
    iterator: object
    current_tokens: int = 0
    exhausted: bool = False

    @property
    def target_tokens(self):
        return self.source["target_tokens"]

    @property
    def remaining_tokens(self):
        return max(self.target_tokens - self.current_tokens, 0)


def estimate_tokens(text, ratio):
    return max(int(len(text) / ratio), 1)


def load_streaming_source(source, seed, shuffle_buffer):
    dataset = load_dataset(
        source["repo"],
        name=source["name"],
        split="train",
        streaming=True,
    )
    return dataset.shuffle(buffer_size=shuffle_buffer, seed=seed)


def next_valid_record(state):
    col = state.source["text_col"]
    ratio = state.source["char_to_token_ratio"]

    for sample in state.iterator:
        text = sample.get(col, "")
        if not isinstance(text, str):
            continue

        text = text.strip()
        if not text:
            continue

        return text, estimate_tokens(text, ratio)

    state.exhausted = True
    return None, 0


def choose_source(states, rng):
    active_states = [
        state for state in states
        if not state.exhausted and state.remaining_tokens > 0
    ]
    if not active_states:
        return None

    weights = [state.remaining_tokens for state in active_states]
    return rng.choices(active_states, weights=weights, k=1)[0]


# ==========================================
# 主执行函数
# ==========================================
def process_mixed_datasets():
    print("🔥 启动多模型、多数据集 shuffle 混合采样提取任务！\n")
    print(f"🎲 随机种子: {DEFAULT_SEED} | streaming shuffle buffer: {DEFAULT_SHUFFLE_BUFFER:,}\n")

    for config_idx, config in enumerate(DATASETS_CONFIG):
        print("=" * 60)
        print(f"🚀 正在处理模型目标: {config['model_target']}")
        print(f"💾 输出 shuffle 混合文件: {config['output_file']}")

        path = pathlib.Path(__file__).parent / 'sae_jsonl_dataset' / config["output_file"]
        path.parent.mkdir(parents=True, exist_ok=True) 
        if path.exists() and path.stat().st_size > 0:
            print(f"⏭️ 已存在且非空，跳过下载/生成: {path}")
            continue
        if path.exists():
            print(f"⚠️ 检测到空文件，将重新生成: {path}")

        rng = random.Random(DEFAULT_SEED + config_idx)
        source_states = []

        for source_idx, source in enumerate(config["sources"]):
            source_seed = DEFAULT_SEED + config_idx * 100 + source_idx
            print(
                f"  ➤ 加载并 shuffle: [{source['short_name']}] {source['desc']} "
                f"-> {source['repo']} | 目标 {source['target_tokens']:,} tokens"
            )

            try:
                dataset = load_streaming_source(
                    source,
                    seed=source_seed,
                    shuffle_buffer=DEFAULT_SHUFFLE_BUFFER,
                )
                source_states.append(SourceState(source=source, iterator=iter(dataset)))
            except Exception as e:
                print(f"  ❌ 加载该子数据集失败，跳过: {e}")

        if not source_states:
            print(f"  ❌ {config['model_target']} 没有可用数据源，跳过。")
            continue

        total_target_tokens = sum(state.target_tokens for state in source_states)

        # 每写一条样本时都随机选择来源，避免文件前缀只来自单一语料库。
        with open(path, "w", encoding="utf-8") as f:
            with tqdm(total=total_target_tokens, desc="  shuffle 混合进度", unit="tok") as pbar:
                while True:
                    state = choose_source(source_states, rng)
                    if state is None:
                        break

                    text, estimated_tokens = next_valid_record(state)
                    if text is None:
                        print(f"  ⚠️ 数据源提前耗尽: {state.source['short_name']}")
                        continue

                    json_record = json.dumps({"text": text}, ensure_ascii=False)
                    f.write(json_record + "\n")

                    before = state.current_tokens
                    state.current_tokens += estimated_tokens
                    pbar.update(min(estimated_tokens, max(state.target_tokens - before, 0)))

        for state in source_states:
            print(
                f"  ✅ {state.source['short_name']}: "
                f"写入约 {state.current_tokens:,}/{state.target_tokens:,} tokens"
            )

        print(f"\n🎉 {config['model_target']} 的专属混合数据集准备完毕！")

if __name__ == "__main__":
    process_mixed_datasets()
    print("\n" + "=" * 60)
    print("🎯 所有指定模型的数据集提取任务全部圆满完成！相关 jsonl 文件已保存在当前目录。")
