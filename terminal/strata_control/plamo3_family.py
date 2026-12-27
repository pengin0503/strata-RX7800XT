"""PLaMo 3 Translate (0.8B / 2B / 8B / 31B) family specification for Strata RX 7800 XT."""
from __future__ import annotations

FAMILY = "plamo3-translate"
TAG = "plamo3-translate-"
MODEL_NAME = "PLaMo 3 Translate"
ARCH = "plamo3"
COMPONENT = "strata-plamo3"
TITLE = "PLaMo 3 Translate (0.8B / 2B / 8B / 31B)"
BY = "Preferred Networks"
ORIGINAL_REPO = "https://huggingface.co/pfnet"

VOCAB = 107520
HEAD_DIM = 128
SWA_WINDOW = 2048
SWA_PERIOD = 8
DEFAULT_CONTEXT = 8192
MAX_CONTEXT = 32768
CONTEXTS = (4096, 8192, 16384, 32768)

END_TEXTS = ("<|plamo:tag|>", "<|plamo:bos|>")
SAMPLING_DEFAULTS = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 0,
}

# Verified GGUF sizes (bytes) & architecture shapes for RX 7800 XT 16 GB (15,872 MiB cap)
VARIANTS = {
    "0.8B": {
        "repo": "pfnet/plamo-3-translate-0.8b-GGUF",
        "layers": 16, "hidden_size": 1536, "intermediate_size": 6144,
        "heads": 16, "kv_heads": 1, "tied_embeddings": False,
        "q4_k_m_bytes": 573_116_928, "q6_k_bytes": 733_291_008, "q8_0_bytes": 948_896_256,
        "fits_rx7800xt_16gb": True,
    },
    "2B": {
        "repo": "pfnet/plamo-3-translate-2b-GGUF",
        "layers": 24, "hidden_size": 2560, "intermediate_size": 10240,
        "heads": 24, "kv_heads": 4, "tied_embeddings": False,
        "q4_k_m_bytes": 1_807_193_120, "q6_k_bytes": 2_364_761_120, "q8_0_bytes": 3_061_859_360,
        "fits_rx7800xt_16gb": True,
    },
    "8B": {
        "repo": "pfnet/plamo-3-translate-8b-GGUF",
        "layers": 32, "hidden_size": 4096, "intermediate_size": 16384,
        "heads": 32, "kv_heads": 4, "tied_embeddings": False,
        "q4_k_m_bytes": 5_280_435_808, "q6_k_bytes": 7_003_016_800, "q8_0_bytes": 9_069_170_272,
        "fits_rx7800xt_16gb": True,
    },
    "31B": {
        "repo": "pfnet/plamo-3-translate-31b-GGUF",
        "layers": 64, "hidden_size": 5120, "intermediate_size": 25600,
        "heads": 64, "kv_heads": 8, "tied_embeddings": True,
        "q4_k_m_bytes": 19_526_584_032, "q6_k_bytes": 26_057_901_792, "q8_0_bytes": 33_748_838_112,
        "fits_rx7800xt_16gb": False,  # Hybrid/offload on 16 GB RX 7800 XT
    },
}
DEFAULT_BUILD = "8B"
