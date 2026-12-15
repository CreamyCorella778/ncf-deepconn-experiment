# file: export_deepconn.py
import json, platform, sys, hashlib
from pathlib import Path
import torch, yaml

REPO = Path(__file__).parent
OUT = REPO / "portable_deepconn"
OUT.mkdir(exist_ok=True)

CKPT = REPO / "best_deepconn_amazon.pt"  # hoặc best_deepconn_<run_id>.pt
CONFIG = REPO / "configs" / "deepconn_amazon.yaml"

# 1) Load config gốc
cfg = yaml.safe_load(CONFIG.read_text())

# 2) Load checkpoint — xử lý cả 2 dạng thường gặp
ckpt = torch.load(CKPT, map_location="cpu")
if isinstance(ckpt, dict) and "state_dict" in ckpt:
    state, extra = ckpt["state_dict"], {
        k: v for k, v in ckpt.items() if k != "state_dict"
    }
elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
    state, extra = ckpt["model_state_dict"], {
        k: v for k, v in ckpt.items() if k != "model_state_dict"
    }
else:
    state, extra = ckpt, {}

# 3) Lưu state_dict thuần — KHÔNG chứa tham chiếu class
torch.save(state, OUT / "deepconn_amazon_state_dict.pt")

# 4) Lưu config + mọi metadata kèm checkpoint (epoch, best_val_rmse, ...)
(OUT / "deepconn_amazon_config.yaml").write_text(
    yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
)
(OUT / "checkpoint_extra.json").write_text(
    json.dumps({k: str(v) for k, v in extra.items()}, indent=2)
)

# 5) Snapshot môi trường
(OUT / "env.json").write_text(
    json.dumps(
        {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "platform": platform.platform(),
        },
        indent=2,
    )
)


# 6) Hash mọi artifact để đối chiếu sau này
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


hashes = {
    "state_dict": sha(OUT / "deepconn_amazon_state_dict.pt"),
    "config": sha(OUT / "deepconn_amazon_config.yaml"),
    "item_emb": sha(REPO / "item_emb.npy"),
    "train_review_emb": sha(REPO / "train_review_emb.npy"),
}
(OUT / "sha256.json").write_text(json.dumps(hashes, indent=2))
print("Xuất xong:", sorted(p.name for p in OUT.iterdir()))
