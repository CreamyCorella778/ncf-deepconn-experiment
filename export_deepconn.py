# export_deepconn.py
import hashlib, json, platform, sys, yaml
from pathlib import Path
import torch

REPO = Path(__file__).parent
MULTI = REPO / "results" / "multi_seed" / "DeepCoNN"
CONFIG = REPO / "configs" / "deepconn_amazon.yaml"
OUT = REPO / "portable_deepconn"
OUT.mkdir(exist_ok=True)


def write_utf8(path, text):
    Path(path).write_text(text, encoding="utf-8")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# 1) Config gốc
cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
write_utf8(
    OUT / "deepconn_amazon_config.yaml",
    yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
)

# 2) Seeds metadata
seeds = (42, 100, 2024)
write_utf8(
    OUT / "seeds.json",
    json.dumps(
        {
            "seeds": list(seeds),
            "note": "run_multiseed.py không lưu cfg ra file; cfg gốc lấy từ "
            "configs/deepconn_amazon.yaml (dòng 26) và seed do script "
            "gán tại dòng 242. Ba state_dict dùng chung config này.",
        },
        indent=2,
        ensure_ascii=False,
    ),
)

# 3) Kiểm shape 3 seed khớp nhau
sds = {
    s: torch.load(MULTI / f"seed_{s}" / "best_model.pt", map_location="cpu")
    for s in seeds
}
keys0 = list(sds[42].keys())
for s in seeds[1:]:
    if list(sds[s].keys()) != keys0:
        raise SystemExit(f"Key khác ở seed {s}")
    for k in keys0:
        if sds[s][k].shape != sds[42][k].shape:
            raise SystemExit(
                f"Shape lệch ở seed {s}, key {k}: "
                f"{tuple(sds[s][k].shape)} vs {tuple(sds[42][k].shape)}"
            )
print(f"✓ 3 seed cùng cấu trúc: {len(keys0)} key")

# 4) Lưu state_dict thuần + hash
hashes = {"config": sha(OUT / "deepconn_amazon_config.yaml")}
for s in seeds:
    dst_dir = OUT / f"seed_{s}"
    dst_dir.mkdir(exist_ok=True)
    torch.save(sds[s], dst_dir / "deepconn_state_dict.pt")
    hashes[f"seed_{s}"] = sha(dst_dir / "deepconn_state_dict.pt")

# 5) Env
write_utf8(
    OUT / "env.json",
    json.dumps(
        {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "platform": platform.platform(),
        },
        indent=2,
    ),
)

# 6) Hash embedding
for f in ("item_emb.npy", "train_review_emb.npy"):
    p = REPO / f
    if p.exists():
        hashes[f] = sha(p)
write_utf8(OUT / "sha256.json", json.dumps(hashes, indent=2))

print("Đã xuất:")
for p in sorted(OUT.rglob("*")):
    if p.is_file():
        print(" ", p.relative_to(OUT))
