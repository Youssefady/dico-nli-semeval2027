"""One-file runner for the whole project: works on Windows, macOS and Linux (VS Code, any terminal).

Usage (from the project folder, with the virtual environment active):
    python run_project.py setup        # download data + scorer, WordNet, build the encoder   (~5 min, once)
    python run_project.py baselines    # majority / TF-IDF / lexical baselines on dev          (~1 min)
    python run_project.py score        # official scores of the saved predictions (paper numbers)
    python run_project.py train        # train the submitted system B (3 seeds)               (CPU: ~15 min per seed)
    python run_project.py results      # ensemble + equivariant decoding of your trained runs, official scorer
    python run_project.py demo         # live demo on example pairs (trains 1 seed first if needed)
    python run_project.py demo --pair "a black puppy" "a dog"
    python run_project.py full         # every ablation (A-D x 3 seeds) + tables, error analysis, figures (CPU: ~3 h)
    python run_project.py test         # tests
Options: --seeds 13 42 2027   --device cpu|cuda|auto   (cpu = the paper's setting)
"""
from __future__ import annotations

import argparse
import glob
import io
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OFFICIAL = ROOT / "official"
MODEL_DIR = ROOT / "models" / "spacy-roberta-base"
DATA_REPO = "ilopezgazpio/SemEval-2027-Task-X-DiCo-NLI"
DATA_COMMIT = "2c3e909bfa263a583976d30e2f3fcfc43fedff20"
SPACY_WHEEL = ("https://github.com/explosion/spacy-models/releases/download/"
               "en_core_web_trf-3.8.0/en_core_web_trf-3.8.0-py3-none-any.whl")


def env(device: str) -> dict:
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + e.get("PYTHONPATH", "")
    e["PYTHONHASHSEED"] = "0"
    e["DICO_DEVICE"] = device
    e["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    e.setdefault("NLTK_ALLOW_PROXIED_URLOPEN", "1")
    e["PYTHONIOENCODING"] = "utf-8"
    return e


def run(args: list[str], device: str, check: bool = True, **kw):
    shown = " ".join(str(a) for a in args)
    print("\n>>", shown if len(shown) < 120 else shown[:117] + "...", flush=True)
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env(device), check=check, **kw)


def step_setup(a):
    # 1) official data + scorer (pinned commit); git if available, else a zip download
    if not (OFFICIAL / "final_data").exists():
        if shutil.which("git"):
            subprocess.run(["git", "clone", "--filter=blob:none", f"https://github.com/{DATA_REPO}.git",
                            str(OFFICIAL)], check=True)
            subprocess.run(["git", "-C", str(OFFICIAL), "checkout", "--quiet", DATA_COMMIT], check=True)
        else:
            url = f"https://github.com/{DATA_REPO}/archive/{DATA_COMMIT}.zip"
            print(">> downloading", url)
            z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read()))
            tmp = ROOT / "_official_tmp"
            z.extractall(tmp)
            next(tmp.iterdir()).rename(OFFICIAL)
            shutil.rmtree(tmp)
    print("[setup] official data:", OFFICIAL)
    # 2) WordNet
    run(["-c", "import nltk; assert nltk.download('wordnet', quiet=True) and nltk.download('omw-1.4', quiet=True); "
               "print('[setup] WordNet ready')"], a.device)
    # 3) encoder (RoBERTa-base from spaCy en_core_web_trf 3.8.0), converted + numerically checked
    if not (MODEL_DIR / "config.json").exists():
        try:
            import en_core_web_trf  # noqa: F401
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", SPACY_WHEEL], check=True)
        run(["scripts/convert_spacy_roberta.py", "--out", MODEL_DIR], a.device)
    print("[setup] done")


def need_setup():
    if not (OFFICIAL / "final_data").exists() or not (MODEL_DIR / "config.json").exists():
        sys.exit("Run `python run_project.py setup` first.")


def step_test(a):
    run(["-m", "pytest", "-q", "tests"], a.device)


def step_baselines(a):
    need_setup()
    run(["-m", "dico.baselines", "--out", "results/baselines"], a.device)


def step_score(a):
    need_setup()
    for f in sorted(glob.glob(str(ROOT / "results/predictions/*_ensemble_dev.csv"))):
        print("\n==", Path(f).name)
        run(["-m", "dico.evaluate", "--split", "dev", "--predictions", f], a.device)


def train_cfg(cfg, a, keep=False, out_root="results/runs"):
    for s in a.seeds:
        out = ROOT / out_root / f"{cfg}_s{s}"
        if (out / "probs_dev.npz").exists() and (not keep or (out / "best.pt").exists()):
            print(f"[skip] {out.name} already trained")
            continue
        e = env(a.device)
        e["DICO_KEEP_CKPT"] = "1" if keep else "0"
        print(f"\n>> training {cfg} seed {s} -> {out}", flush=True)
        subprocess.run([sys.executable, "-W", "ignore", "-m", "dico.train", "--config", f"configs/{cfg}.json",
                        "--seed", str(s), "--out", str(out)], cwd=ROOT, env=e, check=True)


def step_train(a):
    need_setup()
    train_cfg("B_pair", a)
    step_results(a)


def step_results(a, cfg="B_pair"):
    need_setup()
    code = f"""
import glob, numpy as np
from dico.data import load_split, write_predictions
from dico.train import decode
from dico.evaluate import score, headline
dev = load_split('dev')
zs = [np.load(f, allow_pickle=True) for f in sorted(glob.glob('results/runs/{cfg}_s*/probs_dev.npz'))]
assert zs, 'no trained runs found: run `python run_project.py train` first'
pa = np.mean([z['p_ab'] for z in zs], 0); pb = np.mean([z['p_ba'] for z in zs], 0)
for mode in ('independent', 'equivariant'):
    r = headline(score(dev, decode(pa, pb, mode), 'dev'))
    print(f'{cfg} ({{len(zs)}} seeds) {{mode:11s}}', {{k: round(100 * v, 1) for k, v in r.items()}})
write_predictions(dev, decode(pa, pb, 'equivariant'), 'results/predictions/my_{cfg}_equivariant_ensemble_dev.csv')
print('Paper (CPU, 3 seeds): W-F1 73.5 | SoftCons 90.3 | HardCons 77.6')
"""
    run(["-c", code], a.device)


def step_demo(a):
    need_setup()
    run_dir = ROOT / "results/demo/B_pair_s13"
    if not (run_dir / "best.pt").exists():
        print("[demo] training one model for the demo (kept on disk) ...")
        a2 = argparse.Namespace(**{**vars(a), "seeds": [13]})
        train_cfg("B_pair", a2, keep=True, out_root="results/demo")
    pairs = a.pair or [["anti-protest laws", "anti-protest law"], ["fall sick", "ill"],
                       ["a black puppy", "a dog"], ["a pony", "a brown horse"]]
    args = ["-W", "ignore", "scripts/demo.py", "--run", run_dir]
    for x, y in pairs:
        args += ["--pair", x, y]
    run(args, a.device)


def step_full(a):
    need_setup()
    for cfg in ("A_plain", "B_pair", "C_pair_cons", "D_full"):
        train_cfg(cfg, a)
    for mod in ("dico.aggregate", "dico.error_analysis", "dico.figures"):
        run(["-m", mod], a.device)
    run(["scripts/make_paper_tables.py"], a.device)
    print((ROOT / "results/summary.md").read_text(encoding="utf-8"))


STEPS = {"setup": step_setup, "test": step_test, "baselines": step_baselines, "score": step_score,
         "train": step_train, "results": step_results, "demo": step_demo, "full": step_full}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=list(STEPS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 2027])
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"))
    a = ap.parse_args()
    STEPS[a.step](a)


if __name__ == "__main__":
    main()
