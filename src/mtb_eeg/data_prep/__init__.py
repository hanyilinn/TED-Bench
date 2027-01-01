"""Local-only converters for licensed inputs."""
from mtb_eeg.config import paths

SOURCES = {
    "bcic_iv_2a": ("bcic_iv_2a", "https://bbci.de/competition/iv/ (A01T.gdf, A01E.gdf, A01E.mat etc.)"),
    "openbmi": ("openbmi/raw", "https://doi.org/10.5524/100542 (MI sessions 1 and 2)"),
    "deap": (
        "deap/data_preprocessed_python",
        "DEAP paper: https://doi.org/10.1109/T-AFFC.2011.15. "
        "Ask the co-author for the current access procedure via "
        "https://www.qmul.ac.uk/eecs/people/profiles/patrasioannis.html "
        "and obtain trusted s01.dat through s32.dat after approval.",
    ),
    "sleep": ("sleep", "https://physionet.org/content/sleep-edfx/ and https://ceams-carsm.ca/en/MASS/ (PSG and annotations)"),
    "ssvep_benchmark": ("ssvep/BenchData", "http://bci.med.tsinghua.edu.cn/download.html (Benchmark S1.mat to S35.mat)"),
    "ssvep_beta": ("ssvep/BETA", "http://bci.med.tsinghua.edu.cn/download.html (BETA S1.mat to S70.mat)"),
    "artifacts": ("artifacts", "https://github.com/ncclabsustech/EEGdenoiseNet and https://physionet.org/content/mitdb/1.0.0/ and https://physionet.org/content/motion-artifact/1.0.0/"),
}


def run(args):
    from . import cohorts
    cfg = paths()
    for name in (SOURCES if args.dataset == "all" else [args.dataset]):
        subdir, source = SOURCES[name]
        raw = cfg.data_root / subdir
        cache = cfg.cache_root
        try:
            if not raw.is_dir():
                raise FileNotFoundError(raw)
            if name == "artifacts":
                from . import artifacts
                cache = artifacts.prepare(raw, cache, args.allow_unverified)
            elif name == "sleep":
                cohorts.sleep(raw, cache)
            elif name == "deap":
                from .._runtime.deap.prepare_data_DEAP import prepare, DEV, EVAL
                prepare(raw, cache/"deap", sorted(DEV+EVAL))
            elif name.startswith("ssvep"):
                cohorts.ssvep(raw, cache, name == "ssvep_beta")
            else:
                cohorts.motor(raw, cache, name == "openbmi")
        except (OSError, ValueError, ImportError, KeyError, RuntimeError) as exc:
            raise SystemExit(f"{name}: {exc}\nInstall .[prepare] and place official inputs in {raw}\n{source}") from None
        print(f"{name}: {cache}")
    return 0


def register(sub):
    p = sub.add_parser("prepare", help="Convert local official data into TED-Bench caches",
                       description="Use TED_BENCH_DATA_DIR for inputs and TED_BENCH_CACHE_DIR for caches.")
    p.add_argument("dataset", choices=[*SOURCES, "all"])
    p.add_argument("--allow-unverified", action="store_true",
                   help="Isolate rebuilt artifact arrays outside the official evaluation cache")
    p.set_defaults(func=run)
