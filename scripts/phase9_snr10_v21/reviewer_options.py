"""Opt-in checkpoint policies for v2.1 reviewer runs."""
import json
from pathlib import Path

ARTIFACT_CHOICES = ("EOG", "EMG", "ECG", "motion")


def add_zs_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--zs-fixed-ckpt", choices=ARTIFACT_CHOICES)
    group.add_argument("--zs-fixed-ckpt-json", type=Path, metavar="PATH")
    parser.add_argument("--clean-only", action="store_true")


def configure(args, parser):
    args.fixed_by_model = {}
    fixed = args.zs_fixed_ckpt or args.zs_fixed_ckpt_json
    if (fixed or args.clean_only) and args.track != "zeroshot":
        parser.error("fixed checkpoints and --clean-only require --track zeroshot")
    args.explicit_sleep_calibration = getattr(args, "sleep_snr_calib", None) is not None
    args.sleep_snr_calib = getattr(args, "sleep_snr_calib", None) or "nominal256"
    reuse = getattr(args, "ckpt_run_tag", None)
    if args.explicit_sleep_calibration and args.task != "sleep":
        parser.error("--sleep-snr-calib requires --task sleep")
    args.sleep_train_inband_rms = getattr(args, "sleep_train_inband_rms", False)
    if args.sleep_snr_calib == "decoder100_v2" or args.sleep_train_inband_rms:
        protected = {"track2_ft_snr10_cleanreg", "classical_snr10", "track1_zs_snr10"}
        if args.run_tag in protected or args.run_tag.endswith("_sleepcal100"):
            parser.error("Use a separate sleep run tag for decoder100_v2 or in-band training")
    if args.sleep_train_inband_rms and (args.task != "sleep" or args.track != "finetuned"):
        parser.error("--sleep-train-inband-rms requires sleep and --track finetuned")
    if reuse and (args.task != "sleep" or args.track != "finetuned"):
        parser.error("--ckpt-run-tag requires sleep and --track finetuned")
    if args.zs_fixed_ckpt_json:
        mapping = json.loads(args.zs_fixed_ckpt_json.read_text(encoding="utf-8"))
        for model in args.models:
            if not isinstance(mapping, dict) or mapping.get(model) not in ARTIFACT_CHOICES:
                parser.error(f"invalid or missing checkpoint for {model} in {args.zs_fixed_ckpt_json}")
            args.fixed_by_model[model] = mapping[model]
    elif args.zs_fixed_ckpt:
        args.fixed_by_model = dict.fromkeys(args.models, args.zs_fixed_ckpt)


def metadata(args, model):
    result = {}
    if args.clean_only:
        result["clean_only"] = True
    if args.clean_only or args.fixed_by_model:
        result["checkpoint_policy"] = ("source_selected" if args.zs_fixed_ckpt_json else
                                       "fixed" if args.zs_fixed_ckpt else "artifact_matched")
        if model in args.fixed_by_model:
            result["checkpoint_artifact"] = args.fixed_by_model[model]
    if getattr(args, "task", None) == "sleep" and (
        args.explicit_sleep_calibration or args.clean_only or args.fixed_by_model or args.ckpt_run_tag
    ):
        result["snr_calibration"] = args.sleep_snr_calib
        if args.track == "finetuned":
            result["ckpt_run_tag"] = args.ckpt_run_tag or args.run_tag
    if getattr(args, "task", None) == "sleep" and (
        args.sleep_snr_calib == "decoder100_v2" or getattr(args, "sleep_train_inband_rms", False)
    ):
        result["sleep_train_inband_rms"] = bool(getattr(args, "sleep_train_inband_rms", False))
    return result


def shard_complete(args, path):
    """Protect resumed reviewer runs against a different selection or calibration."""
    from common import is_shard_complete

    expected = metadata(args, path.parent.name)
    ssvep = getattr(args, "task", None) == "ssvep"
    sleep = getattr(args, "task", None) == "sleep"
    if not expected and not ssvep and not sleep:
        return is_shard_complete(path)
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return False
    if data.get("status") != "complete":
        return False
    keys = {"clean_only", "checkpoint_policy", "checkpoint_artifact", "ckpt_run_tag"}
    if sleep:
        keys.add("snr_calibration")
        if (data.get("sleep_train_inband_rms", False) != expected.get("sleep_train_inband_rms", False)
                or (data.get("snr_calibration") == "decoder100_v2" and not expected)):
            raise ValueError(f"Sleep settings differ from completed shard {path}. Use a separate run tag.")
    if ssvep and data.get("ssvep_no_double_resample", False) != getattr(args, "ssvep_no_double_resample", False):
        raise ValueError(f"SSVEP sampling differs from completed shard {path}. Use a separate run tag.")
    if expected and any(data.get(k) != expected.get(k) for k in keys):
        raise ValueError(f"Reviewer settings differ from completed shard {path}. Use a separate run tag.")
    return True
