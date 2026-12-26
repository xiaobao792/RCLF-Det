import os
from functools import lru_cache, wraps
from pathlib import Path


def _no_download(*args, **kwargs):
    raise FileNotFoundError("Automatic downloads are off. See the resource links in README.md.")


def _font(font="Arial.ttf"):
    from matplotlib import get_data_path
    return Path(font) if Path(font).is_file() else Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"


def _memory_cache(prefix, path, data, version):
    data["version"] = version


@lru_cache(maxsize=1)
def setup():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      WANDB_MODE="disabled", MPLBACKEND="Agg")
    import torch
    import ultralytics
    if ultralytics.__version__ != "8.4.142":
        raise RuntimeError("RCLF-Det requires ultralytics==8.4.142. See requirements.txt.")
    from ultralytics.data import dataset, utils
    from ultralytics.nn.autobackend import AutoBackend
    from ultralytics.utils import checks, downloads, plotting

    downloads.safe_download = _no_download
    checks.check_font = utils.check_font = plotting.check_font = _font
    dataset.save_dataset_cache_file = _memory_cache
    warmup = AutoBackend.warmup

    @wraps(warmup)
    def finite_warmup(self, imgsz=(1, 3, 640, 640), im=None):
        if im is None and self.device.type == "cuda":
            im = torch.zeros(imgsz, dtype=torch.float16 if self.fp16 else torch.float32,
                             device=self.device)
        return warmup(self, imgsz=imgsz, im=im)

    AutoBackend.warmup = finite_warmup


def load_model(dataset, weights):
    import torch
    from models import build_model

    model = build_model(dataset)
    state = torch.load(Path(weights).expanduser(), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()
