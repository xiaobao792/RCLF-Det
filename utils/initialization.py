import hashlib
from io import BytesIO
from pathlib import Path

import torch

COCO_SHA256 = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
SHARED_LAYERS = (0, 1, 2, 4, 6, 8, 9, 10, 13, 16)


@torch.no_grad()
def initialize_from_coco(model, path):
    path = Path(path).expanduser()
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != COCO_SHA256:
        raise ValueError(f"Unexpected checkpoint {path}. Use the COCO yolo11s.pt linked in the README.")
    checkpoint = torch.load(BytesIO(data), map_location="cpu", weights_only=False)
    source = (checkpoint.get("ema") or checkpoint["model"]).float()

    def transfer(src, dst):
        tensors = src.state_dict()
        for key, value in dst.state_dict().items():
            if value.shape == tensors[key].shape:
                value.copy_(tensors[key])

    for index in SHARED_LAYERS:
        transfer(source.model[index], model.model[index])

    src_head, dst_head = source.model[-1], model.model[-1]
    transfer(src_head.cv2[1], dst_head.cv2[1])
    transfer(src_head.cv3[1], dst_head.cv3[1])
    transfer(src_head.dfl, dst_head.dfl)

    lookup = {name.strip().lower(): i for i, name in source.names.items()}
    for index, name in model.names.items():
        source_id = lookup.get(name.strip().lower())
        if source_id is not None:
            dst_head.cv3[1][-1].bias[index].copy_(src_head.cv3[1][-1].bias[source_id])
