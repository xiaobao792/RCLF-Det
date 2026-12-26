import numpy as np
import torch


def _validate_options(conf, iou, max_nms, max_det):
    if not 0 <= conf <= 1 or not 0 <= iou <= 1:
        raise ValueError("conf and iou must be in [0, 1]")
    if int(max_nms) != max_nms or int(max_det) != max_det or min(max_nms, max_det) < 1:
        raise ValueError("max_nms and max_det must be positive integers")


@torch.no_grad()
def extract_candidates(decoded_per_image, *, nc=10, conf=.001, max_wh=7680.):
    if not isinstance(decoded_per_image, torch.Tensor) or decoded_per_image.ndim != 2:
        raise ValueError("decoded_per_image must be a tensor [4+nc, queries]")
    if nc < 1 or int(nc) != nc or decoded_per_image.shape[0] != 4 + nc:
        raise ValueError("decoded_per_image channel count must equal 4+nc")
    if not decoded_per_image.is_floating_point() or not 0 <= conf <= 1 or max_wh <= 0:
        raise ValueError("floating decoder, conf in [0,1], positive max_wh required")
    raw = decoded_per_image.detach().transpose(0, 1)
    if not torch.isfinite(raw).all():
        raise ValueError("decoded candidates contain NaN/Inf")
    xy = raw[:, :2]
    wh = raw[:, 2:4] / 2
    boxes = torch.empty_like(raw[:, :4])
    boxes[:, :2], boxes[:, 2:] = xy - wh, xy + wh
    eligible = raw[:, 4:].amax(1) > conf
    boxes, scores = boxes[eligible], raw[eligible, 4:]
    if nc > 1:
        query, cls = torch.where(scores > conf)
        candidates = torch.cat((boxes[query], scores[query, cls, None], cls[:, None].float()), 1)
    else:
        candidates = torch.cat((boxes, scores, torch.zeros_like(scores).float()), 1)
    candidates = candidates.cpu().float().contiguous()
    shifted = candidates[:, :4] + candidates[:, 5:6] * float(max_wh)
    array = candidates.numpy()
    return array, shifted.numpy(), {
        "input_queries": int(raw.shape[0]), "eligible_queries": int(eligible.sum()),
        "candidates": len(array), "decoder_dtype": str(decoded_per_image.dtype),
        "candidate_dtype": "float32", "multi_label": True,
        "strict_confidence": True, "class_offset": float(max_wh),
    }


@torch.no_grad()
def postprocess_hard_candidates(candidates, shifted, *, conf=.001, iou=.7,
                                max_nms=30000, max_det=902):
    _validate_options(conf, iou, max_nms, max_det)
    candidates = np.asarray(candidates, dtype=np.float32)
    shifted = np.asarray(shifted, dtype=np.float32)
    if candidates.ndim != 2 or candidates.shape[1] != 6 or shifted.shape != (len(candidates), 4):
        raise ValueError('Require Nx6 candidates and matching class-offset boxes')
    if not np.isfinite(candidates).all() or not np.isfinite(shifted).all():
        raise FloatingPointError('Nonfinite Hard-NMS input')
    if len(candidates) and not (candidates[:, 4] > conf).all():
        raise ValueError('Candidates must satisfy the same strict confidence filter')
    if len(candidates) > max_nms:
        selected = torch.from_numpy(candidates[:, 4]).argsort(descending=True)[:max_nms].numpy()
        candidates, shifted = candidates[selected], shifted[selected]
    if not len(candidates):
        return torch.empty((0, 6), dtype=torch.float32)
    from torchvision.ops import nms
    kept = nms(torch.from_numpy(shifted.copy()),
               torch.from_numpy(candidates[:, 4].copy()), iou)[:max_det]
    return torch.from_numpy(candidates[kept.numpy()].copy())
