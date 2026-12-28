from contextlib import contextmanager
from copy import deepcopy
import random
import time

import numpy as np
import torch
from torch import nn
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils import LOGGER, nms
from ultralytics.utils.torch_utils import unwrap_model

from .postprocess import extract_candidates, postprocess_hard_candidates


def flags(pred, boxes, classes):
    wh = np.maximum(np.minimum(boxes[:, None, 2:], pred[None, :, 2:4]) -
                    np.maximum(boxes[:, None, :2], pred[None, :, :2]), 0)
    inter = wh.prod(2)
    a = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(1)
    b = np.maximum(pred[:, 2:4] - pred[:, :2], 0).prod(1)
    overlap = inter / (a[:, None] + b[None, :] - inter + 1e-7)
    overlap *= classes[:, None] == pred[None, :, 5]
    out = np.zeros((len(pred), 10), bool)
    for k, threshold in enumerate(np.linspace(.5, .95, 10, dtype=np.float32)):
        match = np.array(np.nonzero(overlap >= threshold)).T
        if len(match) > 1:
            match = match[overlap[match[:, 0], match[:, 1]].argsort()[::-1]]
            match = match[np.unique(match[:, 1], return_index=True)[1]]
            match = match[np.unique(match[:, 0], return_index=True)[1]]
        if len(match):
            out[match[:, 1], k] = True
    return out


class NativeInference(nn.Module):
    def __init__(self, owner):
        super().__init__()
        head = owner.model[-1]
        if head.nc != 10 or head.reg_max != 16 or head.end2end:
            raise ValueError('Require native single-head, ten-class RCLF-Det-S with DFL16')
        self.owner = owner.eval()
        self.names, self.stride = owner.names, owner.stride
        self.end2end = False

    def forward(self, image):
        decoded = self.owner(image)
        if isinstance(decoded, tuple):
            decoded = decoded[0]
        if not isinstance(decoded, torch.Tensor) or decoded.ndim != 3 or decoded.shape[1] != 14:
            raise ValueError('Require native decoded [B,14,N] xywh plus class probabilities')
        return decoded


METRIC_KEYS = ('metrics/precision(B)', 'metrics/recall(B)',
               'metrics/mAP50(B)', 'metrics/mAP75(B)', 'metrics/mAP50-95(B)')


def _device(value):
    value = str(value)
    return torch.device('cuda:' + value if value.isdigit() else value)


def _ap_table(tp, confidence, predicted, truth):
    order = np.argsort(-confidence)
    tp, predicted = tp[order], predicted[order]
    classes, counts = np.unique(truth, return_counts=True)
    table = np.zeros((len(classes), 10), dtype=np.float64)
    grid = np.linspace(0, 1, 101)
    for row, category in enumerate(classes):
        selected = predicted == category
        if not selected.any():
            continue
        true_positive = tp[selected].cumsum(0)
        false_positive = (1 - tp[selected]).cumsum(0)
        recall = true_positive / (counts[row] + 1e-16)
        precision = true_positive / (true_positive + false_positive)
        for column in range(10):
            r = np.concatenate(([0.], recall[:, column], [recall[-1, column]], [1.]))
            p = np.concatenate(([1.], precision[:, column], [0.], [0.]))
            p = np.flip(np.maximum.accumulate(np.flip(p)))
            table[row, column] = np.trapezoid(np.interp(grid, r, p), grid)
    return classes, table


@contextmanager
def _preserve_rng(device, dataloader):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    generator = getattr(dataloader, 'generator', None)
    generator_state = generator.get_state() if generator is not None else None
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        if generator_state is not None:
            generator.set_state(generator_state)


class ValidationMetrics(DetectionValidator):
    area = None

    def update_metrics(self, preds, batch):
        if self.area is not None:
            self.area.add(preds, batch)
        super().update_metrics(preds, batch)


class DenseValidator(ValidationMetrics):
    def postprocess(self, preds):
        results = nms.non_max_suppression(
            preds, conf_thres=self.args.conf, iou_thres=self.args.iou,
            multi_label=True, max_det=self.args.max_det, max_time_img=float("inf"),
            agnostic=self.args.single_cls or self.args.agnostic_nms, end2end=self.end2end,
        )
        return [dict(bboxes=row[:, :4], conf=row[:, 4], cls=row[:, 5], extra=row[:, 6:])
                for row in results]


class HardValidator(ValidationMetrics):
    metric_keys = METRIC_KEYS

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks=None,
                 max_images=None, split='val'):
        callbacks = {key: list(value) for key, value in _callbacks.items()} if _callbacks else None
        super().__init__(dataloader=dataloader, save_dir=save_dir, args=args,
                         _callbacks=callbacks)
        if max_images not in (None, 4):
            raise ValueError('max_images is None (full) or 4 (smoke tests only)')
        if split not in ('val', 'test'):
            raise ValueError('Require split=val or test')
        self.eval_split = split
        self.max_images = max_images
        self.args.batch, self.args.imgsz, self.args.rect = 4, 640, True
        self.args.conf, self.args.iou, self.args.max_det = .001, .7, 902
        self.args.nms, self.args.single_cls, self.args.agnostic_nms = True, False, False
        self.args.augment, self.args.save_json, self.args.save_txt = False, False, False
        self.args.plots, self.args.workers, self.args.cache = False, 0, False
        self.args.compile, self.args.fraction = False, 1.0
        self.args.split = split

    def get_desc(self):
        return 'RCLF-Det-S'

    def _prepare_batch(self, si, batch):
        from ultralytics.utils import ops
        selected = batch['batch_idx'] == si
        classes = batch['cls'][selected].squeeze(-1)
        boxes = batch['bboxes'][selected]
        shape = batch['img'].shape[2:]
        if len(classes):
            boxes = ops.xywh2xyxy(boxes) * torch.tensor(shape, device=boxes.device)[[1, 0, 1, 0]]
        return dict(cls=classes, bboxes=boxes, ori_shape=batch['ori_shape'][si],
                    imgsz=shape, ratio_pad=batch['ratio_pad'][si], im_file=batch['im_file'][si])

    def postprocess(self, decoded):
        predictions = []
        for raw in decoded:
            candidates, shifted = extract_candidates(raw, nc=10, conf=.001)
            value = postprocess_hard_candidates(candidates, shifted, conf=.001,
                                                iou=.7, max_nms=30000, max_det=902)
            predictions.append(dict(bboxes=value[:, :4], conf=value[:, 4],
                                    cls=value[:, 5], extra=value[:, 6:]))
        return predictions

    def _process_batch(self, preds, batch):
        values = torch.cat((preds['bboxes'], preds['conf'][:, None], preds['cls'][:, None]), 1)
        return {'tp': flags(values.detach().cpu().numpy(),
                            batch['bboxes'].float().cpu().numpy(),
                            batch['cls'].cpu().numpy())}

    def get_stats(self):
        parts = self.metrics.stats
        arrays = {key: np.concatenate(parts[key], axis=0)
                  for key in ('tp', 'conf', 'pred_cls', 'target_cls')}
        tp, confidence, predicted, truth = (arrays[key] for key in
                                           ('tp', 'conf', 'pred_cls', 'target_cls'))
        self.metrics.process(save_dir=self.save_dir, plot=False, on_plot=self.on_plot)
        classes, table = _ap_table(tp, confidence, predicted, truth)
        if not len(classes):
            raise ValueError('No ground-truth classes; AP is undefined')
        self.metrics.box.all_ap = table
        self.metrics.box.ap_class_index = classes.astype(int)
        self.metrics.box.nc = len(self.names)
        result = self.metrics.results_dict
        result['metrics/mAP50(B)'] = float(table[:, 0].mean())
        result['metrics/mAP75(B)'] = float(table[:, 5].mean())
        result['metrics/mAP50-95(B)'] = float(table.mean())
        result['fitness'] = result['metrics/mAP50-95(B)']
        if not all(np.isfinite(float(value)) for value in result.values()):
            raise FloatingPointError('Validation produced a non-finite metric')
        self.metrics.clear_stats()
        return {key: float(value) for key, value in result.items()}

    def print_results(self):
        p, r, ap50, ap_all = self.metrics.mean_results()
        LOGGER.info('images=%d GT=%d P=%.5f R=%.5f AP50=%.4f%% AP50:95=%.4f%%',
                    self.seen, int(self.metrics.nt_per_class.sum()),
                    p, r, ap50*100, ap_all*100)

    def _graph(self, source):
        owner = (deepcopy(unwrap_model(source)).cpu().float()
                 .to(memory_format=torch.contiguous_format).eval().requires_grad_(False))
        if hasattr(owner, 'criterion'):
            del owner.criterion
        if self.device.type == 'cuda':
            owner.half().float()
        for name, value in owner.state_dict().items():
            if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                raise FloatingPointError(f'Non-finite deployment tensor after checkpoint-precision conversion: {name}')
        return NativeInference(owner).eval().requires_grad_(False)

    def __call__(self, trainer=None, model=None, **kwargs):
        self.training = trainer is not None
        if self.training and self.eval_split != 'val':
            raise ValueError('Training/model selection may only use val')
        if self.training and self.max_images is not None and not getattr(trainer, 'engineering', False):
            raise ValueError('Training validation must use the complete validation set')
        if self.training:
            if int(getattr(trainer, 'world_size', 1)) > 1:
                raise ValueError('Validation during training requires a single GPU')
            source = trainer.ema.ema if trainer.ema is not None else trainer.model
            self.device, self.data = trainer.device, trainer.data
            self.dataloader = trainer.test_loader
        else:
            self.device = _device(self.args.device if self.args.device is not None else "cpu")
            if not isinstance(model, nn.Module):
                raise TypeError("Pass the assembled RCLF-Det-S model")
            source = model
            if self.data is None:
                self.data = check_det_dataset(self.args.data, autodownload=False)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('Use CPU or CUDA for validation')
        if self.training and self.dataloader.batch_size != 4:
            raise ValueError('Trainer must construct its rect validation loader with batch=4')
        started = time.perf_counter()
        with _preserve_rng(self.device, self.dataloader), torch.inference_mode():
            graph = self._graph(source)
            graph = graph.half() if self.device.type == 'cuda' else graph.float()
            graph.to(self.device)
            self.args.quantize = 16 if self.device.type == 'cuda' else None
            self.stride = max(32, int(graph.stride.max()))
            if self.dataloader is None:
                self.dataloader = self.get_dataloader(self.data[self.eval_split], 4)
            if self.max_images is not None and hasattr(self.dataloader, 'reset'):
                self.dataloader.reset()
            if self.dataloader.batch_size != 4 or not self.dataloader.dataset.rect:
                raise ValueError('Expected rectangular batches of four images')
            expected = min(self.max_images or len(self.dataloader.dataset), len(self.dataloader.dataset))
            self.init_metrics(graph)
            self.run_callbacks('on_val_start')
            for batch_i, batch in enumerate(self.dataloader):
                if self.seen >= expected:
                    break
                self.batch_i = batch_i
                if self.max_images is None and len(batch['im_file']) != min(4, expected - self.seen):
                    raise ValueError('Unexpected validation batch size')
                self.run_callbacks('on_val_batch_start')
                image = batch['img'].to(self.device, dtype=next(graph.parameters()).dtype) / 255
                decoded = graph(image)
                predictions = self.postprocess(decoded)
                self.update_metrics(predictions, batch)
                self.run_callbacks('on_val_batch_end')
                if self.seen % 16 == 0 or self.seen == expected:
                    elapsed = time.perf_counter() - started
                    print(f'\r\033[KVisDrone validation {self.seen}/{expected}, {elapsed:.1f}s elapsed, '
                          f'{elapsed/self.seen*(expected-self.seen):.1f}s remaining', end='', flush=True)
            if self.seen != expected:
                raise ValueError(f'Incomplete validation: {self.seen}/{expected}')
            print(flush=True)
            stats = self.get_stats()
            self.print_results()
            self.metrics.speed = self.speed
            self.metrics.save_dir = self.save_dir
            self.run_callbacks('on_val_end')
        return stats
