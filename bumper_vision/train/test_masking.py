"""Checks of the ignore.json masking in train.py. CPU only: .venv/bin/python test_masking.py"""

import numpy as np
import torch
import train
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel


def model():
    torch.manual_seed(0)
    net = DetectionModel("yolo11n.yaml", nc=2, verbose=False)
    net.args = get_cfg()
    return net.train()


def batch(region_cls):
    centre = [[0.25, 0.25, 0.2, 0.2]]
    rows = [[0, 0.75, 0.75, 0.1, 0.1]] + [[region_cls, *centre[0]]]
    rows = torch.tensor(rows)
    return {"batch_idx": torch.zeros(len(rows)), "cls": rows[:, :1], "bboxes": rows[:, 1:]}


def test_regions_follow_the_image():
    label = {"im_file": "a/b.jpg", "shape": (360, 640), "cls": np.zeros((1, 1), np.float32), "bboxes": np.full((1, 4), 0.5, np.float32)}
    train.add_regions([label], {"b.jpg": [[1, 64, 36, 128, 72]]}, nc=2)
    assert label["cls"].ravel().tolist() == [0, 3]
    assert np.allclose(label["bboxes"][1], [0.15, 0.15, 0.1, 0.1])


def test_region_scores_get_no_gradient_for_their_class_only():
    net = model()
    loss = train.MaskedLoss(net)
    preds = net(torch.rand(1, 3, 640, 640))
    preds["scores"].retain_grad()
    total, _ = loss(preds, batch(2))
    total.sum().backward()
    grad = preds["scores"].grad[0]
    hidden = loss.hidden(preds, torch.zeros(1), torch.tensor([[2.0]]), torch.tensor([[0.25, 0.25, 0.2, 0.2]]))[0]
    assert hidden[:, 0].sum() > 20 and not hidden[:, 1].any()
    assert (grad[0, hidden[:, 0]] == 0).all()
    assert (grad[1, hidden[:, 0]] != 0).all()
    assert (grad[0, ~hidden[:, 0]] != 0).sum() > 0.9 * (~hidden[:, 0]).sum()


def test_without_regions_the_loss_is_ultralytics():
    net = model()
    preds = net(torch.rand(1, 3, 640, 640))
    plain = {k: v[:1] for k, v in batch(2).items()}
    ours, _ = train.MaskedLoss(net)(preds, plain)
    theirs, _ = train.v8DetectionLoss(net)(preds, plain)
    assert torch.equal(ours, theirs)


def test_a_region_lowers_only_the_score_loss():
    net = model()
    preds = net(torch.rand(1, 3, 640, 640))
    masked, _ = train.MaskedLoss(net)(preds, batch(2))
    plain, _ = train.MaskedLoss(net)(preds, {k: v[:1] for k, v in batch(2).items()})
    assert masked[1] < plain[1]
    assert torch.equal(masked[[0, 2]], plain[[0, 2]])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
