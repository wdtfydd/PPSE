import tempfile
import unittest
from types import SimpleNamespace

import torch
import yaml

from ppse import PPSE, PPSELoss
from ppse.__main__ import batch, example
from ppse.checkpoint import load
from ppse.kalman_filter import smooth
from ppse.loss import project
from ppse.metrics import joint_errors
from ppse.model import rollout

torch.set_num_threads(1)


class TestPPSE(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(314)
        with open("configs/smoke.yaml") as f:
            self.config = yaml.safe_load(f)["model"]
        self.data = batch(example(12), "cpu")

    def test_filter(self):
        p = torch.zeros(2, 5, 17, 3)
        p[0, ..., :2] = 100
        p[..., 2] = 1
        p[:, 2] = float("nan")
        p[:, 4, ..., :2] = 50
        dt = torch.full((2, 5), 1 / 30)
        dt[:, 4] = 1
        x = smooth(p, dt)
        self.assertTrue((x[0, :4] == 100).all())
        self.assertTrue((x[1, :4] == 0).all())
        self.assertTrue((x[:, 4] == 50).all())

    def test_attention_and_backward(self):
        net = PPSE(**self.config)
        out = net(self.data)
        self.assertNotIn("trans_world", out)
        self.assertEqual(out["pose"].shape, (1, 5, 24, 6))
        self.assertTrue(torch.allclose(out["attention"].sum(-1), torch.ones(1, 5)))
        self.assertGreater(out["attention"].std().item(), 0)
        loss, terms = PPSELoss()(out, self.data)
        self.assertEqual(len(terms), 4)
        loss.backward()
        self.assertGreater(net.fuse.attend.in_proj_weight.grad[:16].norm().item(), 0)
        self.assertTrue(
            all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
        )
        self.data["tokens"] = self.data["tokens"][:, :, :1]
        with self.assertRaises(ValueError):
            net(self.data)

    def test_prefix(self):
        net = PPSE(**self.config).eval()
        before = net(self.data)["pose"]
        self.data["tokens"][:, -1] += 500
        self.data["keypoints"][:, -1] += 500
        after = net(self.data)["pose"]
        self.assertTrue(torch.equal(before[:, :-1], after[:, :-1]))

    def test_global(self):
        class Body:
            def get_output(self, **kw):
                self.rotation = kw["body_pose"]
                return SimpleNamespace(
                    joints=torch.zeros(5, 17, 3),
                    feet=torch.zeros(5, 4, 3),
                    vertices=torch.zeros(5, 10, 3),
                )

        net = PPSE(**self.config, global_motion=True)
        out = net(self.data, Body())
        self.assertEqual(out["trans_world"].shape, (1, 5, 3))
        self.assertTrue(out["trans_world"].isfinite().all())
        self.data["gt_world"] = torch.zeros_like(out["trans_world"])
        self.data["gt_contact"] = torch.zeros_like(out["contact"])
        loss, _ = PPSELoss(world=1, contact=1)(out, self.data)
        loss.backward()
        self.assertIsNotNone(net.trajectory_refiner.refiner.declayer1.weight.grad)
        root = self.data["init_root"].reshape(1, 1, 6).expand(1, 6, 6)
        _, position = rollout(root, torch.ones(1, 5, 3))
        self.assertTrue((position[:, -1] == 5).all())

    def test_ablation_and_transfer(self):
        net = PPSE(**self.config, fusion="concat", kalman=False)
        net(self.data)
        with tempfile.TemporaryDirectory() as tmp:
            path = tmp + "/partial.pt"
            key = "motion_encoder.embed_layer.weight"
            tensor = torch.zeros_like(net.state_dict()[key])
            torch.save({"model": {key: tensor, "other": tensor}}, path)
            from unittest.mock import patch

            with patch("builtins.print"):
                load(net, path, transfer=True)
            self.assertTrue(torch.equal(net.state_dict()[key], tensor))
            with self.assertRaises(RuntimeError):
                load(net, path)
        self.data.pop("tokens")
        PPSE(**self.config, fusion="none")(self.data)

    def test_geometry(self):
        camera = torch.tensor([1.0, 0.0, 0.0]).expand(1, 5, 3)
        self.data["bbox"][..., 0] += 30
        local, full = project(torch.zeros(1, 5, 17, 3), camera, self.data)
        self.assertTrue((local == 128).all())
        self.assertTrue(torch.allclose(full, torch.tensor([350.0, 240.0])))
        x = self.data["gt_joints"]
        errors = joint_errors(2 * x + 1, x)
        self.assertLess(errors["PA_MPJPE_mm"].max().item(), 0.001)
        self.assertGreater(errors["MPJPE_mm"].min().item(), 100)
