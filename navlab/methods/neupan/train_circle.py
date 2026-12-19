"""Retrain the upstream DUNE network for the assignment-A footprint."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from shapely.geometry import Point, Polygon
from .common import robot_config
from neupan.robot import robot
from neupan.blocks import ObsPointNet
from neupan.blocks.dune_train import DUNETrain, PointDataset
from neupan.configuration import np_to_tensor


def sample_points(count, seed):
    rng = np.random.default_rng(seed)
    broad = rng.uniform(-6, 6, (count // 2, 2))
    theta = rng.uniform(-np.pi, np.pi, count - len(broad))
    radius = rng.uniform(0.205, 1.2, len(theta))
    near = np.column_stack([radius * np.cos(theta), radius * np.sin(theta)])
    return np.vstack([broad, near])


class CircleTrainer(DUNETrain):
    def generate_data_set(self, data_size=8000, data_range=None):
        points = sample_points(data_size, 0)
        results = []
        for i, point in enumerate(points):
            results.append(self.process_data(point.reshape(2, 1)))
            if i % 1000 == 0:
                print(f"distance labels {i}/{data_size}", flush=True)
        return PointDataset(*map(list, zip(*results)))


def validate(model, geometry):
    points = sample_points(2000, 1701)
    polygon = Polygon(geometry.vertices.T)
    exact = np.array([polygon.distance(Point(p)) for p in points])
    with torch.no_grad():
        mu = model(np_to_tensor(points))
        g = np_to_tensor(geometry.G)
        h = np_to_tensor(geometry.h).reshape(-1)
        estimate = (mu * (np_to_tensor(points) @ g.T - h)).sum(1).numpy()
        dual_norm = torch.linalg.vector_norm(mu @ g, dim=1).numpy()
    error = estimate - exact
    near = np.linalg.norm(points, axis=1) < 1.0
    return dict(holdout_count=len(points), holdout_seed=1701,
                distance_mae_m=float(np.mean(np.abs(error))),
                distance_p95_abs_error_m=float(np.percentile(np.abs(error), 95)),
                distance_max_overestimate_m=float(error.max()),
                near_distance_mae_m=float(np.mean(np.abs(error[near]))),
                near_distance_p95_abs_error_m=float(np.percentile(np.abs(error[near]), 95)),
                near_distance_max_overestimate_m=float(error[near].max()),
                dual_norm_max=float(dual_norm.max()),
                note="Empirical learned-distance error; not a formal collision certificate.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--output", type=Path, required=True, help="New directory for retrained weights")
    args = parser.parse_args()
    model_path = args.output / "circle_r020_16gon.pth"
    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    model_path.parent.mkdir(parents=True, exist_ok=False)
    geometry = robot(**robot_config())
    model = ObsPointNet(2, geometry.G.shape[0])
    trainer = CircleTrainer(model, np_to_tensor(geometry.G), np_to_tensor(geometry.h), str(model_path.parent))
    start = time.perf_counter()
    checkpoint = trainer.start(data_size=8000, data_range=[-6, -6, 6, 6],
                               batch_size=512, epoch=args.epochs, valid_freq=100,
                               save_freq=args.epochs, lr=0.001,
                               lr_decay=0.5, decay_freq=400, save_loss=True)
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    model.eval()
    torch.save(model.state_dict(), model_path)
    report = dict(seed=0, epochs=args.epochs, data_size=8000, batch_size=512,
                  sample_distribution="50% uniform [-6,6]^2; 50% polar radius [0.205,1.2]",
                  geometry=robot_config(), training_wall_s=time.perf_counter()-start,
                  validation=validate(model, geometry))
    (model_path.parent / "training_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
