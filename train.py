import argparse
import os
import shutil

import torch
from ultralytics import YOLO


def train_model(args):
    run_dir = os.path.join(os.path.abspath(args.project), args.name)
    last = os.path.join(run_dir, "weights", "last.pt")
    best = os.path.join(run_dir, "weights", "best.pt")

    if os.path.exists(last):
        # Ultralytics sets epoch to -1 once a run has finished.
        if torch.load(last, map_location="cpu", weights_only=False)["epoch"] == -1:
            print(f"{run_dir} has already finished. Use a new --name to train again.")
            return
        print(f"Resuming {last}")
        YOLO(last).train(resume=True)
    else:
        # Fine-tune the existing knife detector. The final class layers are rebuilt for the new classes.
        YOLO(args.weights).train(
            data=args.data,
            epochs=args.epochs,
            imgsz=640,
            batch=args.batch,
            optimizer="AdamW",  # "auto" would ignore lr0
            lr0=args.lr0,
            cos_lr=True,
            patience=15,
            project=os.path.abspath(args.project),
            name=args.name,
            exist_ok=True,
        )

    os.makedirs("models", exist_ok=True)
    shutil.copy(best, args.output)
    print(f"Training complete! Saved best model to {args.output}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/xray_guns/xray.yaml")
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr0", type=float, default=0.0003)
    ap.add_argument("--project", default="runs/detect")
    ap.add_argument("--name", default="xray_guns_v1")
    # Not models/best.pt: compare the two before replacing the model the app uses.
    ap.add_argument("--output", default="models/best_guns.pt")
    train_model(ap.parse_args())
