"""손글씨 숫자 분류에서 배치 크기와 기울기 누적을 비교한다."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import Tensor, nn
from torch.optim import SGD


SEED = 42
TRAIN_SIZE = 1280
REFERENCE_BATCH_SIZE = 32
LEARNING_RATE = 0.1
EPOCHS = 5


@dataclass(frozen=True)
class TrainingResult:
    first_weight: Tensor
    steps: int
    test_correct: int | None = None


def prepare_data() -> tuple[Tensor, Tensor, Tensor, Tensor]:
    digits = load_digits()
    features = digits.images.reshape(-1, 64).astype(np.float32) / 16.0
    labels = digits.target.astype(np.int64)

    # 한 번 분할한 순서를 모든 방법과 에포크에서 그대로 사용한다.
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, train_size=TRAIN_SIZE, stratify=labels, random_state=SEED
    )
    return tuple(torch.from_numpy(array) for array in (x_train, x_test, y_train, y_test))


def make_model() -> nn.Sequential:
    return nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))


def capture_initial_state() -> dict[str, Tensor]:
    torch.manual_seed(SEED)
    model = make_model()
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def train(
    initial_state: dict[str, Tensor],
    x_train: Tensor,
    y_train: Tensor,
    *,
    micro_batch_size: int,
    accumulation_steps: int,
    epochs: int,
    test_data: tuple[Tensor, Tensor] | None = None,
) -> TrainingResult:
    model = make_model()
    model.load_state_dict(initial_state)
    model.train()
    criterion = nn.CrossEntropyLoss(reduction="mean")
    optimizer = SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.0)

    samples_per_update = micro_batch_size * accumulation_steps
    if len(x_train) < REFERENCE_BATCH_SIZE or len(x_train) % samples_per_update:
        raise ValueError("The training slice must contain only complete update groups.")
    if REFERENCE_BATCH_SIZE % samples_per_update:
        raise ValueError("The first 32 images must end at an update boundary.")

    steps = 0
    first_weight = None
    for epoch in range(epochs):
        for start in range(0, len(x_train), samples_per_update):
            end = start + samples_per_update
            # 첫 묶음 전에만 기울기를 지우고, 묶음 사이에는 누적을 유지한다.
            optimizer.zero_grad(set_to_none=True)
            for offset in range(start, end, micro_batch_size):
                stop = offset + micro_batch_size
                logits = model(x_train[offset:stop])
                loss = criterion(logits, y_train[offset:stop])
                (loss / accumulation_steps).backward()

            optimizer.step()
            steps += 1
            if epoch == 0 and end == REFERENCE_BATCH_SIZE:
                first_weight = model[0].weight.detach().clone()

    if first_weight is None:
        raise RuntimeError("The first-32 weight snapshot was not saved.")
    if test_data is None:
        return TrainingResult(first_weight, steps)

    x_test, y_test = test_data
    model.eval()
    with torch.inference_mode():
        # 평가도 8장씩 처리하며, 모든 실험에 동일한 방식을 적용한다.
        test_logits = torch.cat([model(batch) for batch in x_test.split(8)])
        test_correct = (test_logits.argmax(dim=1) == y_test).sum().item()
    return TrainingResult(first_weight, steps, test_correct)


def max_weight_difference(reference: Tensor, candidate: Tensor) -> float:
    return (reference - candidate).abs().max().item()


def save_baseline(directory: Path, initial_state: dict[str, Tensor], weight: Tensor) -> None:
    torch.save(initial_state, directory / "initial_state.pt")
    torch.save(weight, directory / "W_A.pt")


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_a_first32(directory: Path, x_train: Tensor, y_train: Tensor, test_count: int) -> None:
    initial_state = capture_initial_state()
    print(f"Training samples: {len(x_train)} | Test samples: {test_count}")
    result = train(
        initial_state, x_train[:REFERENCE_BATCH_SIZE], y_train[:REFERENCE_BATCH_SIZE],
        micro_batch_size=REFERENCE_BATCH_SIZE, accumulation_steps=1, epochs=1,
    )
    save_baseline(directory, initial_state, result.first_weight)
    print(f"A first 32: optimizer steps = {result.steps}, W_A shape = {tuple(result.first_weight.shape)}")
    initial_difference = max_weight_difference(initial_state["0.weight"], result.first_weight)
    print(f"Max |W_A - W_initial| = {initial_difference:.8e}")
    print(f"Saved {directory / 'W_A.pt'} and {directory / 'initial_state.pt'}")


def run_all(
    directory: Path, x_train: Tensor, y_train: Tensor, x_test: Tensor, y_test: Tensor
) -> None:
    initial_state = capture_initial_state()
    print("Prediction before training: C should be closest to A.")
    print(f"Training samples: {len(x_train)} | Test samples: {len(x_test)} | Epochs: {EPOCHS}")
    configurations = {"A": (32, 1), "B": (8, 1), "C": (8, 4)}
    results = {
        name: train(
            initial_state, x_train, y_train, micro_batch_size=micro_size,
            accumulation_steps=accumulation, epochs=EPOCHS, test_data=(x_test, y_test),
        )
        for name, (micro_size, accumulation) in configurations.items()
    }
    reference = results["A"].first_weight
    save_baseline(directory, initial_state, reference)

    metrics = {}
    print(f"{'Run':<4} {'First-32 max diff':>19} {'Steps':>7} {'Correct':>10} {'Accuracy':>10}")
    for name, result in results.items():
        if result.test_correct is None:
            raise RuntimeError("Test results were not recorded.")
        difference = max_weight_difference(reference, result.first_weight)
        accuracy = result.test_correct / len(y_test)
        metrics[name] = {
            "first_32_max_abs_diff_vs_a": difference,
            "steps": result.steps,
            "test_correct": result.test_correct,
            "test_accuracy": accuracy,
        }
        correct = f"{result.test_correct}/{len(y_test)}"
        print(f"{name:<4} {difference:19.8e} {result.steps:7d} {correct:>10} {accuracy:10.2%}")

    save_json(directory / "results.json", {
        "seed": SEED,
        "torch_version": str(torch.__version__),
        "scikit_learn_version": sklearn.__version__,
        "train_count": len(x_train),
        "test_count": len(y_test),
        "epochs": EPOCHS,
        "experiments": metrics,
    })
    print(f"Saved {directory / 'results.json'}")


def run_demo(
    directory: Path, baseline: Path, x_train: Tensor, y_train: Tensor, micro_batch_size: int
) -> None:
    accumulation = REFERENCE_BATCH_SIZE // micro_batch_size
    print(f"Prediction before training: {accumulation} groups of {micro_batch_size}, "
          f"divide each mean loss by {accumulation}, 1 step, near-zero weight difference.")

    initial_state = torch.load(baseline / "initial_state.pt", map_location="cpu", weights_only=True)
    reference = torch.load(baseline / "W_A.pt", map_location="cpu", weights_only=True)
    result = train(
        initial_state, x_train[:REFERENCE_BATCH_SIZE], y_train[:REFERENCE_BATCH_SIZE],
        micro_batch_size=micro_batch_size, accumulation_steps=accumulation, epochs=1,
    )

    difference = max_weight_difference(reference, result.first_weight)
    print(f"Actual: optimizer steps = {result.steps}, max |W_A - W_demo| = {difference:.8e}")
    save_json(directory / "demo.json", {
        "micro_batch_size": micro_batch_size,
        "accumulation_steps": accumulation,
        "first_32_max_abs_diff_vs_a": difference,
        "steps": result.steps,
    })
    print(f"Saved {directory / 'demo.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("a-first32", "all", "demo"), default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("results"))
    parser.add_argument("--micro-batch-size", type=int, choices=(1, 2, 4, 8, 16, 32), default=4)
    args = parser.parse_args()

    if args.mode == "demo" and not all(
        (args.baseline_dir / filename).is_file() for filename in ("W_A.pt", "initial_state.pt")
    ):
        parser.error("Run --mode all or --mode a-first32 to create the baseline files first.")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x_train, x_test, y_train, y_test = prepare_data()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "a-first32":
        run_a_first32(args.output_dir, x_train, y_train, len(x_test))
    elif args.mode == "all":
        run_all(args.output_dir, x_train, y_train, x_test, y_test)
    else:
        run_demo(args.output_dir, args.baseline_dir, x_train, y_train, args.micro_batch_size)


if __name__ == "__main__":
    main()
