"""Optional training utilities. Importing this module never trains a model."""

import json
from pathlib import Path

import numpy as np

from lib.landmark_features.geometry import FEATURE_VERSION
from lib.landmark_features.vector import VECTOR_VERSION, feature_names
from .dataset import SPLITS


def load_dataset(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("dataset_version") != "umetrack_gesture_dataset_v1":
        raise ValueError("Unsupported dataset version")
    if metadata.get("feature_version") != FEATURE_VERSION or metadata.get("vector_version") != VECTOR_VERSION:
        raise ValueError("Feature/vector version mismatch")
    names = feature_names(metadata["input_mode"])
    if metadata.get("feature_names") != list(names) or metadata.get("input_size") != len(names):
        raise ValueError("Feature order or dimension mismatch")
    if metadata.get("label_source") != "human_annotation_manifest":
        raise ValueError("Expected human-labelled data")
    with np.load(directory / "dataset.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    x = data["X"]
    if x.ndim != 2 or x.shape[1] != len(names) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid training input matrix")
    for key in ("label", "split", "participant_id", "session_id", "recording_id", "hand_id", "handedness", "frame_index"):
        if data[key].shape != (len(x),):
            raise ValueError(f"Invalid sample metadata: {key}")
    classes = metadata["classes"]
    if classes != sorted(set(data["label"].tolist())) or "other" not in classes or "invalid" in classes or len(classes) < 2:
        raise ValueError("Invalid class list")
    if set(data["split"]) != set(SPLITS):
        raise ValueError("Train, validation and test splits are required")
    if not set(data["hand_id"]).issubset({"0", "1"}):
        raise ValueError("Invalid hand IDs")
    if metadata.get("group_by") not in ("participant_id", "session_id"):
        raise ValueError("Invalid grouping policy")
    group_splits, recording_splits = {}, {}
    for i, split in enumerate(data["split"]):
        group = str(data["participant_id"][i])
        if metadata["group_by"] == "session_id":
            group = (group, str(data["session_id"][i]))
        for owners, key in ((group_splits, group), (recording_splits, str(data["recording_id"][i]))):
            if key in owners and owners[key] != split:
                raise ValueError("Group or recording leaks across splits")
            owners[key] = split
    for split in SPLITS:
        if set(data["label"][data["split"] == split]) != set(classes):
            raise ValueError(f"Missing class coverage in {split}")
    return data, metadata


def build_mlp(input_size, class_count):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(input_size, 32), nn.ReLU(),
                         nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, class_count))


def metrics(y_true, y_pred, classes):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "class_order": classes,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        "per_class": classification_report(y_true, y_pred, labels=classes, output_dict=True, zero_division=0),
    }


def fit_mlp(x_train, y_train, x_val, y_val, class_count, *, device, epochs, batch_size, patience, seed):
    import torch
    torch.manual_seed(seed)
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; select a GPU runtime or --device cpu")
    net = build_mlp(x_train.shape[1], class_count).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    counts = np.bincount(y_train, minlength=class_count)
    weights = len(y_train) / (class_count * counts)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    tx = torch.as_tensor(x_train, dtype=torch.float32)
    ty = torch.as_tensor(y_train, dtype=torch.long)
    vx = torch.as_tensor(x_val, dtype=torch.float32, device=device)
    best_score, best_state, best_epoch, stale = -1.0, None, 0, 0
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        indices = torch.randperm(len(tx))
        for batch in indices.split(batch_size):
            optimizer.zero_grad()
            loss = loss_fn(net(tx[batch].to(device)), ty[batch].to(device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            predicted = net(vx).argmax(dim=1).cpu().numpy()
        score = metrics(y_val, predicted, list(range(class_count)))["macro_f1"]
        history.append({"epoch": epoch, "validation_macro_f1": score})
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in net.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, best_state, {"best_epoch": best_epoch, "history": history,
                             "parameter_count": sum(p.numel() for p in net.parameters())}


def train(args):
    # Heavy dependencies are only imported when training is explicitly requested.
    import sklearn
    from sklearn.preprocessing import StandardScaler

    output = Path(args.output_dir)
    if output.exists():
        raise ValueError("Use a new model output directory")
    if args.model == "svm" and args.device != "cpu":
        raise ValueError("This scikit-learn SVM uses CPU; use --device cpu")
    if min(args.epochs, args.batch_size, args.patience) < 1 or not np.isfinite(args.svm_c) or args.svm_c <= 0:
        raise ValueError("Epochs, batch size, patience and SVM C must be positive")
    data, metadata = load_dataset(args.dataset)
    classes = metadata["classes"]
    masks = {split: data["split"] == split for split in SPLITS}
    scaler = StandardScaler().fit(data["X"][masks["train"]])
    x_train = scaler.transform(data["X"][masks["train"]])
    x_val = scaler.transform(data["X"][masks["validation"]])
    y_train, y_val = (data["label"][masks[split]] for split in ("train", "validation"))
    details = {}
    if args.model == "svm":
        from sklearn.svm import SVC
        estimator = SVC(C=args.svm_c, kernel="rbf", gamma="scale", class_weight="balanced")
        estimator.fit(x_train, y_train)
        def predict(values):
            return estimator.predict(values)
        details = {"C": args.svm_c, "kernel": "rbf", "gamma": "scale",
                   "support_vector_count": int(len(estimator.support_vectors_))}
    else:
        import torch
        labels = {name: i for i, name in enumerate(classes)}
        net, state, details = fit_mlp(
            x_train, np.array([labels[y] for y in y_train]), x_val, np.array([labels[y] for y in y_val]),
            len(classes), device=args.device, epochs=args.epochs, batch_size=args.batch_size,
            patience=args.patience, seed=args.seed,
        )
        details["torch_version"] = torch.__version__
        def predict(values):
            with torch.no_grad():
                indices = net(torch.tensor(values, dtype=torch.float32, device=args.device)).argmax(dim=1).cpu().numpy()
            return np.asarray(classes)[indices]
    report = {}
    for split in ("validation", "test") if args.evaluate_test else ("validation",):
        mask = masks[split]
        predicted = predict(scaler.transform(data["X"][mask]))
        report[split] = metrics(data["label"][mask], predicted, classes)
        report[split]["by_handedness"] = {}
        hands = data["handedness"][mask]
        for hand in sorted(set(hands)):
            selected = hands == hand
            report[split]["by_handedness"][str(hand)] = metrics(data["label"][mask][selected], predicted[selected], classes)
    report["test_evaluated"] = bool(args.evaluate_test)
    artifact = {
        "model_version": "umetrack_gesture_model_v1", "model_type": args.model,
        "dataset": metadata, "training": details,
        "normalization": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "numpy_version": np.__version__, "sklearn_version": sklearn.__version__,
    }
    output.mkdir(parents=True, exist_ok=False)
    if args.model == "svm":
        import joblib
        joblib.dump({"model": estimator, "scaler": scaler}, output / "model.joblib")
    else:
        torch.save(state, output / "weights.pt")
    (output / "model.json").write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
