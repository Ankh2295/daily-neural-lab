import argparse
import json

import torch
from data import make_dataset
from runtime import load_trained_model


def main():
    parser = argparse.ArgumentParser(description="Run the included CPU checkpoint on one example.")
    parser.add_argument(
        "--seed", type=int, default=2027, help="Seed for a generated demonstration."
    )
    parser.add_argument("--input", help="One example as a JSON array, without a batch dimension.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    spec, model = load_trained_model()
    target = None
    if args.input is not None:
        try:
            inputs = torch.tensor(json.loads(args.input), dtype=torch.float32).unsqueeze(0)
        except (ValueError, TypeError, RuntimeError) as error:
            parser.error(f"Invalid numeric JSON input: {error}")
        if list(inputs.shape[1:]) != spec["input_shape"] or not torch.isfinite(inputs).all():
            parser.error(f"Expected a finite example with shape {spec['input_shape']}.")
    else:
        inputs, targets = make_dataset(1, args.seed)
        target = targets[0].tolist()
    with torch.no_grad():
        output = model(inputs)
    prediction = (
        output.argmax(dim=1)[0].item() if spec["task"] == "classification" else output[0].tolist()
    )
    print(json.dumps({"prediction": prediction, "demonstration_target": target}))


if __name__ == "__main__":
    main()
