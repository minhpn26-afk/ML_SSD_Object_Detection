import argparse
import torch

from src import SKSSD300
from src.utils import preprocess_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference SK-SSD300")
    parser.add_argument("--image", type=str, required=True, help="Đường dẫn ảnh đầu vào")
    parser.add_argument("--weights", type=str, default=None, help="File .pth đã huấn luyện")
    parser.add_argument("--n-classes", type=int, default=20)
    parser.add_argument("--conf", type=float, default=0.35)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SKSSD300(n_classes=args.n_classes).to(device)
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location=device))

    inp = preprocess_image(args.image).to(device)
    preds = model.detect(inp, conf_threshold=args.conf)
    print(preds[0])


if __name__ == "__main__":
    main()
