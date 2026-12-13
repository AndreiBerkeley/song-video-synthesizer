"""Fetch the models the app can use but does not need: once, by your own choice.

    .venv/bin/python tools/get_models.py            the recognition model (CLIP ViT-B/32, 600 MB, MIT License)
    .venv/bin/python tools/get_models.py --blend    also SD-Turbo for the AI blend (2.4 GB, Stability AI Community License)

The films on the project page were made with the recognition model: it is what makes neighbouring shots show
the same kind of thing. Without it the app still works, but it chooses somewhat different shots.
Both models go to the usual Hugging Face cache on this computer.
"""
import sys

from huggingface_hub import snapshot_download


def main():
    print("fetching the recognition model (600 MB) ...", flush=True)
    snapshot_download("openai/clip-vit-base-patch32",
                      allow_patterns=["config.json", "preprocessor_config.json", "pytorch_model.bin", "merges.txt", "vocab.json",
                                      "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"])
    if "--blend" in sys.argv:
        print("fetching SD-Turbo (2.4 GB) ...", flush=True)
        snapshot_download("stabilityai/sd-turbo", allow_patterns=["*.json", "*.txt", "*.safetensors"])
    print("done")


if __name__ == "__main__":
    main()
