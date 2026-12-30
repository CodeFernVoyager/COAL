"""Downloads models and data into $COAL_DATA (default: ./data) and verifies their checksums.

    python download.py data                         the benchmarks and texts (11 MB)
    python download.py ALoDLM-1.7B basil-1b         models, by the names in MODELS below
    python download.py main                         data and every model of the main experiments (15 GB)

Set HF_ENDPOINT to use a Hugging Face mirror. Files that already exist are only verified.
"""
import hashlib
import shutil
import sys

from huggingface_hub import hf_hub_download, snapshot_download

from coal.tasks import DATA

MODELS = {  # folder: (repository, {file: sha256})
    "ALoDLM-1.7B": ("amazon/ALoDLM-1.7B", {"model.safetensors": "e20250d3e65e3349565f5157d36097a9dbf5f267b7c4ba29881f9faa9548d749"}),
    "ALoDLM-8B": ("amazon/ALoDLM-8B", {
        "model-00001-of-00004.safetensors": "ecd4272e3c1bb2912e6eac4cafe0a8fe062779357f7297d16e81202c6bb498b3",
        "model-00002-of-00004.safetensors": "784b9c8229442f3d1df7b3addf61b5db7601462ffad7c07b19ecdc14c2054575",
        "model-00003-of-00004.safetensors": "e7ed842e82b7ce2fe341aa1ad67d103c9a4f4ff10f3ad9ba31ffe6dd85cc9d9c",
        "model-00004-of-00004.safetensors": "dd8f6c925b0b9eddce4d74947e77e7ba5b7eaf7db9f7a79029e075864a227f6d"}),
    "basil-1b": ("Rhine-AI/basil-1b", {"model.safetensors": "6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92"}),
    "basil-1b-tsd": ("Rhine-AI/basil-1b-tsd", {"model.safetensors": "5a071aa91ecde4206d4ec063795932f99d16d3f2a825cee5ca0c3bd5efaf1078"}),
    "ldlm-1.3b-control-anneal-s1337": ("carry-looped-diffusion/ldlm-1.3b-control-anneal-s1337", {
        "pytorch_model.bin": "c0da018ce921ce50ebfc32458bca5b095e5003e6c0213a07d6574295719e5894"}),
    "ldlm-1.3b-r8-mix2-packed": ("carry-looped-diffusion/ldlm-1.3b-r8-mix2-packed", {
        "pytorch_model.bin": "dea58776e1a3fbec46299ec2fd2584b7af9c3977cf63aba6bc331f139d800c94"}),
}
MAIN = ["data", "ALoDLM-1.7B", "basil-1b", "ldlm-1.3b-control-anneal-s1337"]
FILES = {  # file: (data set, its path there, sha256)
    "gsm8k_test.parquet": ("openai/gsm8k", "main/test-00000-of-00001.parquet", "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"),
    "gsm8k_train.parquet": ("openai/gsm8k", "main/train-00000-of-00001.parquet", "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d"),
    "math500.jsonl": ("HuggingFaceH4/MATH-500", "test.jsonl", "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"),
    "math_train.parquet": ("nlile/hendrycks-MATH-benchmark", "data/train-00000-of-00001.parquet", "5bb914caa970c120a9a139ccedef764da11e62965ac31f4dfff3ccf774199375"),
    "humaneval.parquet": ("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6"),
    "mbpp_test.parquet": ("google-research-datasets/mbpp", "full/test-00000-of-00001.parquet", "566fd53060ffba5766dace1d1e2f4c38906781526de222b0dfbdbc325b696c77"),
    "wikitext103_validation.parquet": ("Salesforce/wikitext", "wikitext-103-raw-v1/validation-00000-of-00001.parquet", "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"),
    "wikitext103_test.parquet": ("Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet", "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"),
}


def check(path, want):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    if h.hexdigest() != want:
        raise SystemExit(f"{path} is damaged ({h.hexdigest()}). Delete it and run this script again.")


for name in MAIN if sys.argv[1:] == ["main"] else sys.argv[1:]:
    if name == "data":
        for target, (repo, path, want) in FILES.items():
            if not (DATA / target).exists():
                shutil.move(hf_hub_download(repo, path, repo_type="dataset", local_dir=DATA / "tmp"), DATA / target)
            check(DATA / target, want)
        shutil.rmtree(DATA / "tmp", ignore_errors=True)
    else:
        repo, files = MODELS[name]
        snapshot_download(repo, local_dir=DATA / name, allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.pt", "*.bin", "tokenizer/*"])
        for f, want in files.items():
            check(DATA / name / f, want)
    print("ok", DATA / name, flush=True)
