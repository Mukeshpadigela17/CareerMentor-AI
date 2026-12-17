import argparse, os
from huggingface_hub import HfApi

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--repo_id", required=True)
    p.add_argument("--private", action="store_true")
    args = p.parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN in your environment; never put tokens in source code.")
    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=args.model_dir, repo_id=args.repo_id, repo_type="model")
    print(f"Uploaded to https://huggingface.co/{args.repo_id}")

if __name__ == "__main__":
    main()
