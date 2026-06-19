# Deploying the sandbox to HuggingFace Spaces

The Space must be self-contained, so it bundles a copy of the ranker's runtime files
alongside `app.py`. Those copies are assembled locally and are not tracked in this repo
(see `.gitignore`); only the Space-specific files (`app.py`, `requirements.txt`,
`README.md`, `synthetic_traps.json`, this file) are versioned here.

## 1. Assemble the folder

From `redrob-ranker/`, copy the runtime into `sandbox/`:

```
cp precompute.py rank.py rubric.json sandbox/
cp -r src sandbox/
cp ../sample_candidates.json sandbox/
```

`sandbox/` should then contain: `app.py`, `requirements.txt`, `README.md`,
`synthetic_traps.json`, `sample_candidates.json`, `precompute.py`, `rank.py`,
`rubric.json`, and `src/`.

## 2. Verify locally

```
cd sandbox
python -c "import app; print('ok')"      # imports gradio + the pipeline
python app.py                            # opens the demo at http://127.0.0.1:7860
```

## 3. Push to the Space (Python API -- no CLI / PATH needed)

The `huggingface-cli` command is often not on PATH, and `pip install -U huggingface_hub`
can pull a version that conflicts with `transformers`. Use the Python API instead, with the
already-installed `huggingface_hub`:

1. Get a **Write** token at https://huggingface.co/settings/tokens.
2. Authenticate (paste the token at the hidden prompt; answer `n` to the git-credential
   question):

   ```
   python -c "from huggingface_hub import login; login()"
   ```

3. Deploy:

   ```
   python _deploy.py
   ```

`_deploy.py` creates the Space (`AyushPani/redrob-ranker-sandbox`, gradio SDK) and uploads
this folder. The Space then builds automatically; the first build installs torch/transformers
and downloads the embedding model once. The resulting URL goes in `submission_metadata.yaml`
as `sandbox_link`.
