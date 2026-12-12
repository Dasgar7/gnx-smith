# GNX Smith 1.0

Small, fast Genex model, trained on a free Kaggle GPU.

## Run the training

1. Download `gnx-smith-train.ipynb` from this repo.
2. In Kaggle: Create, then Notebook, then File, then Import Notebook, then Upload, and pick the file.
3. Notebook Settings: Accelerator **GPU T4 x2**, Internet **On**.
4. Press **Run All**. About 40-70 minutes.
5. The last cell prints a sample answer. That is GNX Smith 1.0.

To publish the model, add a Kaggle secret named `HF_TOKEN` (your Hugging Face token) and it pushes to `genex-zen/gnx-smith-1.0`.

## What 1.0 is

Base: Qwen2.5-1.5B-Instruct. Training: LoRA, one epoch, 6000 short instructions.

It is fast and cheap and follows short instructions. It does not beat frontier models at general knowledge yet. Next steps: more data, more steps, then host it so Zen can call it.
