# AI Archive

AI Archive is a research/prototyping pipeline that turns 2D product images
into 3D meshes (with materials/textures) using open-source generative 3D
models, built to support a generative-AI-for-3D-product-design initiative.
It runs entirely on Google Colab 
## Notebook execution order

| # | Notebook | Purpose | Status |
|---|---|---|---|
| 1 | `notebooks/01_setup_environment.ipynb` | Detect the live Colab environment (Python/OS/GPU/CUDA/disk/RAM) and install a matching base toolchain (torch, torchvision, conditional xformers/flash-attn, huggingface_hub, accelerate) | Ready |
| 2 | `notebooks/02_data_pipeline.ipynb` | Image → segmentation mask (SAM 2.1) → depth map (Depth Anything V2) → cleaned 3D-ready input, with a resumable Drive-backed manifest | Ready |
| 3 | `notebooks/03_inference_hunyuan3d.ipynb` | Fast image-to-3D via Tencent Hunyuan3D-2 (shape-only, optional PBR texture) | Ready |
| 4 | `notebooks/04_inference_trellis.ipynb` | High-fidelity image-to-3D via Microsoft TRELLIS / TRELLIS.2 | Planned |
| 5 | `notebooks/05_eval_compare.ipynb` | Side-by-side comparison of Hunyuan3D vs. TRELLIS outputs | Planned |
| 6 | `notebooks/06_finetune_prep.ipynb` | Convert company 3D assets into the base model's training data format | Planned |
| 7 | `notebooks/07_finetune_train.ipynb` | LoRA-style fine-tuning scaffold with Drive checkpointing | Planned |
| 8 | `notebooks/08_ray_serve_api_prototype.ipynb` | Single-process Ray Serve `/generate` endpoint prototype | Planned |
| 9 | `notebooks/09_aws_sql_integration_stub.ipynb` | S3 helpers + SQLite-backed job tracking stub, AWS Bedrock/AgentCore notes | Planned |

Notebooks are built and verified one at a time — each install step costs
real Colab GPU quota, so later notebooks aren't started until the prior one
has been run and confirmed working.

## GPU recommendations per notebook

- **Notebook 1**: any tier, including the free T4 — this notebook only
  detects the environment and installs the base toolchain, no model
  inference happens here.
- **Notebook 2**: T4 is sufficient — SAM 2.1 (even the `large` variant) and
  Depth Anything V2 (Small) are lightweight compared to the mesh-generation
  models in later notebooks. The notebook auto-selects a smaller SAM 2.1
  variant if less VRAM is detected.
- **Notebook 3**: T4/L4 for shape-only generation (~6GB VRAM). PBR texture
  generation needs ~16GB combined, so it auto-skips on a 15GB T4 and
  needs L4/A100/G4. Downloads multi-GB model weights and (on enough VRAM)
  compiles a CUDA extension — budget real time for the first run.


## Setup

1. Open a notebook directly in Colab (File → Open notebook → GitHub, paste
   this repo's URL) or upload the `.ipynb` file manually.
2. Start with `notebooks/01_setup_environment.ipynb`. Set
   **Runtime → Change runtime type → GPU** before running.
3. Run all cells top to bottom and review the printed environment report.



## Known limitations

Some parts of this project genuinely cannot be fully realized inside Colab
and are built as honest prototypes/stubs rather than faked production
systems:

- **Production Ray Serve clustering** — notebook 8 is a single-process
  prototype exposed via port forwarding/ngrok for manual testing only.
- **Real AWS EC2/IAM provisioning** — notebook 9 only provides S3
  read/write helpers and a written explanation of what Bedrock/AgentCore
  integration would require.
- **A production SQL database** — notebook 9 uses SQLite locally; the
  schema is written as portable standard SQL DDL in `sql/schema.sql` so it
  ports to Postgres/MySQL with minimal changes.
