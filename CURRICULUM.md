# Smart Image Enhancer -- Learning Curriculum

## Goals
1. Learn PyTorch end-to-end by building a real image enhancement model
2. Gain hands-on Claude API expertise for Claude Code Architect (CCA) certification
3. Build a portfolio-quality project on GitHub

---

## GitHub Workflow (starts at Phase 4)

Phases 1-3 are local only (gitignored). From Phase 4 onwards:
- Every phase step gets a **GitHub issue** created before writing any code
- Each issue is worked on its own **branch**
- Closed via a **PR** with a focused commit
- This gives a clean commit history, visible issue/PR activity, and a project that looks actively developed

> Before starting Phase 4: create all Phase 4 issues on GitHub first, then work off them.

---

## Phase 1 -- ML Foundations (NumPy) `[DONE]`

Build neural network fundamentals from scratch using only NumPy. No PyTorch, no magic.

| Step | Topic | File |
|---|---|---|
| 1.1 | Tensors & Matrix Math | `01_tensors_numpy.py` |
| 1.2 | Neurons & Activation Functions | `02_neuron_activations.py` |
| 1.3 | Forward Pass | `03_forward_pass.py` |
| 1.4 | Loss Functions | `04_loss_functions.py` |
| 1.5 | Backpropagation & Gradient Descent | `05_backprop_gradient_descent.py` |

---

## Phase 2 -- PyTorch Basics `[DONE]`

Rebuild everything from Phase 1 using PyTorch. Math is identical -- PyTorch automates backprop, weight updates, batching, and GPU management.

| Step | Topic | File |
|---|---|---|
| 2.1 | `torch.Tensor` vs NumPy, GPU Basics | `01_tensors_pytorch.py` |
| 2.2 | `nn.Module`: Building Layers and Models | `02_nn_module.py` |
| 2.3 | `Dataset` & `DataLoader` | `03_dataset_dataloader.py` |
| 2.4 | Full PyTorch Training Loop | `04_training_loop.py` |
| 2.5 | Saving, Loading, Evaluating | `05_save_load_evaluate.py` |

---

## Phase 3 -- CNN & Convolutions `[DONE]`

Replace toy scalar tasks with real image processing using convolutional layers.

| Step | Topic | File |
|---|---|---|
| 3.1 | Convolutions & `nn.Conv2d` | `01_convolutions.py` |
| 3.2 | Pooling & Downsampling | `02_pooling.py` |
| 3.3 | Batch Normalization | `03_batch_norm.py` |
| 3.4 | Building a Full CNN Block | `04_cnn_block.py` |

---

## Phase 4 -- Real Dataset & Training `[DONE]`

Load real paired image datasets and train the CNN end-to-end.

| Step | Topic |
|---|---|
| 4.1 | Image Dataset class -- loading low/high quality pairs from disk |
| 4.2 | Data augmentation -- flips, crops, noise injection |
| 4.3 | Full training loop with PSNR / SSIM evaluation |
| 4.4 | Checkpointing -- save best model, resume training |

---

## Phase 5 -- Full Enhancement Model `[NEXT]`

Combine everything into a complete image enhancement pipeline.

| Step | Topic |
|---|---|
| 5.1 | End-to-end denoising model |
| 5.2 | Brightness / exposure correction model |
| 5.3 | Inference script -- enhance a real image and compare |
| 5.4 | Visualise results: input / output / ground truth side by side |

---

## Phase 6 -- Claude API Integration `[UPCOMING]`

Wire the Claude API into the project. Each step targets a specific CCA exam skill.

| Step | What you build | CCA skill |
|---|---|---|
| 6.1 | Training monitor -- feed loss/PSNR per epoch, Claude summarises progress | Basic API calls, Anthropic SDK |
| 6.2 | Hyperparameter advisor -- describe experiment, Claude suggests next run | Prompt engineering, system prompts |
| 6.3 | Image quality reporter -- structured JSON output from Claude | Structured outputs |
| 6.4 | Multi-turn experiment logger -- conversation across training runs, including image inputs (Vision) and extended thinking for deeper analysis | Multi-turn, context management, Vision, extended thinking |
| 6.4a | Context compaction -- summarise long experiment histories to stay under context limit | Manual compaction, prompt caching awareness |
| 6.5 | Streaming training commentary | Streaming responses |
| 6.6 | Tool use -- Claude calls your PSNR/SSIM functions directly | Tool use / function calling |

---

## Phase 7 -- UNet Architecture `[UPCOMING]`

Upgrade from plain CNN to UNet for better spatial reconstruction.

| Step | Topic |
|---|---|
| 7.1 | Skip connections -- why and how |
| 7.2 | Encoder / decoder structure |
| 7.3 | Build and train a UNet for image enhancement |
| 7.4 | Compare UNet vs plain CNN results (PSNR / SSIM) |

---

## Phase 8 -- SRGAN `[OPTIONAL]`

Add a GAN discriminator for perceptually sharper super-resolution outputs.

| Step | Topic |
|---|---|
| 8.1 | GAN fundamentals -- generator vs discriminator |
| 8.2 | Perceptual loss + adversarial loss |
| 8.3 | Build and train SRGAN |
| 8.4 | Compare: CNN vs UNet vs SRGAN outputs |
