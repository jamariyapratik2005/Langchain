# Module 13–16 Assessment (M16-A1) — Section A: Concept Application

---

## Section A — Scenario 1 (S1): Pickle vs. Joblib for Deploying a Scikit-Learn Model in Flask

Both Pickle and Joblib serialise Python objects to disk, but Joblib is specifically optimised for scikit-learn models that hold large NumPy arrays because it streams array buffers efficiently and supports built-in compression, making saves and reloads faster and smaller. For a production Flask service handling hundreds of requests per hour, I would choose **Joblib** (`joblib.dump` / `joblib.load`) and load the model once at process startup so inference stays fast in memory. Both formats carry serious cross-environment risks: loading a model in a container with a different Python or scikit-learn version can raise `ModuleNotFoundError`, break internal attribute layouts, or silently produce inaccurate predictions. Additionally, both formats execute arbitrary Python bytecode during deserialisation, so loading untrusted model files poses a severe remote code execution risk; pinning exact package versions in `requirements.txt` and restricting model storage permissions are essential safeguards.

---

## Section A — Scenario 2 (S2): Variational Autoencoder (VAE) vs. Stable Diffusion for Promotional Dish Images

A Variational Autoencoder (VAE) compresses an image into a low-dimensional Gaussian latent space with an encoder and reconstructs it in a single forward pass with a decoder, optimising a reconstruction loss plus KL divergence that tends to average fine textures and produce noticeably blurry food images. By contrast, Stable Diffusion performs iterative denoising in a compressed latent space conditioned on text embeddings (via cross-attention) and can also condition directly on a reference dish photo through image-to-image or ControlNet guidance. This iterative refinement yields photorealistic textures, crisp plating, and appetizing lighting that closely follow both the written menu description and the reference photo. Therefore, a **Stable Diffusion-based pipeline** is far more appropriate for a production marketing workflow where visual sharpness, realism, and brand-level aesthetics directly drive customer orders.

---

## Section A — Scenario 3 (S3): GPT-Style Decoder-Only vs. BERT-Style Encoder-Only Architectures

For job (1)—answering open-ended questions like *"What cuisines are trending near me this weekend?"*—a **GPT-style decoder-only model** is the right choice because it uses causal (unidirectional) self-attention and is pretrained for autoregressive next-token generation, enabling fluent, coherent multi-sentence answers. For job (2)—classifying customer reviews into Positive, Neutral, or Negative—a **BERT-style encoder-only model** is better suited because its bidirectional self-attention lets every token attend simultaneously to both left and right context across the entire review. This full-sequence representation captures subtle negation, sarcasm, and contrast (e.g., *"great biryani, terrible packaging"*) accurately while running much faster and cheaper at scale than a generative LLM when fine-tuned with a lightweight classification head.

---

## Section A — Scenario 4 (S4): Zero-Shot vs. Few-Shot Prompting for Unseen Complaint Categories

Zero-shot prompting provides only instructions and category names without examples, relying purely on the model's pretraining, whereas few-shot prompting includes a small set of labelled `Input -> Output` examples inside the prompt to teach the model the desired tone, policy boundaries, and reply format on the fly. Because the team has 3 annotated complaint-response pairs per unseen category (`wrong item delivered`, `packaging damaged`, `missing cutlery`), **few-shot prompting** is clearly the better strategy since those 3 examples per category directly anchor response quality without needing model retraining. To maximise reliability, I would structure the prompt with: (1) a clear system role and strict policy/length rules, (2) 2–3 curated example pairs per category formatted with consistent delimiters (`Category / Complaint / Response`), and (3) a final structured block for the live complaint with an explicit fallback rule to escalate ambiguous cases to a human agent.

---

## Section A — Scenario 5 (S5): LangChain Agent vs. Simple LLMChain for a Food Ordering Assistant

A simple `LLMChain` follows a fixed, deterministic sequence of steps (format prompt -> call LLM -> parse output) and cannot decide on its own to call external systems mid-conversation. A **LangChain Agent**, by contrast, uses the LLM as a reasoning engine in a loop to inspect user intent, choose which tools to call with structured arguments, read live tool outputs, and iterate until it can give a grounded final answer. Because the assistant must dynamically check live restaurant availability, query an ETA API, and validate discount codes—whose sequence depends on what the user asks—a **LangChain Agent with tools** is far more appropriate. Two key risks introduced by agents are: (1) higher latency, token cost, and potential infinite/looping tool calls when an LLM misreasons, and (2) reliability or security failures if the LLM passes malformed arguments or invokes state-changing APIs unexpectedly without strict input validation and max-iteration limits.

---

## Section A — Scenario 6 (S6): Fine-Tuning vs. RAG for a 500-Page Policy Document and Daily-Updated Menu

Fine-tuning embeds knowledge into model weights through repeated GPU training runs, making it slow and expensive to keep pace with a menu catalogue that changes daily, while still leaving models prone to blending outdated prices or hallucinating policy clauses. Retrieval-Augmented Generation (RAG) keeps the base LLM frozen and stores chunked policy and menu data in a vector database that can be updated incrementally every day in minutes at minimal cost, grounding every answer in verbatim retrieved passages with citations and stronger data privacy (sensitive records stay in access-controlled storage rather than baked into shared model weights). Therefore, **RAG** is decisively more suitable for a daily-updated, document-grounded Q&A bot. However, RAG still carries limitations: answer quality depends heavily on chunking and retrieval accuracy (if the right chunk is missed, the answer fails), and multi-hop reasoning across distant policy sections plus extra retrieval latency and context-window limits require careful pipeline design.
