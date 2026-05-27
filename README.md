# vLLM Parameters

| Parameter | Type | Default | Purpose | Recommended Starting Value |
|---|---|---|---|---|
| model | str | required | HuggingFace/local model path | `"meta-llama/Llama-3-8B"` |
| tokenizer | str | model tokenizer | Override tokenizer | leave default |
| dtype | str | auto | Precision type | `"bfloat16"` |
| quantization | str | None | Quantization backend | `"awq"` or `"gptq"` |
| tensor_parallel_size | int | 1 | Split model across GPUs | number of GPUs |
| pipeline_parallel_size | int | 1 | Pipeline model layers | 1 |
| gpu_memory_utilization | float | 0.9 | Fraction of GPU memory to use | `0.90` |
| swap_space | int | 4 | CPU RAM swap space (GB) | `8-16` |
| max_model_len | int | model limit | Maximum context window | `4096` or `8192` |
| block_size | int | 16 | PagedAttention block size | `16` |
| max_num_seqs | int | auto | Max simultaneous requests | `128-512` |
| max_num_batched_tokens | int | auto | Max tokens in dynamic batch | `8192-32768` |
| enable_prefix_caching | bool | False | Cache repeated prompt prefixes | `True` |
| trust_remote_code | bool | False | Allow custom HF code | `True` for some models |
| enforce_eager | bool | False | Disable CUDA graphs | `False` |
| seed | int | None | Deterministic inference | `42` |
| download_dir | str | HF cache | Model cache directory | custom SSD path |
| revision | str | latest | Model version/revision | pinned revision |
| tokenizer_revision | str | latest | Tokenizer revision | pinned revision |
| disable_log_stats | bool | False | Disable internal logging | `True` in production |
| disable_custom_all_reduce | bool | False | Disable optimized all-reduce | `False` |

---

# vLLM Sampling Parameters

| Parameter | Type | Recommended | Purpose |
|---|---|---|---|
| temperature | float | `0.7` | Randomness |
| top_p | float | `0.9` | Nucleus sampling |
| top_k | int | `50` | Top-k sampling |
| max_tokens | int | `256-1024` | Max generated tokens |
| min_tokens | int | `0` | Minimum generation |
| stop | list[str] | custom | Stop sequences |
| repetition_penalty | float | `1.05-1.15` | Reduce repetition |
| frequency_penalty | float | `0.0-0.5` | Penalize repeated words |
| presence_penalty | float | `0.0-0.5` | Encourage new topics |
| best_of | int | `1-4` | Generate multiple candidates |
| use_beam_search | bool | False | Enable beam search |
| length_penalty | float | `1.0` | Beam search tuning |
| early_stopping | bool | False | Beam stopping |
| ignore_eos | bool | False | Ignore EOS token |
| skip_special_tokens | bool | True | Remove special tokens |
| spaces_between_special_tokens | bool | True | Formatting |
| truncate_prompt_tokens | int | None | Truncate long prompts |
| seed | int | `42` | Deterministic generation |

---

# TensorRT-LLM Build Parameters

| Parameter | Type | Recommended | Purpose |
|---|---|---|---|
| max_batch_size | int | `64-256` | Maximum runtime batch |
| max_input_len | int | `4096-8192` | Maximum prompt length |
| max_output_len | int | `512-2048` | Maximum generated tokens |
| max_seq_len | int | input + output | Total sequence length |
| max_num_tokens | int | large | Max tokens processed |
| tp_size | int | GPU count | Tensor parallelism |
| pp_size | int | 1 | Pipeline parallelism |
| paged_kv_cache | bool | True | Efficient KV cache |
| remove_input_padding | bool | True | Faster batching |
| context_fmha | bool | True | FlashAttention |
| use_fused_mlp | bool | True | Fused MLP kernels |
| use_inflight_batching | bool | True | Continuous batching |
| kv_cache_type | str | `"fp8"` | KV cache precision |
| gemm_plugin | str | `"fp8"` or `"bf16"` | GEMM kernel |
| gpt_attention_plugin | str | `"auto"` | Optimized attention |
| multiple_profiles | bool | True | Multiple optimization profiles |
| strongly_typed | bool | True | Strong typing optimization |
| workers | int | CPU cores | Build workers |
| builder_opt | int | `4-5` | TensorRT optimization level |

---

# TensorRT-LLM Quantization Parameters

| Parameter | Recommended | Purpose |
|---|---|---|
| weight_only_precision | `"int4_awq"` | Weight quantization |
| smoothquant | `0.5-0.8` | Activation quantization |
| fp8_kv_cache | True | FP8 KV cache |
| int8_kv_cache | False | INT8 KV cache |
| per_channel | True | Per-channel quantization |
| per_token | True | Per-token quantization |
| calibration_dataset | high quality | Quantization calibration |

---

# TensorRT-LLM Runtime Parameters

| Parameter | Recommended | Purpose |
|---|---|---|
| temperature | `0.7` | Randomness |
| top_p | `0.9` | Nucleus sampling |
| top_k | `50` | Top-k |
| beam_width | `1` | Beam search width |
| repetition_penalty | `1.1` | Reduce repetition |
| presence_penalty | `0.0-0.5` | Encourage diversity |
| frequency_penalty | `0.0-0.5` | Penalize repeated words |
| end_id | model EOS | End token |
| pad_id | model PAD | Padding token |
| streaming | True | Token streaming |
