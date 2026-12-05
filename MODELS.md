# Model identifiers and settings

Temperature 0.2 and an output limit of 2,048 tokens were used unless stated otherwise. Local models were run with Ollama 0.33.0 (context 8,192 tokens).

| Model in the paper | Identifier | Output limit | Thinking | Digest (local) | Quantization |
|---|---|---|---|---|---|
| Gemini 3.8 Flash | `gemini-3.8-flash` | 2,048 | thinking budget 1,024 tokens |  |  |
| Gemini 3.5 Flash-Lite | `gemini-3.5-flash-lite` | 8,192 | thinking budget 1,024 tokens |  |  |
| Gemini 2.5 Flash | `gemini-2.5-flash` | 2,048 | thinking budget 1,024 tokens |  |  |
| Gemini 2.5 Flash-Lite | `gemini-2.5-flash-lite` | 2,048 | thinking budget 1,024 tokens |  |  |
| Claude Opus 5.5 | `claude-opus-5-5` | 2,048 | adaptive thinking, low effort (default temperature only) |  |  |
| GPT-5.4 mini | `gpt-5.4-mini` | 2,048 | provider default |  |  |
| Qwen 3.5 9B | `qwen3.5:9b` | 2,048 | disabled | `6488c96fa5fa` | Q4_K_M |
| Gemma 3 4B | `gemma3:latest` | 2,048 | disabled | `a2af6cc3eb7f` | Q4_K_M |
| Gemma 4 8B | `gemma4:latest` | 2,048 | disabled | `c6eb396dbd59` | Q4_K_M |

The outputs also contain `gemini-3.5-flash-lite`, the Gemini 3.5 Flash-Lite run with the 2,048-token output limit, and four local models that were run in the study and are not reported in the paper (`gemma4:12b`, `medgemma:4b`, `minicpm-v4.5`, `qwen3.5:4b`). The latter are kept because several analyses share one random generator across models, and the reported numbers are reproduced only when all models are present.
