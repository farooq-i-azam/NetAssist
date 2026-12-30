# Third-party materials and attribution

The [NetAssist license](../LICENSE) covers original project material to the extent that the project holds the necessary rights. Third-party materials retain their own terms. See the [project notice](../NOTICE) for attribution.

## Dependencies

The archive includes source and dependency metadata. Users install the Python packages separately using [uv.lock](../uv.lock). The [historical environment](../requirements-lock.txt) records the original experimental pins. License files and notices accompany the installed distributions. For example, [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) includes BSD-style terms and separate component notices. The CPU wheel for 2.15.0+cpu includes a `licenses/third_party` directory. [uvloop](https://github.com/MagicStack/uvloop) provides Apache-2.0 and MIT license files. Retain applicable notices if redistributing dependencies.

## Models

The archive contains no weights. The following upstream pages identify Apache-2.0 for the listed artifacts. Ollama tags can change. The evaluation records describe the local versions used for the experiments.

- [Gemma 4 E4B](https://ollama.com/library/gemma4:e4b) uses the Ollama tag `gemma4:e4b`.
- [Qwen3 4B Instruct](https://ollama.com/library/qwen3:4b-instruct) uses the Ollama tag `qwen3:4b-instruct`. See the [Qwen model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) is pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` in the application and installation guide.

## Teaching materials

The [knowledge documents](../rag/knowledge_base/) link to RFCs and Linux manuals for further reading. The screenshots show the project interface with simulated data. The [record index](../teaching/demo-results/README.md) identifies the original experiments and distinguishes generated responses from controlled replay. The project license applies to the original teaching material and does not assert copyright in every generated response or third-party interface element.
