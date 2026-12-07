# Fresh private evaluation reproduction

Prepared for the **White Circle Halo Competition**. This separate bundle keeps
the completed original `gpu-evidence-final` bundle unchanged.

Six new native passes, one base/SFT pair for each fixed checkpoint 17/29/43,
generated and retained all 480 responses per pass. The fresh per-seed statistical
records, aggregate and all 40 family effects match the original measurements
exactly. The host CLI exited zero after 7658.619 seconds (127.644 minutes);
the remote function took 7639.467 seconds and evaluation subprocess 7635.815.

The shared public-base cache was warm and immutable adapters were local. No
stored headline responses or new training were used. This is a repeatability
check on the same fixed checkpoints/inputs; it adds no independent primary
replicate and is not pooled into the registered confidence interval. Public
anonymous adapter/data downloads, hosted viewer, cold-training validation,
licenses, final review and publication remain pending.

The 67-file download inventory was verified; `replay/` archives its 65 eligible
runtime result/metadata files. Two bulk prompt/gold dataset files are excluded
from Git under the repository's dataset-link policy. Their exact original
hashes, sizes and staged Hugging Face references remain in
`provenance/dataset-input-references.json`; originals remain intact outside Git.
Large result JSON, raw prediction JSONL
and logs use deterministic gzip with original and packaged hashes in the
artifact manifest; decompression must recover the original bytes. Six raw
prediction files retain every requested response. No weights/cache are included.
`provenance/` retains the completed function/controller/CLI receipts and logs.
The download manifest removes its local absolute destination and records the
original receipt hash. No private author review or handoff file is included.

The first bulk export failed with EISDIR after successful inference. That
transport failure is preserved separately; individual-file recovery changed no
model payload and reran no inference. It is not an inference failure.

`validation/` contains the actual offline DatasetCard/JSON-loading and local
AutoTokenizer receipts, the byte-exact helper sources archived as `.py.gz`,
and the tokenizer's owned training sample. To rerun a helper, decompress it to
scratch and invoke Python in the same pinned official Halo image; use local
files only. Dataset schema counts are SFT720, main prompts720/240/480, main
gold240/80/160, transfer prompts240 and transfer gold80. Nine JSONLs are viewer
inputs; two manifests are provenance. These checks establish local compatibility
only. README prose subsequently changed; data and configured YAML paths did not.

The tokenizer check mounted only three tokenizer files per bundle, loaded all
three locally, matched the fb04 native Halo template, preserved the entire
empty-analysis/final prefix and complete assistant target, and verified exact
untruncated token IDs plus return EOS200002. The initial private validator's
BatchEncoding-versus-list guard failure and diagnosis remain retained. Its
correction extracts input_ids before exact equality; no bundle/native code or
scientific result changed. There is no model load, generation or AutoPeft
equivalence claim in these CPU usability checks.
