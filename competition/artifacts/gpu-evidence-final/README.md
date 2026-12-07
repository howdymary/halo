# GPU evidence grounding: retained final-run artifacts

This bundle contains the original measured three-seed GPT-OSS/Halo study reports, their raw generated outputs and logs, controls, secondary transfer evidence and source hashes. Packaging copied or losslessly compressed existing bytes; it did not train a model, rerun generation, rescore outputs or recompute statistics.

The registered primary comparison is native base versus Halo SFT for seeds 17, 29 and 43, with 40 fictional scenario families, 160 questions and 480 cue presentations per report. The unchanged comparison file preserves the original full-precision primary scores, paired effect and paired-family interval. This interval conditions on the three fixed checkpoints, not training-seed or future-domain uncertainty. The report files retain their full precision.

- comparison.json, diagnostics.json and analysis-receipt.json are the unchanged primary reports.
- seed17/, seed29/ and seed43/ contain actual outcomes, resource/retention receipts, adapter identity metadata, per-role study/regression summaries, compressed original metrics, raw generated responses and stage logs. No checkpoint weights or tokenizer files are bundled.
- The original host CLI logs are under each seed's logs/. They supplement the retained remote stage logs.
- protocol/ contains the original frozen scientific registration and final pairs manifest. These are descriptive protocol/source bindings; private author conversations and approval receipts are absent.
- controls-rules-metrics.json and controls-two-shot-metrics.json retain the measured 480-presentation controls. The fixed parser reaches 100% on this owned grammar; the fixed two-shot base report is retained beside it. The parser ceiling limits the contribution: this is learned controlled-task behavior, not superiority to rules.
- transfer-comparison.json and transfer/ retain the separate canonical-seed17 comparison on 20 new owned format/factgraph families and 240 presentations. Its retained paired interval crosses zero; it does not establish positive transfer.
- posthoc-decomposition.json and the four figure files include an explicitly posthoc descriptive answer/proof decomposition. This is separate from the registered primary outcome and supplies no new inferential test.
- integrated-project-validation.json and validation/ retain the actual 347-test/Ruff CPU proof and portable-controls checks. Broader unmodified upstream conventions separately retained three known failures; these project checks do not turn that broader suite green.

The .gz files use deterministic gzip with zero modification time, no filename field and normalized unknown-OS header. Their decompressed bytes match the original SHA256 listed in artifact-manifest.json. Every exported raw row is retained, including invalid, truncated and failed outputs; missing outputs remain failures in the reports. Existing top-level readable control metrics are also retained unchanged.

The diagnostic reports preserve exact-citation regressions, unsupported assertions, false abstention, generated tokens and latency. The generic diagnostic has only 24 owned tasks. Shared question/source grammars and owned transfer formats limit generalization. No natural X/news reliability, social predictive value or real seven-day price improvement is established. No private source post bodies, full corpus input/gold files or provider quote data are included.

Fresh full three-adapter reproduction, the cold training command and anonymous public-artifact checks remain separate release gates in release-gates.json. Legacy clone outputs are not labeled final. The optional timestamp prototype received a service rejection and produced no signed token; it was not deployed. Public publication was not performed while assembling this bundle.

The failures/ directory retains the original pre-optimization registered-development CLI failure log/outcome and the auxiliary GPU-identity preflight log, failure receipt, resource facts and archive manifest. The auxiliary attempt recorded zero model responses, zero optimizer steps and no model-weight download. These bytes document failed delivery/audit stages alongside the successful registered runs. The archive manifest lists hashes for additional privately retained files; their launcher, approval and handoff bodies are absent from this bundle.

The analysis/ directory contains the exact posthoc decomposition software and its official-image CPU byte-equivalence proof. It regenerated the archived JSON from six explicit original metric files, with zero model calls and zero new statistical tests.
