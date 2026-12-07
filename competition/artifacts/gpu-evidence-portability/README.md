# Public training portability evidence

Prepared for the White Circle Halo Competition. The first cold public training
command failed during dataset multiprocessing before any optimizer update.
Its raw log, returned and remote receipts, and whole-output retention metadata
remain here. All failed caches, model payloads and input datasets stay intact
outside Git; none of those bytes are included in this bundle.

The root cause was a long persistent TMPDIR becoming an AF_UNIX socket name.
The correction uses a unique real short local /tmp/halo-ev.* directory for
process control. HF hub/dataset caches, dataset files, checkpoints and logs
remain explicitly persistent. Manager and socket roundtrips happen before
preparation or large weight downloads. Regular residual local files are copied
at exit; symlink/socket/special-file metadata are recorded without following
symlinks or copying sockets. There is no explicit path deletion.

The official-image CPU proof is deliberately split. Shell 5d0df8... passed the
actual public 720-row mask audit at a 303-byte persistent output path, using a
21-byte local TMPDIR and 53-byte actual Manager socket. Fresh subprocesses
reproduced the old Manager and map2 AF_UNIX failures. Corrected map2 executed
two distinct uncached workers with persistent Arrow shards. Frozen recipe/data/
scorer/native/worker sources were unchanged. Final shell 1418c1... adds checked
mktemp assignment and independent archive-path guards. Its separate CPU phase
forces mktemp exit 73: exactly one legitimate output-path-resolver Python runs,
with no IPC, preparation, archival or model work afterward. Empty, checkout,
persistent and symlink archive paths reject before traversal. Regular-file,
no-follow symlink/FIFO, original-failure and archive-failure exit cases pass.
Both phases passed make lint and shell syntax checks. This is CPU portability
evidence; corrected end-to-end GPU training remains pending.

Byte-exact tested wrappers are archived as .py.gz; original and packaged hashes
are in artifact-manifest.json. The initial wrapper failed at remote module
hydration before runtime and is preserved separately. One host controller log
contains closing text from that stopped client mixed with the later client;
it is labeled transport history and is never used to infer runtime status.
The authoritative phase receipts and referenced individual log hashes establish
which checks ran. Individual CPU logs were not already local, so this copy-only
package lists their exact persistent references rather than making new calls.

No model generation, new test execution, private author/approval file, checkpoint,
large model cache, input JSONL dataset or scientific parameter change was added
while packaging. The original final-results and fresh evaluation-replay bundles
are unchanged. Publication, licenses, anonymous public-byte checks and the full
corrected GPU delivery remain separate pending gates.
