# Workload reconstruction

`workload_sources.json` pins repository URLs, revisions, licenses, file hashes,
and source-unit ordering. It contains metadata only. Obtain the listed sources
separately and preserve their licenses. The rebuild command never downloads
data, tokenizers, or weights. Install the `workloads` extra first.

For documents and deletion, put the HotpotQA validation parquet at
`<source-directory>/hotpot_validation.parquet` and the pinned Requests Python
files at `<source-directory>/python/`, using their basenames from the manifest.
The document generator constructs temporal bridge edits. Deletion variants
remove a synthetic value, its reference, or a duplicate. These generated values
are artificial and are not credentials.

For code, place the listed repository snapshots in each manifest `directory`
under `<source-directory>`. Put their metadata in `manifest.json` next to each
`code/` directory, using the corresponding manifest entry. Only source files
are needed. None of the downloaded projects is installed or imported. Source
definitions and scalar gold expressions are extracted with ASTs and checked in
an isolated child with a default-deny Linux syscall filter. Linux and
`libseccomp.so.2` are required. The command fails if the filter is unavailable.
Audited edit metadata is written in the source workspace's `datasets/` directory.
The explicit source-unit order makes background selection independent of the
local source-directory name.

Example (replace placeholders with your own local paths):

```sh
python -m tools.rebuild_workloads --kind code --sources '<source-directory>' \
  --tokenizer '<local-tokenizer-directory>' --model qwen4 --output outputs/code.jsonl
```

Use `--kind doc` or `--kind deletion` for the other workloads. There are 80 code
contexts (40 edits at two lengths), 150 document cases, and 99 deletion cases
per tokenizer. Metadata timestamps and workspace fields are not byte-stable;
token and edit equivalence also depends on the same tokenizer files.
Full source/tokenizer reconstruction is not exercised by the CPU unit suite.
Do not add generated records, source snapshots, or tokenizers to the release.
