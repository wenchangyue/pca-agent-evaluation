# lifelines Cox verifier 0.1.1

This immutable Workflow supersedes `0.1.0` for new optional checks. It keeps
R `survival` as the primary implementation and adds:

- a complete Python 3.12 dependency closure with exact versions and hashes;
- `--require-hashes`, wheel-only installation, and `--no-deps`;
- a retained 10 KB `autograd-gamma` wheel because the upstream release has
  no wheel and runtime source builds would introduce unpinned build tools;
- exact post-install package inventory validation;
- JSON Schema validation before a verifier manifest is persisted.

The retained wheel was built by uv 0.11.7 from the non-yanked PyPI
`autograd-gamma==0.5.0` source distribution with SHA-256
`f27abb7b8bb9cffc8badcbf59f3fe44a9db39e124ecacf1992b6d952934ac9c4`.
Its approved wheel SHA-256 is
`eea068a4364460de8e9918c7eb6dbdaad8f1a8ddcba0e30ea8a69138d58c61ff`.

Maintenance rebuild procedure:

```bash
curl -fL -o autograd-gamma-0.5.0.tar.gz \
  https://files.pythonhosted.org/packages/85/ae/7f2031ea76140444b2453fa139041e5afd4a09fc5300cfefeb1103291f80/autograd-gamma-0.5.0.tar.gz
shasum -a 256 autograd-gamma-0.5.0.tar.gz
tar -xzf autograd-gamma-0.5.0.tar.gz
uv build --wheel --out-dir wheelhouse autograd-gamma-0.5.0
```

The source hash must match the value above. A rebuilt wheel may differ
byte-for-byte because wheel timestamps and build-tool metadata are not yet
reproducibly fixed. Replacing the retained wheel therefore requires a new
Capability version, a new approved hash, the full verifier suite, and human
promotion review.
