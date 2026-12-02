# Contributor instructions

Read the [repository README](README.md) and the guide for the component you are changing. Use the existing entry points for task mining, Harbor runs, trace conversion, training and evaluation. Keep changes focused and update the relevant guide when a command, input format or output changes.

## Redaction and publication

- Keep this repository independent of private infrastructure. Remove private hostnames and aliases, addresses, usernames, paths, mount points, network topology and other identifying details from code, configuration, docs, fixtures and commit messages.
- Exclude scripts and settings that operate private machines or their filesystems, coordinate those machines, or move data between them. Preserve portable local Docker, PyTorch and inference logic. Generic Vast provisioning and lifecycle code can use operator-supplied endpoints and runtime credentials.
- Supply SSH and API credentials at runtime through environment variables, an SSH agent, or a secret mount outside the repository and build context, as appropriate. Keep keys, tokens, credential files and credential-bearing URLs out of Git, logs, archives and images. Use synthetic fixtures and placeholder values in examples.
- Review staged filenames, file contents and commit history before pushing. Check generated archives separately and stage only the files they need. Keep model weights, task payloads, run logs and local state outside the source tree committed to Git.

## Development and verification

- Keep reference patches and withheld verifier tests separate from agent prompts, observations and training records. Apply task identity exclusions before collecting or training and use the same qualified cohort for paired evaluation.
- Use a local Linux Docker daemon for Harbor workflows. Run focused CPU tests for the components you change. Follow the [training guide](grpo/README.md) for CPU diagnostics and the [runner guide](remote/README.md) for Harbor and proxy setup. Record which checks ran and which require a model, GPU or provider.
