# Historical Record

This repository is preserved as a Cor.株式会社 independent self-dialogue voice AI project.

## Position

- Repository: `Cor-Incorporated/self-dialogue-ai`
- Public repository created on GitHub: 2026-02-17
- Maintained as a separate codebase from `milaos-realtime-avatar`

The repository represents a local self-dialogue / digital twin workflow. It must not receive code, prompts, assets, logs, or customer-specific materials from `milaos-realtime-avatar`.

## Scope

The project implements:

- Offline STT
- Local LLM integration through Ollama
- Local TTS and voice clone workflows
- Gradio UI
- Local knowledge management

These are general architecture patterns. Customer-specific data, prompts, sample audio, production logs, or private documents must remain outside this repository.

## Boundary

Allowed in this repository:

- Source code written for this project
- Generic examples and tests
- Public OSS dependency references
- Personal self-dialogue / persona materials intentionally maintained by Cor.

Not allowed in this repository:

- Customer-provided prompts, datasets, logs, recordings, model weights, or assets
- `milaos-realtime-avatar` source files copied into this repository
- Private chat logs, contract materials, or negotiation notes
- Google Drive / cloud storage URLs for customer-provided materials
- Generated investigation reports containing confidential recipient/context details

## Provenance Rule

If code is moved into this repository in the future, record:

- Source repository
- Source commit hash
- Files copied or rewritten
- Whether the source is Cor. independent, third-party OSS, or customer-specific
- Reviewer approval date

When in doubt, do not copy. Reimplement from a generic requirement instead.
