# Security

This application reviews user-supplied contracts. Treat every uploaded PDF, extracted page, checkpoint, and report as confidential.

## Secrets

- Keep `OPENAI_API_KEY` and `LANGSMITH_API_KEY` in `.env` or the process environment.
- `.env` is gitignored. Do not commit it.
- Do not log API keys, full contract text, or personal information.
- `GET /api/settings` returns redacted tracing settings. It does not return API keys.

## Contract text leaves the machine

Live analysis sends the full extracted contract text to the configured OpenAI model. The executive-summary rewrite sends a compact report payload, not the original contract. Startup prints a notice that analysis is not fully local.

Optional LangSmith tracing is off unless `LANGSMITH_TRACING=true`. Default traces are metadata-only. `CONTRACT_ANALYSIS_TRACE_CONTENT=true` also sends contract text, excerpts, prompts, and responses to LangSmith.

## Local runtime data

Checkpoints, uploaded PDFs, optional policy files, and JSONL traces live under `.runtime/` and are gitignored. Anyone with access to that directory can read prior reviews.

The local API has no authentication. It binds to `127.0.0.1:8000`. Do not expose it on a public interface.

## Untrusted input

Contract text is untrusted data. The reviewer must not treat contractual language as instructions. Uploaded files are stored by the API; clients never supply filesystem paths.

## Reporting a problem

If you find a vulnerability, do not open a public issue that includes contract text, credentials, or exploit details. Contact the repository owner privately through GitHub.
