# Security Policy

Sentinel Vision OS processes **biometric data** (face images and embeddings) and handles camera credentials. We take
security reports seriously.

## Reporting a vulnerability

**Please do not open a public issue, pull request or discussion for a security problem.**

Report it privately through GitHub: open the **Security** tab of this repository and choose
**Report a vulnerability**. If that option is not available to you, contact the maintainers through a private channel
you already have with them.

Please include:

- what you found and where (file, endpoint or component),
- steps to reproduce, or a proof of concept,
- the impact you expect, and the version or commit you tested.

We acknowledge reports as soon as we can and keep you informed until a fix ships.

## If you find a credential

If you find a password, API key, token or connection string in this repository or its history, **report it privately
and do not use it.** We will rotate it. Removing a secret from the latest commit does not make it safe: anything that
was ever committed must be treated as exposed.

## Supported versions

Security fixes go to the default branch (`main`) and to the most recent tagged pilot release.

## Hardening checklist for operators

- Generate every secret separately and run `python scripts/preflight.py`, which refuses placeholders and weak values.
- Keep the stack behind Caddy: in the production Compose file only Caddy publishes ports. Never publish the go2rtc
  relay, the database or Redis, because the relay's API lists camera URLs with their passwords.
- Use named accounts for daily work and keep the root admin password for emergencies.
- Back up `FACE_CROP_KEY`. Losing it makes encrypted enrolment crops unreadable.
- Rotate `SECRET_KEY`, `EDGE_API_KEY` and database passwords whenever a person with access leaves, or after any
  suspected exposure.
- Keep footage, face crops, enrolment images and databases out of git. See [`.gitignore`](.gitignore).
