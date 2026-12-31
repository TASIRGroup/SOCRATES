# Security

The review service is designed for local use and binds to `127.0.0.1`. Reviewer identifiers are study identifiers, not authenticated user accounts. Do not expose the service to an untrusted network without adding authentication and deployment controls.

Keep screenshots, participant records, session databases, credentials, and model files out of Git. Only serve screenshots from the configured media directory.

To report a vulnerability, use the repository's private reporting option if it is enabled. Otherwise, contact the maintainer through the contact information on their GitHub profile. Do not include private data or working exploits in a public issue.
