# Security Policy

## Project Status & Scope

VROOOM is an experimental personal software Vulkan 1.4 driver — it is **not**
an officially supported Google product and is **not** intended as a production
security boundary.

- **Default build**: Like any standard Vulkan ICD, VROOOM assumes trusted host
  API callers (valid handles, host memory pointers, and local applications).
- **Hardened build (`--features hardened`)**: Adds best-effort runtime bounds,
  pointer-range, and loop-fuel checks for untrusted shader inputs, provided
  as-is without security guarantees.

## Reporting Issues

- **Code bugs, crashes, or safety issues in VROOOM**: Please open a regular
  [GitHub issue](https://github.com/google/vrooom/issues) (or a pull request)
  with a minimal reproducer.
- **Repository or supply-chain issues** (e.g., GitHub Actions workflows or
  repository configuration): Please use <https://g.co/vulnz>.

## Bug Bounty Eligibility

Eligibility for the
[Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security)
is determined by the
[Google Open Source Software Vulnerability Reward Program Rules](https://bughunters.google.com/about/rules/open-source/google-open-source-software-vulnerability-reward-program-rules).
As an experimental repository, product vulnerabilities in VROOOM are not
eligible for monetary rewards.
