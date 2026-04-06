# Data and Privacy Compliance Plan (Macau)

## Processing Principles
- Lawful, fair, and transparent: specific purposes for fraud detection and alerting.
- Data minimization: collect only fields necessary for detection; personal content is not stored by default.
- Accuracy and updates: dictionaries and models are regularly updated, with channels for error correction.
- Storage limitation: logs and samples are retained for the shortest necessary period and automatically deleted when expired.

## Fields and Retention
- URL/SMS: text content is anonymized (accounts/verification codes/names) and only retained as necessary.
- Audio: embeddings or segmented scores are extracted on the device, original audio is not uploaded by default.
- Metadata: timestamp, device type, version, region; precise location is not collected.

## Authorization and User Rights
- Explicit authorization: pop-up explanation and consent when first enabling each detection module.
- Withdrawal and deletion: users can disable modules and request deletion of associated data at any time.
- Portability and access: provide export and query of detection records and alerts.

## Cross-Border and Third Parties
- Prefer data localization; cross-border transmission requires legal basis and contractual safeguards.
- Third-party services (short URL resolution/threat intelligence) only receive necessary fields and data is anonymized.

## Security Controls
- Transmission: HTTPS and certificate verification; encryption for audio and text.
- Storage: encryption, access control, audit logs; credentials and keys are managed securely.
- Rate limits and anti-abuse: API rate limiting, task queues, anomaly detection.

## Compliance Audit
- Versioning and audit: record versions of models/rules/dictionaries; access and processing logs.
- Impact assessment: regularly carry out Data Protection Impact Assessments (DPIA).















