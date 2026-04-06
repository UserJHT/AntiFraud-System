# Macau Multimodal Anti-Fraud System: Threats and Compliance Baselines

## Common Types of Fraud
- Brand Impersonation: Notifications, account freezes, payments, or unlocking from banks, government, police, telecoms, or courier services.
- Phishing Links: Short links directing to fake login/payment pages to trick users into entering credentials and verification codes.
- Fake Customer Service/Fake Police: Calls or voice messages asking for information or transfers under the pretext of law enforcement, fines, or account risks.
- Arbitrage and High Returns: Investment, gambling, or cryptocurrency schemes promising rapid profits.

## Key Brands and Institutions
- Government and Law Enforcement: Macau SAR Government, Public Security Police Force, Public Prosecutor's Office, Courts, Taxation Services.
- Finance and Payments: Local and cross-border banks, payment platforms, credit card organizations.
- Telecoms and Logistics: CTM, telecom operators, postal/courier brands.

## Channels and Methods
- SMS/IM: Traditional Chinese/Cantonese expressions, mixed with English and Portuguese; highly templated, containing short links and verification codes.
- Voice: Calls or audio clips in Cantonese, Mandarin, or Portuguese, possibly using deepfake voice tones and emotions.
- Web: IDN domains, fake certificates, static resource and icon copying, form data collection.

## Suspicious Evidence Features
- URL: Short links/multi-step redirects, suspicious TLDs, brand domain lookalikes, paths containing login/payment, abnormal certificate CN.
- SMS: Urgent action words, sensitive entities (account/verification code/fine/remittance), brand-short link combinations.
- Audio: Inconsistent voiceprints, concentrated sections of forgery traces, mismatch with call number ownership.

## Compliance and Privacy
- Data Minimization: Only process fields necessary for detection; sensitive information is anonymized or not stored.
- Authorization and Notification: Explicit authorization on mobile; audio detection requires active user consent.
- Cross-Border Data Flow: Comply with Macau Personal Data Protection laws; local storage and access audits when necessary.
- Audit and Versioning: Keep records of model/rule/dictionary versions; retain alert and incident handling logs.

## Evaluation Metrics
- Accuracy/Recall/F1, PR/ROC; audio EER; latency and edge-side power consumption.
- Business Metrics: Brand impersonation interception rate, changes in user reports, incident handling time.
























