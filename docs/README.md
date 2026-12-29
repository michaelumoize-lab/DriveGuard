# DriveGuard — Documentation Index

## Start here

| Document | Read it to |
| :--- | :--- |
| [Development Setup](DEVELOPMENT.md) | Install, configure, run and test the project |
| [System Architecture](ARCHITECTURE.md) | See how the two engines, the web app and the database fit together |
| [Code Style and Organisation](CODE_STYLE.md) | Know where code belongs and how it is written |
| [Limitations and Future Work](LIMITATIONS_AND_FUTURE_WORK.md) | Know what the system cannot do, and why |

## Reference

| Document | Covers |
| :--- | :--- |
| [Mathematical and Algorithmic Spec](02_mathematical_and_algorithmic_spec.md) | EAR, MAR, calibration statistics, head pose and PERCLOS |
| [Architecture and Schemas](03_system_architecture_and_schemas.md) | Data flows, telemetry format and database design |
| [Frontend and Backend Contract](FRONTEND_BACKEND_CONTRACT.md) | The local API between the dashboard and the Python engine |
| [Database Migrations](../frontend/prisma/README.md) | Changing the schema and applying it to Neon safely |
| [Phone Camera Setup](PHONE_CAMERA_SETUP_GUIDE.md) | Using a phone as the camera |
| [Embedded Hardware Subsystem](05_embedded_hardware_subsystem.md) | The planned alert unit (not built) |

## Evaluation

| Document | Covers |
| :--- | :--- |
| [Evaluation Protocol](evaluation/EVALUATION_PROTOCOL.md) and [Session Script](evaluation/SESSION_SCRIPT.md), with a [printable recording-day kit](evaluation/kit/DriveGuard_Study_Kit.pdf) | How study sessions are recorded and scored |
| [Real-World Validation](REAL_WORLD_VALIDATION.md) | Conditions and targets for field tests |
| [Verification Record, 9 December 2026](verification/G15_VERIFICATION_RECORD.md) | Test results with their raw logs |

## Academic

| Document | Covers |
| :--- | :--- |
| [Supervisor Architecture Guide](SUPERVISOR_ARCHITECTURE_GUIDE.md) | A walk through the code, with viva questions |
| [Academic Novelty and Defense Guide](ACADEMIC_NOVELTY_AND_DEFENSE_GUIDE.md) | Contributions and comparison with other work |
| [Competitive Analysis](01_competitive_analysis_and_uniqueness.md) | Existing systems |
| [Experimental Protocol and Work Plan](04_experimental_protocol_and_wbs.md) | The original study design |

## Archive

Finished audits and plans, kept for the project's history. They describe the code as it was then.

| Document | Date and purpose |
| :--- | :--- |
| [Technical Audit for Graduate Report 1](archive/GRADUATE_REPORT_1_TECHNICAL_AUDIT.md) | 9 December 2026: feature inventory, research comparison, draft report text |
| [Core System Audit](archive/CORE_SYSTEM_AUDIT.md) | 20 November 2026: 28 findings, since fixed |
| [Technical Debt Record](archive/TECHNICAL_DEBT.md) | Clean-up of the earlier cloud-based design |
| [Phase-by-Phase Plan](archive/PHASE_BY_PHASE_PLAN.md) | The original roadmap |
| [Browser AI Migration](archive/architecture-migration-browser-ai.md) | Why detection moved from a server into the browser |
