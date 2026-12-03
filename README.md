# TERPE
TERPE (Threat Exposure and Risk Profiling Engine) is an SMEs explainable insider threat solution. It uses a range of analytical processes including machine learning, individual access rights analysis, trend analysis and risk assessment to detect anomalous and possibly data leakage related staff behaviour.

# TERPE – Threat Exposure and Risk Profiling Engine

An Explainable Insider Threat Detection System for Small and Medium Enterprises (SMEs).

## Overview

TERPE (Threat Exposure and Risk Profiling Engine) is an insider threat detection system designed to identify suspicious employee activities and potential data exfiltration within Small and Medium Enterprises (SMEs).

Traditional security systems often rely on fixed rules or isolated alerts, which may fail to identify suspicious activities that develop over time. TERPE addresses this limitation by analysing employee behaviour, monitoring access-policy violations, detecting suspicious sequences of activities, and tracking changes in risk levels.

The system combines machine learning-based anomaly detection, personalized access-policy evaluation, temporal activity analysis, and dynamic risk scoring to provide explainable security alerts.

## Key Features

- **Behavioural Anomaly Detection:** Uses the Isolation Forest algorithm to identify unusual employee activities.
- **Personalized Access-Policy Evaluation:** Evaluates employee activities against individual behavioural patterns and access permissions rather than relying only on general security rules.
- **Temporal Exfiltration Detection:** Identifies suspicious sequences of activities, such as unusual after-hours access followed by USB usage and file transfers.
- **Dynamic Risk Scoring:** Tracks risk accumulation and decay based on suspicious and normal employee activities over time.
- **Peer Behaviour Comparison:** Compares employee activity with historical behaviour and peer-group patterns to identify unusual deviations.
- **Explainable Security Alerts:** Provides understandable explanations of detected threats, including relevant timestamps, files, devices, and triggered rules.

## System Methodology

TERPE follows a multi-stage detection approach:

1. **Data Collection:** Collects and processes employee activity logs from the CERT Insider Threat Dataset.
2. **Behavioural Analysis:** Establishes employee activity patterns and identifies deviations using Isolation Forest.
3. **Policy Evaluation:** Checks employee activities against personalized access policies.
4. **Temporal Analysis:** Examines sequences of suspicious activities to identify potential data exfiltration attempts.
5. **Risk Assessment:** Calculates and updates employee risk levels based on detected activities.
6. **Alert Generation:** Generates explainable alerts with supporting evidence to help security administrators investigate potential threats.

## Dataset

**CERT Insider Threat Dataset – r4.2**

The project uses the CERT Insider Threat Dataset (r4.2), which contains simulated employee activity logs, including:

- Logon and logoff activities
- File access and file operations
- USB device usage
- Email activities
- Web browsing activities

The dataset is used to analyse employee behaviour and identify potentially malicious insider activities.

## Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn, Isolation Forest
- **Data Processing:** Pandas, NumPy
- **Data Visualization:** Matplotlib / [add dashboard visualization tools used]
- **Dataset:** CERT Insider Threat Dataset (r4.2)

## Project Objectives

- Detect potentially malicious insider activities.
- Identify unusual employee behaviour through machine learning.
- Monitor personalized access-policy violations.
- Detect suspicious activity sequences that may indicate data exfiltration.
- Track employee risk progression over time.
- Generate transparent and understandable security alerts.
- Provide a practical insider threat detection approach suitable for SMEs.

## Expected Outcome

TERPE aims to provide a unified and explainable approach to insider threat detection by combining behavioural anomaly detection, personalized policy monitoring, temporal activity analysis, and dynamic risk assessment.

The system helps security administrators understand not only which activities are suspicious but also why they were flagged and how employee risk changes over time.

## Future Enhancements

- Integration with real-time employee activity monitoring.
- Improved detection accuracy through additional behavioural features.
- Advanced risk visualization and reporting.
- Integration with enterprise security monitoring systems.
- Evaluation using additional insider threat datasets.

## Project Information

**Project Name:** TERPE – Threat Exposure and Risk Profiling Engine

**Domain:** Cybersecurity | Insider Threat Detection | Machine Learning

**Target Environment:** Small and Medium Enterprises (SMEs)

**Dataset:** CERT Insider Threat Dataset (r4.2)

**Project Type:** Academic Capstone Project

---

*TERPE focuses on making insider threat detection more understandable, adaptive, and accessible for resource-constrained organizations.*
