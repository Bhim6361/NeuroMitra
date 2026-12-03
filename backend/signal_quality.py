import numpy as np

def assess_signal_quality(signal, sampling_rate=256):
    """Perform basic technical EEG signal validation."""

    try:
        data = np.asarray(signal, dtype=float).flatten()

        if data.size == 0:
            return {
                "quality": "UNCERTAIN",
                "is_valid": False,
                "issues": ["Empty signal"],
                "statistics": {},
            }

        if sampling_rate is None or sampling_rate <= 0:
            return {
                "quality": "UNCERTAIN",
                "is_valid": False,
                "issues": ["Invalid sampling rate"],
                "statistics": {"samples": int(data.size)},
            }

        if not np.all(np.isfinite(data)):
            return {
                "quality": "UNCERTAIN",
                "is_valid": False,
                "issues": ["Invalid signal values"],
                "statistics": {"samples": int(data.size), "sampling_rate": sampling_rate},
            }

        if len(data) < sampling_rate:
            return {
                "quality": "UNCERTAIN",
                "is_valid": False,
                "issues": ["Signal too short"],
                "statistics": {
                    "samples": len(data),
                    "sampling_rate": sampling_rate,
                    "duration_seconds": len(data) / sampling_rate,
                },
            }

        std_dev = float(np.std(data))
        issues = []

        if std_dev < 1e-8:
            issues.append("Flat or constant signal")

        if np.any(np.abs(data) > 1e6):
            issues.append("Unusually large signal values")

        return {
            "quality": "UNCERTAIN" if issues else "VALID_FOR_FURTHER_CHECK",
            "is_valid": not issues,
            "issues": issues,
            "statistics": {
                "samples": len(data),
                "sampling_rate": sampling_rate,
                "duration_seconds": len(data) / sampling_rate,
                "standard_deviation": std_dev,
            },
        }

    except (ValueError, TypeError):
        return {
            "quality": "UNCERTAIN",
            "is_valid": False,
            "issues": ["Invalid input"],
            "statistics": {},
        }


