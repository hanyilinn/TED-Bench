"""All effects use explicit anchors; missing anchors stay missing."""
import math

def recovery_fraction(loss, gain):
    """Ratio for the same aggregation level as its reported loss and gain."""
    return None if loss is None or loss <= 0.01 or gain is None else gain / loss

def effects(clean, noisy, processed, frozen_noisy=None, processed_clean=None):
    for value in [clean,noisy,processed,frozen_noisy,processed_clean]:
        if value is not None and (not math.isfinite(float(value)) or not 0<=float(value)<=1):
            raise ValueError('Task score must be finite and in [0, 1]')
    loss=None if clean is None or noisy is None else clean-noisy
    gain=None if noisy is None or processed is None else processed-noisy
    return {
        'clean_score':clean,'noisy_score':noisy,'system_score':processed,
        'corruption_loss':loss,'plugin_gain':gain,
        'system_gain_vs_frozen':None if frozen_noisy is None or processed is None else processed-frozen_noisy,
        'clean_preservation_gain':None if processed_clean is None or clean is None else processed_clean-clean,
        'remaining_gap':None if clean is None or processed is None else clean-processed,
        'recovery_fraction':recovery_fraction(loss, gain),
    }
