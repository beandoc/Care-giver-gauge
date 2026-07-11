from typing import Protocol, Dict, Any

class ScoringEngine(Protocol):
    """
    ScoringEngine Protocol.
    Decouples the database models and FastAPI endpoints from the clinical scoring math.
    Both CTT (v1) and IRT/CAT (v2) engines conform to this protocol.
    """
    def score(
        self,
        raw_results: Dict[str, float],
        cfs_score: int,
        phq2_score: float = None,
        historical_gaps: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Computes domain-level demand/capacity metrics, gaps, overrides, and overall indexes.
        
        Args:
            raw_results: Dict of instrument_code to raw score (e.g. {"BARTHEL": 60, "ZBI12": 18})
            cfs_score: Clinical Frailty Scale score (1-9) serving as a global demand modifier.
            phq2_score: Optional PHQ-2 score serving as a caregiver capacity modifier.
            historical_gaps: Optional dictionary of last known domain results for missing data carry-forward.
        
        Returns:
            Dict containing overall_gap_index, zone, domains list, and version stamps.
        """
        ...
