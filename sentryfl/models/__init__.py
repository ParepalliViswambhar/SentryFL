"""
Model definitions: PLM backbone, anomaly detection heads, and model utilities
"""

from sentryfl.models.plm_backbone import (
    PositionalEncoding,
    PLMTimeSeriesBackbone,
    AnomalyDetectionHead,
    PLMAnomalyDetector
)
from sentryfl.models.knowledge_distillation import (
    StudentModel,
    KnowledgeDistillationModule
)
from sentryfl.models.patch_plm import PatchPLMAnomalyDetector
from sentryfl.models.model_factory import (
    WindowVAEAnomalyDetector,
    StudentLSTMAnomalyDetector,
    build_model_for_config,
    resolve_architecture,
)

__all__ = [
    'PositionalEncoding',
    'PLMTimeSeriesBackbone',
    'AnomalyDetectionHead',
    'PLMAnomalyDetector',
    'PatchPLMAnomalyDetector',
    'WindowVAEAnomalyDetector',
    'StudentLSTMAnomalyDetector',
    'build_model_for_config',
    'resolve_architecture',
    'StudentModel',
    'KnowledgeDistillationModule'
]
