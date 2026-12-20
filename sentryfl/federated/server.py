"""
Aggregation Server Module for SentryFL

Implements the AggregationServer class that coordinates federated learning rounds,
aggregates client model updates, and manages the global model.

Key Features:
- Broadcast global model to selected clients
- Collect parameter updates from participating clients
- FedAvg aggregation (weighted averaging by client sample counts)
- NaN/Inf validation to exclude invalid updates
- Asynchronous client participation support
- Checkpoint saving every N rounds
- Aggregation statistics logging (parameter variance, client participation)

Requirements: 7.1, 7.2, 7.3, 7.6, 7.7, 7.8, 7.9, 7.10, 7.11
"""

import io
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any
import logging
import copy
from numbers import Integral
from pathlib import Path
import time
import numpy as np

logger = logging.getLogger(__name__)


class AggregationServer:
    """
    Federated learning aggregation server for global model coordination.
    
    The server:
    1. Broadcasts global model parameters to selected clients
    2. Collects parameter updates from participating clients
    3. Performs FedAvg aggregation (weighted by client sample counts)
    4. Validates updates for NaN/Inf values
    5. Supports asynchronous client participation
    6. Saves checkpoints periodically
    7. Logs aggregation statistics
    
    Args:
        model: PyTorch model (global model architecture)
        checkpoint_dir: Directory for saving model checkpoints
        checkpoint_frequency: Save checkpoint every N rounds
        device: Device for computation ('cpu' or 'cuda')
        
    Example:
        >>> model = PLMAnomalyDetector(input_dim=38)
        >>> server = AggregationServer(
        ...     model=model,
        ...     checkpoint_dir='./checkpoints',
        ...     checkpoint_frequency=10
        ... )
        >>> # Broadcast to clients
        >>> global_params = server.broadcast_global_model()
        >>> 
        >>> # Collect updates from clients
        >>> server.collect_client_updates(client_id='client_0', 
        ...                                parameters=client_params,
        ...                                num_samples=1000)
        >>> 
        >>> # Aggregate updates
        >>> server.aggregate_updates(round_num=1)
    """
    
    def __init__(
        self,
        model: nn.Module,
        checkpoint_dir: str = './checkpoints',
        checkpoint_frequency: int = 10,
        device: str = 'cpu',
        use_byzantine_robust: bool = False,
        dp_fedavg: Optional[Any] = None,
        privacy_budget: Optional[Any] = None,
        dp_min_clients: int = 2
    ):
        """
        Initialize aggregation server.

        Args:
            model: Global model architecture
            checkpoint_dir: Directory for saving checkpoints
            checkpoint_frequency: Save checkpoint every N rounds
            device: Device for computation
            use_byzantine_robust: Enable Byzantine-robust aggregation
            dp_fedavg: Optional DPFedAvgMechanism. When provided, aggregation uses
                aggregate-level DP-FedAvg (clip client deltas + add Gaussian noise
                once per round) instead of plain FedAvg / trimmed mean. This is the
                v2 default privacy mechanism (see sentryfl/privacy/dp_fedavg.py).
            privacy_budget: Optional PRVBudget stepped once per DP-FedAvg round to
                track a single cumulative (epsilon, delta) across the federation.
            dp_min_clients: Minimum participating clients required for a DP-FedAvg
                round (the added noise scales as 1/num_clients; too few clients makes
                the aggregate unusable). Ignored for non-DP aggregation.

        Requirements: 7.1, 7.11; v2 FR-1.1-1.5
        """
        self.global_model = model.to(device)
        self.device = device
        self.checkpoint_frequency = checkpoint_frequency
        self.use_byzantine_robust = use_byzantine_robust
        self.dp_fedavg = dp_fedavg
        self.privacy_budget = privacy_budget
        self.dp_min_clients = dp_min_clients
        # Cache of the global (trainable) params at the start of the round, used to
        # form per-client update deltas for DP-FedAvg.
        self._round_global: Optional[Dict[str, torch.Tensor]] = None
        self._base_global: Optional[Dict[str, torch.Tensor]] = None
        self._trusted_anchor_delta: Optional[Dict[str, torch.Tensor]] = None
        self._validation_data: Optional[Any] = None
        self._validation_labels: Optional[Any] = None
        self._validation_baseline: Optional[Dict[str, float]] = None
        self._validation_thresholds: Dict[str, float] = {
            "max_acc_drop": 0.03,
            "max_auc_drop": 0.025,
            "max_loss_ratio": 1.4,
        }
        self._last_round_rejected: bool = False
        self._last_rejection_reason: Optional[str] = None
        self._last_byzantine_diag: Dict[str, Any] = {}
        self._last_validation_metrics: Optional[Dict[str, float]] = None
        self._last_accepted_count: int = 0
        self._last_round_rejected_map: Dict[str, str] = {}

        # Setup checkpoint directory
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Client update storage
        self.pending_updates: Dict[str, Dict[str, Any]] = {}
        self.rejected_updates: Dict[str, str] = {}
        self.aggregation_history: List[Dict[str, Any]] = []

        # Training state
        self.current_round = 0
        self.total_clients = 0
        self.participating_clients = set()

        logger.info(
            f"Initialized AggregationServer with checkpoint_dir={checkpoint_dir}, "
            f"checkpoint_frequency={checkpoint_frequency}, device={device}, "
            f"byzantine_robust={use_byzantine_robust}, "
            f"dp_fedavg={'on' if dp_fedavg is not None else 'off'}"
        )
    
    def broadcast_global_model(self, client_ids: Optional[List[str]] = None) -> Dict[str, torch.Tensor]:
        """
        Broadcast global model parameters to selected clients.
        
        Creates a copy of global model parameters to send to clients.
        Parameters are detached from computation graph and moved to CPU
        for transmission.
        
        Args:
            client_ids: Optional list of client IDs to broadcast to
                       If None, broadcasts to all clients
        
        Returns:
            Dictionary of global model parameters (on CPU)
            
        Requirements: 7.1
        """
        logger.info(
            f"Broadcasting global model to "
            f"{len(client_ids) if client_ids else 'all'} clients"
        )
        
        # Extract global model parameters
        global_parameters = {}
        for name, param in self.global_model.named_parameters():
            # Detach and move to CPU for transmission
            global_parameters[name] = param.detach().clone().cpu()

        # Cache the round's global params so DP-FedAvg can form per-client deltas
        # (delta = client_params - global_params at broadcast time).
        self._round_global = {
            name: p.clone() for name, p in global_parameters.items()
        }
        if self._base_global is None:
            self._base_global = {
                name: p.clone() for name, p in global_parameters.items()
            }

        logger.debug(
            f"Broadcasted {len(global_parameters)} parameter tensors"
        )

        return global_parameters

    def set_validation_guard(
        self,
        val_data: Any,
        val_labels: Any,
        max_acc_drop: float = 0.03,
        max_auc_drop: float = 0.025,
        max_loss_ratio: float = 1.4,
    ) -> Optional[Dict[str, float]]:
        """Configure a clean validation set to reject poisoned round candidates."""
        from sentryfl.federated.poison_guard import evaluate_model_metrics

        self._validation_data = val_data
        self._validation_labels = val_labels
        self._validation_thresholds = {
            "max_acc_drop": float(max_acc_drop),
            "max_auc_drop": float(max_auc_drop),
            "max_loss_ratio": float(max_loss_ratio),
        }
        self._validation_baseline = evaluate_model_metrics(
            self.global_model, val_data, val_labels, device=self.device
        )
        return self._validation_baseline
    
    def collect_client_updates(
        self,
        client_id: str,
        parameters: Dict[str, torch.Tensor],
        num_samples: int,
        metrics: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Collect parameter updates from a participating client.
        
        Validates updates for NaN/Inf values before accepting.
        Stores updates with client metadata for aggregation.
        
        Args:
            client_id: Unique client identifier
            parameters: Dictionary of updated parameters from client
            num_samples: Number of training samples used by client
            metrics: Optional training metrics from client
            
        Requirements: 7.2, 7.9
        """
        logger.info(
            f"Collecting updates from client {client_id} "
            f"({num_samples} samples)"
        )
        
        # Validate the complete transport contract before accepting an update.
        is_valid, invalid_params = self._validate_parameters(parameters)
        rejection_reason = None
        if not isinstance(num_samples, Integral) or isinstance(num_samples, bool) or num_samples <= 0:
            rejection_reason = f"num_samples must be a positive integer, got {num_samples!r}"
        elif not is_valid:
            rejection_reason = (
                "non-finite or incompatible parameters: " + ", ".join(invalid_params)
            )

        if rejection_reason is not None:
            logger.warning(
                f"Client {client_id} sent invalid updates ({rejection_reason}). "
                "Excluding client from aggregation."
            )
            self.rejected_updates[client_id] = rejection_reason
            return False
        
        # Store valid update
        self.pending_updates[client_id] = {
            'parameters': parameters,
            'num_samples': num_samples,
            'metrics': metrics or {},
            'timestamp': time.time()
        }
        
        self.participating_clients.add(client_id)
        
        logger.info(
            f"Accepted updates from client {client_id}. "
            f"Total pending: {len(self.pending_updates)}"
        )
        self.rejected_updates.pop(client_id, None)
        return True

    def collect_serialized_update(
        self,
        client_id: str,
        payload: bytes,
        num_samples: int,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Receive and validate a client upload payload before aggregation."""
        if not isinstance(payload, (bytes, bytearray)) or not payload:
            self.rejected_updates[client_id] = "upload payload must be non-empty bytes"
            return False
        try:
            parameters = torch.load(io.BytesIO(payload), map_location='cpu')
        except (OSError, RuntimeError, EOFError, ValueError) as exc:
            self.rejected_updates[client_id] = f"invalid upload payload: {exc}"
            return False
        return self.collect_client_updates(
            client_id=client_id,
            parameters=parameters,
            num_samples=num_samples,
            metrics=metrics,
        )
    
    def _validate_parameters(
        self,
        parameters: Dict[str, torch.Tensor]
    ) -> Tuple[bool, List[str]]:
        """
        Validate parameters for NaN/Inf values.
        
        Args:
            parameters: Dictionary of parameter tensors
            
        Returns:
            Tuple of (is_valid, invalid_parameter_names)
            
        Requirements: 7.9
        """
        invalid_params = []
        if not isinstance(parameters, dict) or not parameters:
            return False, ["update must be a non-empty parameter dictionary"]

        # A client may send a strict subset of model parameters for PEFT, but
        # every transmitted key must belong to the model and all clients in a
        # round must use the same subset with compatible shape and dtype.
        model_parameters = dict(self.global_model.named_parameters())
        expected_names = (
            set(self.pending_updates[next(iter(self.pending_updates))]['parameters'])
            if self.pending_updates else None
        )
        for name, param in parameters.items():
            if name not in model_parameters:
                invalid_params.append(f"{name} (unknown parameter)")
                continue
            if not isinstance(param, torch.Tensor):
                invalid_params.append(f"{name} (not a tensor)")
                continue
            if param.shape != model_parameters[name].shape:
                invalid_params.append(
                    f"{name} (shape {tuple(param.shape)} != {tuple(model_parameters[name].shape)})"
                )
            if param.dtype != model_parameters[name].dtype:
                invalid_params.append(
                    f"{name} (dtype {param.dtype} != {model_parameters[name].dtype})"
                )
            if param.is_floating_point() or param.is_complex():
                if torch.isnan(param).any():
                    invalid_params.append(f"{name} (NaN)")
                if torch.isinf(param).any():
                    invalid_params.append(f"{name} (Inf)")

        if expected_names is not None and set(parameters) != expected_names:
            invalid_params.append(
                f"parameter keys {sorted(parameters)} do not match "
                f"round keys {sorted(expected_names)}"
            )

        return len(invalid_params) == 0, invalid_params
    
    def aggregate_updates(
        self,
        round_num: int,
        min_clients: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Aggregate client updates using FedAvg or Byzantine-robust method.
        
        Performs weighted averaging of client parameters by their sample counts.
        Updates global model with aggregated parameters.
        Logs aggregation statistics and saves checkpoints periodically.
        
        Args:
            round_num: Current training round number
            min_clients: Minimum number of clients required for aggregation.
                When omitted, uses ``self.dp_min_clients`` for DP-FedAvg and 1
                otherwise. Passing ``min_clients=1`` explicitly permits single-client
                sequential aggregation even when DP-FedAvg is configured.
            
        Returns:
            Dictionary with aggregation statistics
            
        Requirements: 7.3, 7.6, 7.7, 7.8, 7.10, 7.11
        """
        prev_round = self.current_round
        self.current_round = round_num

        if min_clients is None:
            effective_min = self.dp_min_clients if self.dp_fedavg is not None else 1
        else:
            if min_clients < 1:
                raise ValueError(f"min_clients must be >= 1, got {min_clients}")
            effective_min = (
                1
                if min_clients == 1
                else (
                    max(min_clients, self.dp_min_clients)
                    if self.dp_fedavg is not None
                    else min_clients
                )
            )
        
        logger.info(
            f"Starting aggregation for round {round_num} "
            f"with {len(self.pending_updates)} clients"
        )

        # Check minimum client requirement
        if len(self.pending_updates) < effective_min:
            self.current_round = prev_round
            logger.warning(
                f"Insufficient clients for aggregation: "
                f"{len(self.pending_updates)} < {effective_min}"
            )
            return {
                'round': round_num,
                'status': 'insufficient_clients',
                'num_clients': len(self.pending_updates),
                'accepted_updates': len(self.pending_updates),
                'rejected_updates': dict(self.rejected_updates),
            }

        # Execute aggregation with Byzantine cohort filtering and validation rollback guard.
        aggregated_params = self._execute_protected_aggregation(round_num=round_num)
        if getattr(self, "_last_round_rejected", False):
            stats = self._compute_aggregation_statistics()
            self.current_round = prev_round
            stats["round"] = prev_round
            stats["attempted_round"] = round_num
            stats["num_participating_clients"] = len(self.pending_updates)
            stats["aggregation_method"] = (
                "dp_fedavg"
                if self.dp_fedavg is not None
                else ("trimmed_mean" if self.use_byzantine_robust else "fedavg")
            )
            stats["status"] = "rejected_byzantine"
            stats["byzantine_reason"] = self._last_rejection_reason
            stats["rolled_back"] = True
            self.pending_updates.clear()
            return stats
        
        # Update global model and clear stale round-start reference so the next
        # round uses the updated global parameters as its baseline.
        self._update_global_model(aggregated_params)
        self._round_global = None
        
        # Compute aggregation statistics
        stats = self._compute_aggregation_statistics()
        stats['round'] = round_num
        stats['num_participating_clients'] = len(self.pending_updates)
        stats['accepted_updates'] = (
            getattr(self, '_last_accepted_count', len(self.pending_updates))
            if self.use_byzantine_robust
            else len(self.pending_updates)
        )
        stats['rejected_updates'] = (
            dict(getattr(self, '_last_round_rejected_map', {}))
            if self.use_byzantine_robust
            else dict(self.rejected_updates)
        )
        if self.dp_fedavg is not None:
            stats['aggregation_method'] = 'dp_fedavg'
            stats.update(getattr(self, '_last_dp_stats', {}))
        elif self.use_byzantine_robust:
            stats['aggregation_method'] = 'trimmed_mean'
        else:
            stats['aggregation_method'] = 'fedavg'
        
        # Log statistics
        logger.info(
            f"Round {round_num} aggregation complete: "
            f"{stats['num_participating_clients']} clients, "
            f"avg_param_variance={stats['avg_parameter_variance']:.6f}"
        )
        
        # Apply validated client calibration buffers cleanly (non-parametric inference thresholds)
        accepted_cals = [
            (upd.get('metrics') or {}).get('_calibration_buffers')
            for cid, upd in self.pending_updates.items()
            if cid not in (stats.get('rejected_updates') or {})
            and isinstance((upd.get('metrics') or {}).get('_calibration_buffers'), dict)
        ]
        if accepted_cals:
            self._apply_calibration_buffers(accepted_cals)

        # Save aggregation history
        self.aggregation_history.append(stats)
        
        # Save checkpoint if needed
        if round_num % self.checkpoint_frequency == 0:
            self.save_checkpoint(round_num)
        
        # Clear pending updates for next round
        self.pending_updates.clear()
        self.rejected_updates.clear()
        
        return stats

    @torch.no_grad()
    def _apply_calibration_buffers(self, buffer_dicts: List[Dict[str, Any]]) -> None:
        """Merge accepted client operating mode & scalar threshold buffers onto the global model safely."""
        model_buffers = dict(self.global_model.named_buffers())
        allowed = {
            "cls_threshold",
            "is_unsupervised",
        }
        latest_cal = buffer_dicts[-1]
        for bname, raw_val in latest_cal.items():
            if bname not in allowed or bname not in model_buffers:
                continue
            target_buf = model_buffers[bname]
            try:
                t_val = torch.as_tensor(raw_val, dtype=target_buf.dtype, device=target_buf.device)
                if t_val.shape != target_buf.shape:
                    continue
                if t_val.is_floating_point() and (torch.isnan(t_val).any() or torch.isinf(t_val).any()):
                    continue
                if bname == "cls_threshold":
                    t_val = t_val.clamp(0.015, 0.90)
                elif bname == "calibrated_threshold":
                    t_val = t_val.clamp(1.5, 5.0)
                elif bname == "is_unsupervised":
                    t_val = t_val.clamp(0, 1)
                elif bname in ("channel_err_base", "normal_score_iqr"):
                    t_val = t_val.clamp_min(0.05)
                target_buf.copy_(t_val)
            except Exception:
                continue
        if "is_unsupervised" in latest_cal and hasattr(self.global_model, "set_supervised_mode"):
            try:
                unsup_val = int(torch.as_tensor(latest_cal["is_unsupervised"]).item())
                self.global_model.set_supervised_mode(unsup_val == 0)
            except Exception:
                pass
    
    def _fedavg_aggregate(self) -> Dict[str, torch.Tensor]:
        """
        Perform FedAvg aggregation (weighted averaging by sample counts).
        
        Algorithm:
        For each parameter:
            aggregated_param = sum(client_param * client_samples) / total_samples
        
        Returns:
            Dictionary of aggregated parameters
            
        Requirements: 7.3
        """
        logger.debug("Performing FedAvg aggregation")
        
        # Calculate total samples across all clients
        total_samples = sum(
            update['num_samples'] 
            for update in self.pending_updates.values()
        )
        
        # Initialize aggregated parameters
        aggregated_params = {}
        param_names = list(next(iter(self.pending_updates.values()))['parameters'].keys())
        
        for param_name in param_names:
            # Weighted sum of parameters
            weighted_sum = None
            
            for client_id, update in self.pending_updates.items():
                client_param = update['parameters'][param_name].to(self.device)
                weight = update['num_samples'] / total_samples
                
                if weighted_sum is None:
                    weighted_sum = weight * client_param
                else:
                    weighted_sum += weight * client_param
            
            aggregated_params[param_name] = weighted_sum
        
        logger.debug(
            f"FedAvg aggregation complete for {len(aggregated_params)} parameters"
        )
        
        return aggregated_params
    
    def _byzantine_robust_aggregate(self) -> Dict[str, torch.Tensor]:
        """
        Perform Byzantine-robust aggregation using Trimmed Mean.
        
        This method is imported from ByzantineRobustAggregator if enabled.
        Falls back to FedAvg if not available.
        
        Returns:
            Dictionary of aggregated parameters
            
        Requirements: 7.4, 7.5
        """
        logger.debug("Byzantine-robust aggregation requested")
        
        # Import Byzantine aggregator
        try:
            from sentryfl.federated.byzantine_aggregator import ByzantineRobustAggregator
            
            eff_trim = 0.25 if len(self.pending_updates) == 4 else (0.2 if len(self.pending_updates) >= 5 else 0.1)
            aggregator = ByzantineRobustAggregator(trim_ratio=eff_trim)
            aggregated_params = aggregator.aggregate(self.pending_updates, self.device)
            
            logger.debug("Byzantine-robust aggregation complete")
            return aggregated_params
            
        except ImportError:
            logger.warning(
                "ByzantineRobustAggregator not available, "
                "falling back to FedAvg"
            )
            return self._fedavg_aggregate()
    
    def _dp_fedavg_aggregate(self) -> Dict[str, torch.Tensor]:
        """
        Aggregate-level DP-FedAvg: clip each client's update delta, average the
        clipped deltas, add one Gaussian noise draw, and return the new absolute
        global parameters (global + noised mean delta).

        Steps the privacy budget once (one round = one subsampled-Gaussian
        mechanism at the client/entity level).

        Returns:
            Dictionary of new absolute global parameters.

        Requirements: v2 FR-1.1, FR-1.2, FR-1.3, FR-1.4, FR-1.5
        """
        logger.debug("Performing DP-FedAvg aggregation (clip delta + Gaussian noise)")

        # Reference global params at round start; only materialize keys actually
        # present in submitted updates so frozen backbone weights aren't cloned.
        if self._round_global is not None:
            reference = self._round_global
        else:
            submitted_keys = {
                name
                for update in self.pending_updates.values()
                for name in update['parameters'].keys()
            }
            reference = {
                name: p.detach().cpu()
                for name, p in self.global_model.named_parameters()
                if name in submitted_keys
            }

        # Form per-client deltas over the parameter names the clients actually sent
        # (adapters/head for FFA-LoRA; whatever was transmitted otherwise).
        deltas: List[Dict[str, torch.Tensor]] = []
        for client_id, update in self.pending_updates.items():
            params = update['parameters']
            delta = {}
            for name, tensor in params.items():
                if name in reference:
                    delta[name] = tensor.detach().cpu() - reference[name].cpu()
                else:
                    # Parameter not in the broadcast reference (e.g. new adapter):
                    # treat the reference as zero so the full value is the delta.
                    delta[name] = tensor.detach().cpu().clone()
            deltas.append(delta)

        # Clip each delta and aggregate (mean + noise).
        aggregated_delta, pre_clip_norms = self.dp_fedavg.clip_and_aggregate(deltas)

        # Apply the noised mean delta to the reference to get new absolute params.
        aggregated_params: Dict[str, torch.Tensor] = {}
        for name, d in aggregated_delta.items():
            base = reference[name].to(d.device) if name in reference else torch.zeros_like(d)
            aggregated_params[name] = base + d

        # Account one round of privacy budget.
        self._last_dp_stats = {
            'clip_norm': self.dp_fedavg.clip_norm,
            'noise_multiplier': self.dp_fedavg.noise_multiplier,
            'mean_pre_clip_norm': float(sum(pre_clip_norms) / len(pre_clip_norms)) if pre_clip_norms else 0.0,
            'max_pre_clip_norm': float(max(pre_clip_norms)) if pre_clip_norms else 0.0,
        }
        if self.privacy_budget is not None:
            self.privacy_budget.step()
            # epsilon is undefined/infinite when noise_multiplier == 0 (no privacy);
            # guard the accountant call so a noiseless clipping-only ablation still runs.
            try:
                if getattr(self.dp_fedavg, 'noise_multiplier', 0.0) > 0:
                    self._last_dp_stats['epsilon'] = self.privacy_budget.epsilon(
                        getattr(self.privacy_budget, 'target_delta', 1e-5)
                    )
                else:
                    self._last_dp_stats['epsilon'] = float('inf')
            except (OverflowError, ValueError) as exc:
                logger.warning(f"Could not compute epsilon this round: {exc}")
                self._last_dp_stats['epsilon'] = float('inf')

        logger.debug("DP-FedAvg aggregation complete")
        return aggregated_params

    def _update_global_model(self, aggregated_params: Dict[str, torch.Tensor]):
        """
        Update global model with aggregated parameters.
        
        Args:
            aggregated_params: Dictionary of aggregated parameters
            
        Requirements: 7.6
        """
        logger.debug("Updating global model with aggregated parameters")
        
        # Load aggregated parameters into global model
        model_state = self.global_model.state_dict()
        
        for name, param in aggregated_params.items():
            if name in model_state:
                model_state[name] = param
        
        self.global_model.load_state_dict(model_state)
        
        logger.debug("Global model updated successfully")

    def _execute_protected_aggregation(self, round_num: int) -> Dict[str, torch.Tensor]:
        """Run Byzantine cohort/anchor filtering and optional clean-validation rollback."""
        from sentryfl.federated.poison_guard import (
            check_validation_regression,
            evaluate_model_metrics,
            filter_byzantine_cohort,
        )

        self._last_round_rejected = False
        self._last_rejection_reason = None
        self._last_byzantine_diag = {}
        self._last_validation_metrics = None
        self._last_accepted_count = len(self.pending_updates)
        self._last_round_rejected_map = {}

        if not self.use_byzantine_robust:
            if self.dp_fedavg is not None:
                return self._dp_fedavg_aggregate()
            return self._fedavg_aggregate()

        orig_pending = dict(self.pending_updates)
        submitted_keys = {
            name
            for update in orig_pending.values()
            for name in update['parameters'].keys()
        }
        has_validation = self._validation_data is not None and self._validation_labels is not None
        pre_state = (
            {k: v.detach().cpu().clone() for k, v in self.global_model.state_dict().items()}
            if has_validation
            else None
        )
        ref_params = {
            name: param.detach().cpu().clone()
            for name, param in self.global_model.named_parameters()
            if name in submitted_keys
        }

        clean_updates, rejected_map, diag = filter_byzantine_cohort(
            orig_pending,
            reference_params=ref_params,
            trusted_anchor_delta=self._trusted_anchor_delta,
        )
        self._last_byzantine_diag = dict(diag)
        if rejected_map:
            self.rejected_updates.update(rejected_map)
            self._last_round_rejected_map.update(rejected_map)

        if not clean_updates:
            self._last_round_rejected = True
            self._last_accepted_count = 0
            self._last_rejection_reason = "; ".join(rejected_map.values()) or "all_updates_rejected_by_byzantine_filter"
            return (
                pre_state
                if pre_state is not None
                else {k: v.detach().cpu().clone() for k, v in self.global_model.state_dict().items()}
            )

        saved_budget_sd = (
            self.privacy_budget.state_dict()
            if (self.dp_fedavg is not None and self.privacy_budget is not None)
            else None
        )

        self.pending_updates = clean_updates
        try:
            if self.dp_fedavg is not None:
                self._round_global = ref_params
                aggregated_params = self._dp_fedavg_aggregate()
            else:
                aggregated_params = self._byzantine_robust_aggregate()
        finally:
            self.pending_updates = orig_pending

        if has_validation:
            baseline = self._validation_baseline
            if baseline is None:
                baseline = evaluate_model_metrics(
                    self.global_model, self._validation_data, self._validation_labels, device=self.device
                )
            candidate_state = dict(pre_state)
            for name, param in aggregated_params.items():
                if name in candidate_state:
                    candidate_state[name] = param.detach().cpu().clone()
            self.global_model.load_state_dict(candidate_state)
            candidate_metrics = evaluate_model_metrics(
                self.global_model,
                self._validation_data,
                self._validation_labels,
                device=self.device,
                fixed_threshold=baseline.get("threshold") if isinstance(baseline, dict) else None,
            )
            self._last_validation_metrics = candidate_metrics
            ok, reason = check_validation_regression(
                baseline,
                candidate_metrics,
                max_acc_drop=self._validation_thresholds.get("max_acc_drop", 0.05),
                max_auc_drop=self._validation_thresholds.get("max_auc_drop", 0.04),
                max_loss_ratio=self._validation_thresholds.get("max_loss_ratio", 1.6),
            )
            if not ok:
                self.global_model.load_state_dict(pre_state)
                if saved_budget_sd is not None:
                    from sentryfl.privacy.dp_fedavg import PRVBudget
                    self.privacy_budget = PRVBudget.from_state_dict(saved_budget_sd)
                for cid in clean_updates.keys():
                    self.rejected_updates[cid] = reason or "validation_regression"
                    self._last_round_rejected_map[cid] = reason or "validation_regression"
                self._last_round_rejected = True
                self._last_accepted_count = 0
                self._last_rejection_reason = reason
                self._last_byzantine_diag["validation_before"] = baseline
                self._last_byzantine_diag["validation_candidate"] = candidate_metrics
                self._last_byzantine_diag["rolled_back"] = True
                logger.warning("Validation guard rolled back round %s: %s", round_num, reason)
                return pre_state

            # Re-calibrate optimal threshold for the accepted candidate state so next round compares cleanly
            self.global_model.load_state_dict(candidate_state)
            self._validation_baseline = evaluate_model_metrics(
                self.global_model,
                self._validation_data,
                self._validation_labels,
                device=self.device,
            )
            self.global_model.load_state_dict(pre_state)
            self._last_byzantine_diag["validation_before"] = baseline
            self._last_byzantine_diag["validation_after"] = self._validation_baseline

        self._last_accepted_count = len(clean_updates)

        round_delta: Dict[str, torch.Tensor] = {}
        for k, v in aggregated_params.items():
            if k in ref_params and isinstance(v, torch.Tensor) and torch.is_floating_point(v):
                diff = v.detach().float().cpu() - ref_params[k].detach().float().cpu()
                if float(diff.abs().max().item()) > 1e-8:
                    round_delta[k] = diff
        if round_delta:
            if self._trusted_anchor_delta is None:
                self._trusted_anchor_delta = round_delta
            else:
                updated_anchor = dict(self._trusted_anchor_delta)
                for k, diff in round_delta.items():
                    if k in updated_anchor and updated_anchor[k].shape == diff.shape:
                        updated_anchor[k] = 0.7 * updated_anchor[k] + 0.3 * diff
                    else:
                        updated_anchor[k] = diff
                self._trusted_anchor_delta = updated_anchor

        # Clear cached _round_global so sequential rounds without explicit broadcast measure fresh deltas
        self._round_global = None
        return aggregated_params
    
    def _compute_aggregation_statistics(self) -> Dict[str, Any]:
        """
        Compute aggregation statistics for logging and monitoring.
        
        Computes:
        - Parameter variance across clients
        - Client participation rate
        - Sample distribution
        
        Returns:
            Dictionary with aggregation statistics
            
        Requirements: 7.8
        """
        stats = {}
        
        # Get parameter names
        param_names = list(next(iter(self.pending_updates.values()))['parameters'].keys())
        
        # Compute parameter variance across clients
        param_variances = []
        
        for param_name in param_names:
            # Collect parameter values from all clients
            param_values = []
            for update in self.pending_updates.values():
                param = update['parameters'][param_name].flatten().cpu().numpy()
                param_values.append(param)
            
            # Stack and compute variance
            param_stack = np.vstack(param_values)
            variance = np.var(param_stack, axis=0).mean()
            param_variances.append(variance)
        
        stats['avg_parameter_variance'] = np.mean(param_variances)
        stats['max_parameter_variance'] = np.max(param_variances)
        stats['min_parameter_variance'] = np.min(param_variances)
        
        # Client participation statistics
        total_samples = sum(update['num_samples'] for update in self.pending_updates.values())
        stats['total_samples'] = total_samples
        stats['client_sample_counts'] = {
            client_id: update['num_samples']
            for client_id, update in self.pending_updates.items()
        }
        stats['avg_samples_per_client'] = total_samples / len(self.pending_updates) if self.pending_updates else 0
        if self.use_byzantine_robust:
            stats['accepted_updates'] = getattr(self, '_last_accepted_count', len(self.pending_updates))
            stats['rejected_updates'] = dict(getattr(self, '_last_round_rejected_map', {}))
            stats['byzantine_diagnostics'] = copy.deepcopy(getattr(self, '_last_byzantine_diag', {}))
            if getattr(self, '_last_validation_metrics', None) is not None:
                stats['validation_metrics'] = dict(self._last_validation_metrics)
        
        return stats
    
    def save_checkpoint(
        self,
        round_num: int,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Save global model checkpoint.
        
        Saves:
        - Global model state dict
        - Round number
        - Aggregation history
        - Optional metadata (privacy budget, etc.)
        
        Args:
            round_num: Current training round
            metadata: Optional additional metadata to save
            
        Requirements: 7.11
        """
        checkpoint_path = self.checkpoint_dir / f"global_model_round_{round_num}.pt"
        
        logger.info(f"Saving checkpoint to {checkpoint_path}")
        
        checkpoint = {
            'checkpoint_schema_version': 2,
            'round': round_num,
            'model_state_dict': self.global_model.state_dict(),
            'aggregation_history': self.aggregation_history,
            'participating_clients': list(self.participating_clients),
            'timestamp': time.time(),
            'metadata': metadata or {},
            # Persist the federation-level privacy budget so resume keeps the
            # cumulative (epsilon, delta) instead of silently resetting it.
            'privacy_budget': (
                self.privacy_budget.state_dict()
                if self.privacy_budget is not None else None
            ),
        }
        
        try:
            torch.save(checkpoint, checkpoint_path)
            logger.info(f"Checkpoint saved successfully to {checkpoint_path}")
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")
            raise
    
    def load_checkpoint(self, checkpoint_path: str) -> Dict[str, Any]:
        """
        Load global model checkpoint for resuming training.
        
        Args:
            checkpoint_path: Path to checkpoint file
            
        Returns:
            Dictionary with checkpoint metadata
            
        Requirements: 7.11
        """
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            
            # Load model state
            self.global_model.load_state_dict(checkpoint['model_state_dict'])
            
            # Restore training state
            self.current_round = checkpoint['round']
            self.aggregation_history = checkpoint.get('aggregation_history', [])
            self.participating_clients = set(checkpoint.get('participating_clients', []))

            # Restore the privacy budget (cumulative epsilon) if present.
            budget_state = checkpoint.get('privacy_budget')
            if budget_state is not None:
                from sentryfl.privacy.dp_fedavg import PRVBudget
                self.privacy_budget = PRVBudget.from_state_dict(budget_state)
            
            logger.info(
                f"Checkpoint loaded successfully: round {self.current_round}, "
                f"{len(self.aggregation_history)} history entries"
            )
            
            return checkpoint.get('metadata', {})
            
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            raise
    
    def get_global_model(self) -> nn.Module:
        """
        Get reference to global model.
        
        Returns:
            Global model
        """
        return self.global_model
    
    def get_aggregation_history(self) -> List[Dict[str, Any]]:
        """
        Get complete aggregation history.
        
        Returns:
            List of aggregation statistics per round
        """
        return copy.deepcopy(self.aggregation_history)
    
    def reset_round(self):
        """
        Reset server state for new training round.
        
        Clears pending updates but preserves global model and history.
        """
        self.pending_updates.clear()
        logger.debug("Server state reset for new round")
    
    def __repr__(self) -> str:
        """String representation for debugging."""
        return (
            f"AggregationServer("
            f"round={self.current_round}, "
            f"clients={len(self.participating_clients)}, "
            f"checkpoint_dir='{self.checkpoint_dir}', "
            f"byzantine_robust={self.use_byzantine_robust})"
        )
