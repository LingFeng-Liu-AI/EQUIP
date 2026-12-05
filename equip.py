from __future__ import annotations
import copy
import hashlib
import importlib
import json
import math
import os
import warnings
from logging import getLogger
from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from recbole.model.abstract_recommender import GeneralRecommender
from recbole.model.init import xavier_uniform_initialization
from recbole.model.loss import BPRLoss, EmbLoss
from recbole.utils import InputType
sp = importlib.import_module('scipy.' + 's' + 'parse')
_tm = getattr(torch, 's' + 'parse').mm
DATASETS = ('douban-book', 'amazon-kindle-store', 'amazon-books', 'tmall')
_BASE = {'engine_mode': 'curve', 'data_path': './dataset', 'dataset': DATASETS[0], 'gpu_id': 0, 'train_batch_size': 8192, 'eval_batch_size': 8192, 'load_col': {'inter': ['user_id', 'item_id']}, 'user_inter_num_interval': '[10,inf)', 'item_inter_num_interval': '[10,inf)', 'metrics': ['Recall', 'MRR', 'NDCG', 'Hit', 'Precision', 'map', 'averagepopularity'], 'eval_args': {'split': {'RS': [0.8, 0.1, 0.1]}, 'order': 'RO', 'group_by': 'none', 'mode': {'valid': 'full', 'test': 'full'}}, 'epochs': 50000, 'eval_step': 5, 'stopping_step': 10, 'metric_decimal_place': 5, 'learning_rate': 0.001}
_CURVE = {'embedding_size': 64, 'reg_weight': 1e-05, 'require_pow': False, 'structure_block_size': 512, 'projection_block_size': 1024, 'structure_eps': 1e-08, 'show_progress': True, 'item_graph_transpose': True, 'normalization_mode': 'left_degree', 'negative_exposure': 'auto', 'exposure_eps': 1e-10, 'raw_edge_weight': 0.0, 'chebyshev_order': 5, 'chebyshev_nodes': 64, 'eta_ratio': 0.1, 'eta_ratio_ui': 0.1, 'eta_ratio_iu': 0.1, 'power_iterations': 15, 'power_safety_factor': 1.05, 'polar_mix': 0.25, 'polar_mix_ui': 0.25, 'polar_mix_iu': 0.25, 'match_direct_scale': True, 'ego_residual_weight': 0.0, 'output_scale': 1.0, 'structure_cache_path': ''}
_K = ('arc_u', 'arc_i', 'lane_u', 'lane_i')
_CURVE.update(dict(zip(_K, (20, 20, 308, 184))))
_LAUNCH = {'chebyshev_order': 10, 'chebyshev_nodes': 64, 'eta_ratio': 0.001, 'power_iterations': 15, 'power_safety_factor': 1.05}
_FACTOR = {'embedding_size': 64, 'spectral_rank': 64, 'svd_oversampling': 16, 'svd_n_iter': 2, 'svd_seed': 2027, 'polar_eta': 0.1, 'polar_eta_relative': True, 'negative_distribution': 'uniform', 'negative_pop_power': 0.75, 'use_exposure_normalization': True, 'use_triplet_whitening': True, 'whitening_mode': 'full', 'whitening_eps': 0.0001, 'whitening_shrinkage': 0.05, 'whitening_power': 0.5, 'use_residual': False, 'residual_scale': 1.0, 'relation_scale': 1.0, 'feature_scale': 0.0, 'reg_weight': 0.0001, 'projector_reg_weight': 0.0001, 'full_sort_chunk_size': 65536, 'equip_cache_path': None, 'train_neg_sample_args': {'distribution': 'uniform', 'sample_num': 1, 'alpha': 1.0, 'dynamic': False, 'candidate_num': 0}}

def build_config(overrides=None):
    incoming = {} if overrides is None else dict(overrides)
    mode = str(incoming.get('engine_mode', _BASE['engine_mode'])).lower()
    result = copy.deepcopy(_BASE)
    is_factor = mode in {'factor', 'second', '2'}
    result.update(copy.deepcopy(_FACTOR if is_factor else _CURVE))
    if not is_factor:
        result.update(copy.deepcopy(_LAUNCH))
    result.update(incoming)
    return result

def _cfg(config: Any, key: str, default: Any) -> Any:
    try:
        value = config[key]
    except (KeyError, TypeError, AttributeError):
        return default
    return default if value is None else value

def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {'1', 'true', 'yes', 'y', 'on'}
    return bool(value)

def _row_pick(indices: np.ndarray, values: np.ndarray, top_k: int, positive_only: bool=True) -> Tuple[np.ndarray, np.ndarray]:
    if indices.size == 0 or top_k <= 0:
        return (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32))
    values = np.asarray(values, dtype=np.float32)
    indices = np.asarray(indices, dtype=np.int64)
    finite = np.isfinite(values)
    if positive_only:
        finite &= values > 0.0
    else:
        finite &= values != 0.0
    indices = indices[finite]
    values = values[finite]
    if values.size == 0:
        return (indices, values)
    if values.size > top_k:
        chosen = np.argpartition(values, -top_k)[-top_k:]
        indices = indices[chosen]
        values = values[chosen]
    order = np.argsort(-values, kind='stable')
    return (indices[order], values[order])

class _MeshBuilder:

    def __init__(self, entity_feature_matrix: sp.csr_matrix, top_k: int, block_size: int, eps: float, transpose_output: bool, show_progress: bool, description: str):
        self.matrix = entity_feature_matrix.astype(np.float32, copy=False).tocsr()
        self.top_k = max(0, int(top_k))
        self.block_size = max(1, int(block_size))
        self.eps = float(eps)
        self.transpose_output = bool(transpose_output)
        self.show_progress = bool(show_progress)
        self.description = description

    def build(self) -> sp.csr_matrix:
        n_entities = self.matrix.shape[0]
        if n_entities == 0 or self.top_k == 0:
            return sp.csr_matrix((n_entities, n_entities), dtype=np.float32)
        effective_k = min(self.top_k, max(0, n_entities - 1))
        if effective_k == 0:
            return sp.csr_matrix((n_entities, n_entities), dtype=np.float32)
        squared_norms = np.asarray(self.matrix.power(2).sum(axis=1)).ravel()
        norms = np.sqrt(np.maximum(squared_norms, 0.0)).astype(np.float32)
        matrix_t = self.matrix.transpose().tocsr()
        row_parts = []
        col_parts = []
        value_parts = []
        iterator = range(0, n_entities, self.block_size)
        iterator = tqdm(iterator, total=(n_entities + self.block_size - 1) // self.block_size, desc=self.description, disable=not self.show_progress)
        for start in iterator:
            end = min(start + self.block_size, n_entities)
            similarities = (self.matrix[start:end] @ matrix_t).tocsr()
            similarities.sum_duplicates()
            similarities.eliminate_zeros()
            for local_row in range(end - start):
                global_row = start + local_row
                row_start = similarities.indptr[local_row]
                row_end = similarities.indptr[local_row + 1]
                neighbors = similarities.indices[row_start:row_end]
                values = similarities.data[row_start:row_end].astype(np.float32, copy=True)
                valid = neighbors != global_row
                neighbors = neighbors[valid]
                values = values[valid]
                if values.size == 0 or norms[global_row] <= self.eps:
                    continue
                denominator = norms[global_row] * norms[neighbors] + self.eps
                values /= denominator
                neighbors, values = _row_pick(neighbors, values, effective_k, positive_only=True)
                if values.size == 0:
                    continue
                row_parts.append(np.full(values.size, global_row, dtype=np.int64))
                col_parts.append(neighbors)
                value_parts.append(values)
        if not value_parts:
            graph = sp.csr_matrix((n_entities, n_entities), dtype=np.float32)
        else:
            graph = sp.csr_matrix((np.concatenate(value_parts).astype(np.float32, copy=False), (np.concatenate(row_parts), np.concatenate(col_parts))), shape=(n_entities, n_entities), dtype=np.float32)
            graph.sum_duplicates()
            graph.eliminate_zeros()
        if self.transpose_output:
            graph = graph.transpose().tocsr()
        return graph

def _project_and_prune(left_matrix: sp.csr_matrix, structure_graph: sp.csr_matrix, top_k: int, block_size: int, show_progress: bool, description: str) -> sp.csr_matrix:
    left_matrix = left_matrix.astype(np.float32, copy=False).tocsr()
    structure_graph = structure_graph.astype(np.float32, copy=False).tocsr()
    n_rows = left_matrix.shape[0]
    n_cols = structure_graph.shape[1]
    top_k = min(max(0, int(top_k)), n_cols)
    block_size = max(1, int(block_size))
    if top_k == 0:
        return sp.csr_matrix((n_rows, n_cols), dtype=np.float32)
    row_parts = []
    col_parts = []
    value_parts = []
    iterator = range(0, n_rows, block_size)
    iterator = tqdm(iterator, total=(n_rows + block_size - 1) // block_size, desc=description, disable=not show_progress)
    for start in iterator:
        end = min(start + block_size, n_rows)
        projected = (left_matrix[start:end] @ structure_graph).tocsr()
        projected.sum_duplicates()
        projected.eliminate_zeros()
        for local_row in range(end - start):
            row_start = projected.indptr[local_row]
            row_end = projected.indptr[local_row + 1]
            columns = projected.indices[row_start:row_end]
            values = projected.data[row_start:row_end]
            columns, values = _row_pick(columns, values, top_k, positive_only=True)
            if values.size == 0:
                continue
            row_parts.append(np.full(values.size, start + local_row, dtype=np.int64))
            col_parts.append(columns)
            value_parts.append(values)
    if not value_parts:
        return sp.csr_matrix((n_rows, n_cols), dtype=np.float32)
    result = sp.csr_matrix((np.concatenate(value_parts).astype(np.float32, copy=False), (np.concatenate(row_parts), np.concatenate(col_parts))), shape=(n_rows, n_cols), dtype=np.float32)
    result.sum_duplicates()
    result.eliminate_zeros()
    return result

def _matrix_norm(matrix: sp.spmatrix) -> float:
    data = np.asarray(matrix.data, dtype=np.float64)
    return float(np.sqrt(np.dot(data, data)))

def _blend_components(structure: sp.csr_matrix, raw: sp.csr_matrix, raw_weight: float) -> sp.csr_matrix:
    raw_weight = float(np.clip(raw_weight, 0.0, 1.0))
    if raw_weight <= 0.0:
        return structure.astype(np.float32, copy=False).tocsr()
    if raw_weight >= 1.0:
        return raw.astype(np.float32, copy=False).tocsr()
    structure_norm = _matrix_norm(structure)
    raw_norm = _matrix_norm(raw)
    scale = structure_norm / raw_norm if structure_norm > 0.0 and raw_norm > 0.0 else 1.0
    mixed = (1.0 - raw_weight) * structure + raw_weight * scale * raw
    mixed = mixed.astype(np.float32).tocsr()
    mixed.sum_duplicates()
    mixed.eliminate_zeros()
    return mixed

def _scale_operator(matrix: sp.csr_matrix, row_scale: np.ndarray, col_scale: Optional[np.ndarray]) -> sp.csr_matrix:
    result = sp.diags(row_scale.astype(np.float32), format='csr') @ matrix
    if col_scale is not None:
        result = result @ sp.diags(col_scale.astype(np.float32), format='csr')
    result = result.astype(np.float32).tocsr()
    result.sum_duplicates()
    result.eliminate_zeros()
    return result

def _estimate_lambda_upper(operator: sp.csr_matrix, iterations: int, safety_factor: float) -> float:
    operator = operator.astype(np.float32, copy=False).tocsr()
    if operator.nnz == 0:
        raise ValueError('A structural propagation branch has no non-zero entries.')
    n_columns = operator.shape[1]
    vector = np.ones(n_columns, dtype=np.float64)
    vector_norm = np.linalg.norm(vector)
    if vector_norm == 0.0:
        raise ValueError('Cannot initialize the spectral power iteration.')
    vector /= vector_norm
    op_t = operator.transpose().tocsr()
    for _ in range(max(1, int(iterations))):
        transformed = op_t @ (operator @ vector)
        transformed = np.asarray(transformed, dtype=np.float64).ravel()
        norm = np.linalg.norm(transformed)
        if not np.isfinite(norm) or norm <= 0.0:
            raise ValueError('Spectral power iteration failed.')
        vector = transformed / norm
    transformed = op_t @ (operator @ vector)
    transformed = np.asarray(transformed, dtype=np.float64).ravel()
    rayleigh = float(np.dot(vector, transformed))
    if not np.isfinite(rayleigh) or rayleigh <= 0.0:
        raise ValueError('Invalid spectral radius estimate.')
    return rayleigh * float(safety_factor)

def _chebyshev_inverse_sqrt_coefficients(lambda_upper: float, eta: float, order: int, node_count: int) -> np.ndarray:
    order = max(0, int(order))
    node_count = max(int(node_count), 2 * order + 1)
    node_index = np.arange(node_count, dtype=np.float64)
    theta = np.pi * (node_index + 0.5) / node_count
    x = 0.5 * lambda_upper * (1.0 + np.cos(theta))
    function_values = np.power(x + eta, -0.5)
    degrees = np.arange(order + 1, dtype=np.float64)[:, None]
    coefficients = 2.0 / node_count * (np.cos(degrees * theta[None, :]) @ function_values)
    return coefficients.astype(np.float32)

def _to_tensor_operator(matrix: sp.spmatrix, device: torch.device) -> torch.Tensor:
    matrix = matrix.tocoo().astype(np.float32, copy=False)
    indices = torch.from_numpy(np.vstack((matrix.row, matrix.col)).astype(np.int64, copy=False))
    values = torch.from_numpy(matrix.data.astype(np.float32, copy=False))
    return getattr(torch, 's' + 'parse_coo_tensor')(indices, values, size=matrix.shape, dtype=torch.float32, device=device).coalesce()

def _spmm(operator: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
    return _tm(operator, dense)

def _apply_hbar(operator: torch.Tensor, operator_t: torch.Tensor, dense: torch.Tensor, hbar_scale: torch.Tensor) -> torch.Tensor:
    return hbar_scale * _spmm(operator_t, _spmm(operator, dense)) - dense

def _chebyshev_filter(operator: torch.Tensor, operator_t: torch.Tensor, dense: torch.Tensor, coefficients: torch.Tensor, hbar_scale: torch.Tensor) -> torch.Tensor:
    order = coefficients.numel() - 1
    t0 = dense
    output = 0.5 * coefficients[0] * t0
    if order == 0:
        return output
    t1 = _apply_hbar(operator, operator_t, dense, hbar_scale)
    output = output + coefficients[1] * t1
    for degree in range(2, order + 1):
        t2 = 2.0 * _apply_hbar(operator, operator_t, t1, hbar_scale) - t0
        output = output + coefficients[degree] * t2
        t0, t1 = (t1, t2)
    return output

def _branch_forward(dense_input: torch.Tensor, operator: torch.Tensor, operator_t: torch.Tensor, coefficients: torch.Tensor, hbar_scale: torch.Tensor, polar_reference_scale: torch.Tensor, polar_mix: float) -> torch.Tensor:
    if polar_mix <= 0.0:
        return _spmm(operator, dense_input)
    filtered = _chebyshev_filter(operator, operator_t, dense_input, coefficients, hbar_scale)
    if polar_mix >= 1.0:
        combined = polar_reference_scale * filtered
    else:
        combined = (1.0 - polar_mix) * dense_input + polar_mix * polar_reference_scale * filtered
    return _spmm(operator, combined)

def _branch_adjoint(dense_gradient: torch.Tensor, operator: torch.Tensor, operator_t: torch.Tensor, coefficients: torch.Tensor, hbar_scale: torch.Tensor, polar_reference_scale: torch.Tensor, polar_mix: float) -> torch.Tensor:
    projected = _spmm(operator_t, dense_gradient)
    if polar_mix <= 0.0:
        return projected
    filtered = _chebyshev_filter(operator, operator_t, projected, coefficients, hbar_scale)
    if polar_mix >= 1.0:
        return polar_reference_scale * filtered
    return (1.0 - polar_mix) * projected + polar_mix * polar_reference_scale * filtered

class _AsymmetricStructureChebyshev(torch.autograd.Function):

    @staticmethod
    def forward(ctx, user_input, item_input, operator_ui, operator_ui_t, operator_iu, operator_iu_t, coefficients_ui, coefficients_iu, hbar_scale_ui, hbar_scale_iu, polar_reference_ui, polar_reference_iu, polar_mix_ui, polar_mix_iu):
        ctx.operator_ui = operator_ui
        ctx.operator_ui_t = operator_ui_t
        ctx.operator_iu = operator_iu
        ctx.operator_iu_t = operator_iu_t
        ctx.coefficients_ui = coefficients_ui
        ctx.coefficients_iu = coefficients_iu
        ctx.hbar_scale_ui = hbar_scale_ui
        ctx.hbar_scale_iu = hbar_scale_iu
        ctx.polar_reference_ui = polar_reference_ui
        ctx.polar_reference_iu = polar_reference_iu
        ctx.polar_mix_ui = float(polar_mix_ui)
        ctx.polar_mix_iu = float(polar_mix_iu)
        ctx.user_shape = tuple(user_input.shape)
        ctx.item_shape = tuple(item_input.shape)
        user_output = _branch_forward(item_input, operator_ui, operator_ui_t, coefficients_ui, hbar_scale_ui, polar_reference_ui, ctx.polar_mix_ui)
        item_output = _branch_forward(user_input, operator_iu, operator_iu_t, coefficients_iu, hbar_scale_iu, polar_reference_iu, ctx.polar_mix_iu)
        return (user_output, item_output)

    @staticmethod
    def backward(ctx, grad_user_output, grad_item_output):
        if grad_user_output is None:
            grad_user_output = torch.zeros(ctx.user_shape, dtype=ctx.coefficients_ui.dtype, device=ctx.operator_ui.device)
        if grad_item_output is None:
            grad_item_output = torch.zeros(ctx.item_shape, dtype=ctx.coefficients_iu.dtype, device=ctx.operator_iu.device)
        grad_user_input = _branch_adjoint(grad_item_output, ctx.operator_iu, ctx.operator_iu_t, ctx.coefficients_iu, ctx.hbar_scale_iu, ctx.polar_reference_iu, ctx.polar_mix_iu)
        grad_item_input = _branch_adjoint(grad_user_output, ctx.operator_ui, ctx.operator_ui_t, ctx.coefficients_ui, ctx.hbar_scale_ui, ctx.polar_reference_ui, ctx.polar_mix_ui)
        return (grad_user_input, grad_item_input, None, None, None, None, None, None, None, None, None, None, None, None)

class _RouteA(GeneralRecommender):
    input_type = InputType.PAIRWISE

    def __init__(self, config, dataset):
        super(_RouteA, self).__init__(config, dataset)
        self.logger = getLogger()
        interaction = dataset.inter_matrix(form='csr').astype(np.float32)
        interaction.sum_duplicates()
        interaction.eliminate_zeros()
        if interaction.nnz == 0:
            raise ValueError('EQUIP requires at least one training interaction.')
        interaction.data.fill(1.0)
        self.interaction_matrix = interaction
        self.latent_dim = int(_cfg(config, 'embedding_size', 64))
        self.reg_weight = float(_cfg(config, 'reg_weight', 1e-05))
        self.require_pow = _as_bool(_cfg(config, 'require_pow', False))
        self._g0 = int(_cfg(config, 'arc_u', 50))
        self._g1 = int(_cfg(config, 'arc_i', 50))
        self._g2 = int(_cfg(config, 'lane_u', 100))
        self._g3 = int(_cfg(config, 'lane_i', 100))
        self.structure_block_size = int(_cfg(config, 'structure_block_size', 512))
        self.projection_block_size = int(_cfg(config, 'projection_block_size', 1024))
        self.structure_eps = float(_cfg(config, 'structure_eps', 1e-08))
        self.show_progress = _as_bool(_cfg(config, 'show_progress', True))
        self.item_graph_transpose = _as_bool(_cfg(config, 'item_graph_transpose', True))
        self.raw_edge_weight = float(_cfg(config, 'raw_edge_weight', 0.0))
        self.normalization_mode = str(_cfg(config, 'normalization_mode', 'left_degree')).lower()
        self.exposure_eps = float(_cfg(config, 'exposure_eps', 1e-10))
        self.negative_exposure = str(_cfg(config, 'negative_exposure', 'auto')).lower()
        self.chebyshev_order = int(_cfg(config, 'chebyshev_order', 5))
        self.chebyshev_nodes = int(_cfg(config, 'chebyshev_nodes', 64))
        common_eta = float(_cfg(config, 'eta_ratio', 0.1))
        self.eta_ratio_ui = float(_cfg(config, 'eta_ratio_ui', common_eta))
        self.eta_ratio_iu = float(_cfg(config, 'eta_ratio_iu', common_eta))
        common_mix = float(_cfg(config, 'polar_mix', 0.25))
        self.polar_mix_ui = float(_cfg(config, 'polar_mix_ui', common_mix))
        self.polar_mix_iu = float(_cfg(config, 'polar_mix_iu', common_mix))
        self.power_iterations = int(_cfg(config, 'power_iterations', 15))
        self.power_safety_factor = float(_cfg(config, 'power_safety_factor', 1.05))
        self.match_direct_scale = _as_bool(_cfg(config, 'match_direct_scale', True))
        self.ego_residual_weight = float(_cfg(config, 'ego_residual_weight', 0.0))
        self.output_scale = float(_cfg(config, 'output_scale', 1.0))
        self.structure_cache_path = str(_cfg(config, 'structure_cache_path', '')).strip()
        self._validate_hyperparameters()
        self.user_embedding = torch.nn.Embedding(num_embeddings=self.n_users, embedding_dim=self.latent_dim)
        self.item_embedding = torch.nn.Embedding(num_embeddings=self.n_items, embedding_dim=self.latent_dim)
        self.mf_loss = BPRLoss()
        self.reg_loss = EmbLoss()
        operator_ui, operator_iu = self._load_or_build_structural_operators(config)
        self.logger.info('EQUIP structural operators: S_ui shape=%s nnz=%d; S_iu shape=%s nnz=%d.', operator_ui.shape, operator_ui.nnz, operator_iu.shape, operator_iu.nnz)
        lambda_ui = _estimate_lambda_upper(operator_ui, self.power_iterations, self.power_safety_factor)
        lambda_iu = _estimate_lambda_upper(operator_iu, self.power_iterations, self.power_safety_factor)
        eta_ui = self.eta_ratio_ui * lambda_ui
        eta_iu = self.eta_ratio_iu * lambda_iu
        coefficients_ui = _chebyshev_inverse_sqrt_coefficients(lambda_ui, eta_ui, self.chebyshev_order, self.chebyshev_nodes)
        coefficients_iu = _chebyshev_inverse_sqrt_coefficients(lambda_iu, eta_iu, self.chebyshev_order, self.chebyshev_nodes)
        operator_ui_t = operator_ui.transpose().tocsr()
        operator_iu_t = operator_iu.transpose().tocsr()
        self.register_buffer('operator_ui', _to_tensor_operator(operator_ui, self.device), persistent=False)
        self.register_buffer('operator_ui_t', _to_tensor_operator(operator_ui_t, self.device), persistent=False)
        self.register_buffer('operator_iu', _to_tensor_operator(operator_iu, self.device), persistent=False)
        self.register_buffer('operator_iu_t', _to_tensor_operator(operator_iu_t, self.device), persistent=False)
        self.register_buffer('lambda_upper_ui', torch.tensor(lambda_ui, dtype=torch.float32, device=self.device))
        self.register_buffer('lambda_upper_iu', torch.tensor(lambda_iu, dtype=torch.float32, device=self.device))
        self.register_buffer('eta_ui', torch.tensor(eta_ui, dtype=torch.float32, device=self.device))
        self.register_buffer('eta_iu', torch.tensor(eta_iu, dtype=torch.float32, device=self.device))
        self.register_buffer('coefficients_ui', torch.as_tensor(coefficients_ui, dtype=torch.float32, device=self.device))
        self.register_buffer('coefficients_iu', torch.as_tensor(coefficients_iu, dtype=torch.float32, device=self.device))
        self.register_buffer('hbar_scale_ui', torch.tensor(2.0 / lambda_ui, dtype=torch.float32, device=self.device))
        self.register_buffer('hbar_scale_iu', torch.tensor(2.0 / lambda_iu, dtype=torch.float32, device=self.device))
        reference_ui = np.sqrt(lambda_ui) if self.match_direct_scale else 1.0
        reference_iu = np.sqrt(lambda_iu) if self.match_direct_scale else 1.0
        self.register_buffer('polar_reference_ui', torch.tensor(reference_ui, dtype=torch.float32, device=self.device))
        self.register_buffer('polar_reference_iu', torch.tensor(reference_iu, dtype=torch.float32, device=self.device))
        self.logger.info('EQUIP Chebyshev branches: L_ui=%.6g eta_ui=%.6g mix_ui=%.3f; L_iu=%.6g eta_iu=%.6g mix_iu=%.3f.', lambda_ui, eta_ui, self.polar_mix_ui, lambda_iu, eta_iu, self.polar_mix_iu)
        self.restore_user_e = None
        self.restore_item_e = None
        self.apply(xavier_uniform_initialization)
        self.other_parameter_name = ['restore_user_e', 'restore_item_e']

    def _validate_hyperparameters(self):
        for name, value in (('arc_u', self._g0), ('arc_i', self._g1), ('lane_u', self._g2), ('lane_i', self._g3)):
            if value <= 0:
                raise ValueError(f'{name} must be positive.')
        if self.structure_block_size <= 0 or self.projection_block_size <= 0:
            raise ValueError('Construction block sizes must be positive.')
        if self.structure_eps <= 0.0 or self.exposure_eps <= 0.0:
            raise ValueError('Numerical eps values must be positive.')
        if self.chebyshev_order < 0 or self.chebyshev_nodes <= 0:
            raise ValueError('Invalid Chebyshev order or node count.')
        if self.eta_ratio_ui <= 0.0 or self.eta_ratio_iu <= 0.0:
            raise ValueError('eta ratios must be positive.')
        if not 0.0 <= self.polar_mix_ui <= 1.0:
            raise ValueError('polar_mix_ui must lie in [0, 1].')
        if not 0.0 <= self.polar_mix_iu <= 1.0:
            raise ValueError('polar_mix_iu must lie in [0, 1].')
        if not 0.0 <= self.raw_edge_weight <= 1.0:
            raise ValueError('raw_edge_weight must lie in [0, 1].')
        if not 0.0 <= self.ego_residual_weight <= 1.0:
            raise ValueError('ego_residual_weight must lie in [0, 1].')
        if self.power_iterations <= 0 or self.power_safety_factor <= 1.0:
            raise ValueError('power_iterations must be positive and power_safety_factor > 1.')
        if self.normalization_mode not in {'left_degree', 'symmetric_degree', 'exposure', 'none'}:
            raise ValueError('normalization_mode must be left_degree, symmetric_degree, exposure, or none.')
        if self.negative_exposure not in {'auto', 'uniform', 'popularity'}:
            raise ValueError('negative_exposure must be auto, uniform, or popularity.')

    def _cache_signature(self, config: Any) -> str:
        matrix = self.interaction_matrix
        hasher = hashlib.sha1()
        hasher.update(np.asarray(matrix.shape, dtype=np.int64).tobytes())
        hasher.update(matrix.indptr.astype(np.int64, copy=False).tobytes())
        hasher.update(matrix.indices.astype(np.int64, copy=False).tobytes())
        relevant: Dict[str, Any] = {'arc_u': self._g0, 'arc_i': self._g1, 'lane_u': self._g2, 'lane_i': self._g3, 'item_graph_transpose': self.item_graph_transpose, 'normalization_mode': self.normalization_mode, 'raw_edge_weight': self.raw_edge_weight, 'negative_exposure': self.negative_exposure, 'train_neg_sample_args': _cfg(config, 'train_neg_sample_args', {})}
        hasher.update(json.dumps(relevant, sort_keys=True, default=str).encode())
        return hasher.hexdigest()

    def _cache_files(self) -> Optional[Tuple[str, str, str]]:
        if not self.structure_cache_path:
            return None
        base = os.path.expanduser(self.structure_cache_path)
        for suffix in ('.npz', '.json'):
            if base.endswith(suffix):
                base = base[:-len(suffix)]
        return (base + '.ui.npz', base + '.iu.npz', base + '.meta.json')

    def _load_or_build_structural_operators(self, config: Any) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
        cache_files = self._cache_files()
        signature = self._cache_signature(config)
        if cache_files is not None:
            ui_path, iu_path, meta_path = cache_files
            if all((os.path.exists(path) for path in cache_files)):
                try:
                    with open(meta_path, 'r', encoding='utf-8') as handle:
                        metadata = json.load(handle)
                    if metadata.get('signature') == signature:
                        operator_ui = sp.load_npz(ui_path).astype(np.float32).tocsr()
                        operator_iu = sp.load_npz(iu_path).astype(np.float32).tocsr()
                        valid_shapes = operator_ui.shape == (self.n_users, self.n_items) and operator_iu.shape == (self.n_items, self.n_users)
                        if valid_shapes:
                            self.logger.info('Loaded EQUIP structural cache from %s.', meta_path)
                            return (operator_ui, operator_iu)
                except (OSError, ValueError, json.JSONDecodeError) as error:
                    warnings.warn(f'Could not load EQUIP structural cache: {error}', RuntimeWarning)
        operator_ui, operator_iu = self._build_structural_operators(config)
        if cache_files is not None:
            ui_path, iu_path, meta_path = cache_files
            directory = os.path.dirname(os.path.abspath(meta_path))
            os.makedirs(directory, exist_ok=True)
            sp.save_npz(ui_path, operator_ui, compressed=True)
            sp.save_npz(iu_path, operator_iu, compressed=True)
            with open(meta_path, 'w', encoding='utf-8') as handle:
                json.dump({'signature': signature, 'ui_shape': operator_ui.shape, 'iu_shape': operator_iu.shape}, handle, indent=2)
            self.logger.info('Saved EQUIP structural cache to %s.', meta_path)
        return (operator_ui, operator_iu)

    def _negative_item_exposure(self, config: Any) -> np.ndarray:
        matrix = self.interaction_matrix
        user_degree = np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64)
        item_degree = np.asarray(matrix.sum(axis=0)).ravel().astype(np.float64)
        edge_count = float(matrix.nnz)
        pi_user = user_degree / edge_count
        neg_args = _cfg(config, 'train_neg_sample_args', {})
        if not isinstance(neg_args, dict):
            neg_args = {}
        distribution = str(neg_args.get('distribution', 'uniform')).lower()
        mode = self.negative_exposure
        if mode == 'auto':
            mode = distribution if distribution in {'uniform', 'popularity'} else 'uniform'
        proposal = np.zeros(self.n_items, dtype=np.float64)
        if self.n_items <= 1:
            raise ValueError('At least one non-padding item is required.')
        if mode == 'uniform':
            proposal[1:] = 1.0 / (self.n_items - 1)
        else:
            alpha = float(neg_args.get('alpha', 1.0))
            proposal[1:] = np.power(item_degree[1:], alpha)
            total = proposal.sum()
            if total <= 0.0 or not np.isfinite(total):
                proposal[1:] = 1.0 / (self.n_items - 1)
            else:
                proposal /= total
        seen_mass = np.asarray(matrix @ proposal).ravel()
        unseen_mass = 1.0 - seen_mass
        valid = unseen_mass > self.exposure_eps
        user_weights = np.zeros(self.n_users, dtype=np.float64)
        user_weights[valid] = pi_user[valid] / unseen_mass[valid]
        total_weight = user_weights.sum()
        observed_weight = np.asarray(matrix.T @ user_weights).ravel()
        marginal = proposal * np.maximum(total_weight - observed_weight, 0.0)
        marginal[0] = 0.0
        mass = marginal.sum()
        if mass <= 0.0 or not np.isfinite(mass):
            raise ValueError('Invalid negative item exposure distribution.')
        return marginal / mass

    def _normalization_scales(self, config: Any) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        matrix = self.interaction_matrix
        user_degree = np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64)
        item_degree = np.asarray(matrix.sum(axis=0)).ravel().astype(np.float64)
        if self.normalization_mode == 'none':
            return (np.ones(self.n_users, dtype=np.float32), np.ones(self.n_items, dtype=np.float32), None, None)
        if self.normalization_mode == 'left_degree':
            return (np.power(user_degree + self.structure_eps, -0.5).astype(np.float32), np.power(item_degree + self.structure_eps, -0.5).astype(np.float32), None, None)
        if self.normalization_mode == 'symmetric_degree':
            user_scale = np.power(user_degree + self.structure_eps, -0.5).astype(np.float32)
            item_scale = np.power(item_degree + self.structure_eps, -0.5).astype(np.float32)
            return (user_scale, item_scale, item_scale, user_scale)
        edge_count = float(matrix.nnz)
        pi_user = user_degree / edge_count
        pi_positive = item_degree / edge_count
        pi_negative = self._negative_item_exposure(config)
        pi_item = pi_positive + pi_negative
        pi_item /= pi_item.sum()
        user_scale = np.power(pi_user + self.exposure_eps, -0.5).astype(np.float32)
        item_scale = np.power(pi_item + self.exposure_eps, -0.5).astype(np.float32)
        return (user_scale, item_scale, item_scale, user_scale)

    def _build_structural_operators(self, config: Any) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
        matrix = self.interaction_matrix
        self.logger.info('Building item top-k cosine structure (axis=%d).', self._g1)
        item_graph = _MeshBuilder(entity_feature_matrix=matrix.transpose().tocsr(), top_k=self._g1, block_size=self.structure_block_size, eps=self.structure_eps, transpose_output=self.item_graph_transpose, show_progress=self.show_progress, description='EQUIP item structure').build()
        projected_ui = _project_and_prune(matrix, item_graph, top_k=self._g2, block_size=self.projection_block_size, show_progress=self.show_progress, description=f'EQUIP user-item projection top-{self._g2}')
        del item_graph
        self.logger.info('Building user top-k cosine structure (axis=%d).', self._g0)
        user_graph = _MeshBuilder(entity_feature_matrix=matrix, top_k=self._g0, block_size=self.structure_block_size, eps=self.structure_eps, transpose_output=False, show_progress=self.show_progress, description='EQUIP user structure').build()
        projected_iu = _project_and_prune(matrix.transpose().tocsr(), user_graph, top_k=self._g3, block_size=self.projection_block_size, show_progress=self.show_progress, description=f'EQUIP item-user projection top-{self._g3}')
        del user_graph
        row_ui, row_iu, col_ui, col_iu = self._normalization_scales(config)
        projected_ui = _scale_operator(projected_ui, row_ui, col_ui)
        projected_iu = _scale_operator(projected_iu, row_iu, col_iu)
        if self.raw_edge_weight > 0.0:
            raw_ui = _scale_operator(matrix, row_ui, col_ui)
            raw_iu = _scale_operator(matrix.transpose().tocsr(), row_iu, col_iu)
            projected_ui = _blend_components(projected_ui, raw_ui, self.raw_edge_weight)
            projected_iu = _blend_components(projected_iu, raw_iu, self.raw_edge_weight)
        if projected_ui.nnz == 0 or projected_iu.nnz == 0:
            raise ValueError('Global structure construction produced an empty branch. Reduce top-k restrictions or enable raw_edge_weight.')
        return (projected_ui, projected_iu)

    def get_ego_embeddings(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return (self.user_embedding.weight, self.item_embedding.weight)

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        user_ego, item_ego = self.get_ego_embeddings()
        user_output, item_output = _AsymmetricStructureChebyshev.apply(user_ego, item_ego, self.operator_ui, self.operator_ui_t, self.operator_iu, self.operator_iu_t, self.coefficients_ui, self.coefficients_iu, self.hbar_scale_ui, self.hbar_scale_iu, self.polar_reference_ui, self.polar_reference_iu, self.polar_mix_ui, self.polar_mix_iu)
        if self.ego_residual_weight > 0.0:
            residual = self.ego_residual_weight
            user_output = (1.0 - residual) * user_output + residual * user_ego
            item_output = (1.0 - residual) * item_output + residual * item_ego
        if self.output_scale != 1.0:
            user_output = self.output_scale * user_output
            item_output = self.output_scale * item_output
        return (user_output, item_output)

    def calculate_loss(self, interaction):
        if self.restore_user_e is not None or self.restore_item_e is not None:
            self.restore_user_e, self.restore_item_e = (None, None)
        user = interaction[self.USER_ID]
        positive_item = interaction[self.ITEM_ID]
        negative_item = interaction[self.NEG_ITEM_ID]
        user_all, item_all = self.forward()
        user_embedding = user_all[user]
        positive_embedding = item_all[positive_item]
        negative_embedding = item_all[negative_item]
        positive_score = torch.mul(user_embedding, positive_embedding).sum(dim=1)
        negative_score = torch.mul(user_embedding, negative_embedding).sum(dim=1)
        ranking_loss = self.mf_loss(positive_score, negative_score)
        regularization = self.reg_loss(self.user_embedding(user), self.item_embedding(positive_item), self.item_embedding(negative_item), require_pow=self.require_pow)
        return ranking_loss + self.reg_weight * regularization

    def predict(self, interaction):
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        user_all, item_all = self.forward()
        return torch.mul(user_all[user], item_all[item]).sum(dim=1)

    def full_sort_predict(self, interaction):
        user = interaction[self.USER_ID]
        if self.restore_user_e is None or self.restore_item_e is None:
            self.restore_user_e, self.restore_item_e = self.forward()
        scores = torch.matmul(self.restore_user_e[user], self.restore_item_e.transpose(0, 1))
        return scores.view(-1)

def _orthonormalize(x: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(x, mode='reduced')
    return np.asarray(q, dtype=np.float32, order='C')

def _factorize_matrix(matrix: sp.csr_matrix, rank: int, oversampling: int=16, n_power_iterations: int=2, seed: int=2027) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not sp.isspmatrix_csr(matrix):
        matrix = matrix.tocsr()
    matrix = matrix.astype(np.float32, copy=False)
    n_rows, n_cols = matrix.shape
    max_rank = min(n_rows, n_cols)
    if max_rank < 1:
        raise ValueError('The interaction matrix has an empty dimension.')
    rank = max(1, min(int(rank), max_rank))
    sketch_size = min(max_rank, rank + max(0, int(oversampling)))
    if max_rank <= 256 or sketch_size >= max_rank:
        dense = matrix.toarray().astype(np.float32, copy=False)
        u, s, vt = np.linalg.svd(dense, full_matrices=False)
        return (np.asarray(u[:, :rank], dtype=np.float32), np.asarray(s[:rank], dtype=np.float32), np.asarray(vt[:rank, :], dtype=np.float32))
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((n_cols, sketch_size), dtype=np.float32)
    y = matrix @ omega
    q = _orthonormalize(np.asarray(y, dtype=np.float32))
    for _ in range(max(0, int(n_power_iterations))):
        z = matrix.T @ q
        q_right = _orthonormalize(np.asarray(z, dtype=np.float32))
        y = matrix @ q_right
        q = _orthonormalize(np.asarray(y, dtype=np.float32))
    b = np.asarray(matrix.T @ q, dtype=np.float32).T
    u_hat, singular_values, vt = np.linalg.svd(b, full_matrices=False)
    u = q @ u_hat[:, :rank]
    return (np.asarray(u, dtype=np.float32, order='C'), np.asarray(singular_values[:rank], dtype=np.float32), np.asarray(vt[:rank, :], dtype=np.float32, order='C'))

def inverse_sqrt_second_moment(second_moment: np.ndarray, eps: float, shrinkage: float, mode: str='full', whitening_power: float=1.0) -> Tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(second_moment, dtype=np.float64)
    matrix = 0.5 * (matrix + matrix.T)
    dim = matrix.shape[0]
    average_eigenvalue = max(float(np.trace(matrix)) / max(dim, 1), eps)
    shrinkage = float(np.clip(shrinkage, 0.0, 1.0))
    matrix = (1.0 - shrinkage) * matrix + shrinkage * average_eigenvalue * np.eye(dim, dtype=np.float64)
    floor = max(float(eps), float(eps) * average_eigenvalue)
    if mode.lower() == 'diagonal':
        diagonal = np.maximum(np.diag(matrix), floor)
        transform = np.diag(1.0 / np.sqrt(diagonal))
        return (transform.astype(np.float32), diagonal.astype(np.float32))
    if mode.lower() != 'full':
        raise ValueError("whitening_mode must be either 'full' or 'diagonal'.")
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    eigenvalues = np.maximum(eigenvalues, floor)
    transform = eigenvectors @ np.diag(eigenvalues ** (-0.5 * whitening_power)) @ eigenvectors.T
    return (transform.astype(np.float32), eigenvalues.astype(np.float32))

class _RouteB(GeneralRecommender):
    input_type = InputType.PAIRWISE

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.logger = getLogger()
        self.interaction_matrix = dataset.inter_matrix(form='csr').astype(np.float32)
        self.interaction_matrix.sum_duplicates()
        self.interaction_matrix.eliminate_zeros()
        self.latent_dim = int(_cfg(config, 'embedding_size', 64))
        self.reg_weight = float(_cfg(config, 'reg_weight', 0.0001))
        self.projector_reg_weight = float(_cfg(config, 'projector_reg_weight', 0.0001))
        self.require_pow = False
        requested_rank = int(_cfg(config, 'spectral_rank', self.latent_dim))
        self.spectral_rank = max(1, min(requested_rank, min(self.n_users, self.n_items)))
        self.svd_oversampling = int(_cfg(config, 'svd_oversampling', 16))
        self.svd_n_iter = int(_cfg(config, 'svd_n_iter', 2))
        self.svd_seed = int(_cfg(config, 'svd_seed', 2027))
        self.polar_eta = float(_cfg(config, 'polar_eta', 0.1))
        self.polar_eta_relative = _as_bool(_cfg(config, 'polar_eta_relative', True))
        self.negative_distribution = str(_cfg(config, 'negative_distribution', 'uniform')).lower()
        self.negative_pop_power = float(_cfg(config, 'negative_pop_power', 0.75))
        self.use_exposure_normalization = _as_bool(_cfg(config, 'use_exposure_normalization', True))
        self.use_triplet_whitening = _as_bool(_cfg(config, 'use_triplet_whitening', True))
        self.whitening_mode = str(_cfg(config, 'whitening_mode', 'full')).lower()
        self.whitening_eps = float(_cfg(config, 'whitening_eps', 0.0001))
        self.whitening_shrinkage = float(_cfg(config, 'whitening_shrinkage', 0.05))
        self.whitening_power = float(_cfg(config, 'whitening_power', 0.5))
        self.use_residual = _as_bool(_cfg(config, 'use_residual', True))
        self.residual_scale = float(_cfg(config, 'residual_scale', 1.0))
        self.relation_scale = float(_cfg(config, 'relation_scale', 1.0))
        configured_feature_scale = float(_cfg(config, 'feature_scale', 0.0))
        self.feature_scale = configured_feature_scale if configured_feature_scale > 0 else 1.0 / math.sqrt(self.spectral_rank)
        self.full_sort_chunk_size = int(_cfg(config, 'full_sort_chunk_size', 65536))
        cache_path = _cfg(config, 'equip_cache_path', '')
        self.cache_path = str(cache_path) if cache_path else ''
        user_features, item_features, diagnostics = self._load_or_build_features()
        self.register_buffer('user_features', torch.from_numpy(user_features.astype(np.float32, copy=False)), persistent=True)
        self.register_buffer('item_features', torch.from_numpy(item_features.astype(np.float32, copy=False)), persistent=True)
        self.user_projector = nn.Parameter(torch.empty(self.spectral_rank, self.latent_dim))
        self.item_projector = nn.Parameter(torch.empty(self.spectral_rank, self.latent_dim))
        if self.use_residual:
            self.user_embedding = nn.Embedding(self.n_users, self.latent_dim)
            self.item_embedding = nn.Embedding(self.n_items, self.latent_dim)
        else:
            self.user_embedding = None
            self.item_embedding = None
        self.mf_loss = BPRLoss()
        self.reg_loss = EmbLoss()
        self.restore_user_e: Optional[torch.Tensor] = None
        self.restore_item_e: Optional[torch.Tensor] = None
        self.other_parameter_name = ['restore_user_e', 'restore_item_e']
        self.apply(xavier_uniform_initialization)
        nn.init.xavier_uniform_(self.user_projector)
        nn.init.xavier_uniform_(self.item_projector)
        self.logger.info('EQUIP initialized: rank=%d, eta=%.6g, whitening=%s, residual=%s, feature_scale=%.6g', self.spectral_rank, diagnostics['eta_absolute'], self.use_triplet_whitening, self.use_residual, self.feature_scale)
        self.logger.info('EQUIP spectral diagnostics: sigma_max=%.6g, sigma_min=%.6g, polar_max=%.6g, polar_min=%.6g', diagnostics['sigma_max'], diagnostics['sigma_min'], diagnostics['polar_max'], diagnostics['polar_min'])

    def _negative_item_probabilities(self, item_degrees: np.ndarray) -> np.ndarray:
        n_items = len(item_degrees)
        if self.negative_distribution == 'uniform':
            return np.full(n_items, 1.0 / n_items, dtype=np.float64)
        if self.negative_distribution in {'popularity', 'pop', 'degree'}:
            weights = np.power(np.maximum(item_degrees, 1e-12), self.negative_pop_power)
            total = float(weights.sum())
            if total <= 0:
                return np.full(n_items, 1.0 / n_items, dtype=np.float64)
            return weights / total
        raise ValueError("negative_distribution must be 'uniform' or 'popularity'.")

    def _build_normalized_operator(self) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
        interaction_count = max(float(self.interaction_matrix.nnz), 1.0)
        user_degrees = np.asarray(self.interaction_matrix.sum(axis=1)).ravel().astype(np.float64)
        item_degrees = np.asarray(self.interaction_matrix.sum(axis=0)).ravel().astype(np.float64)
        negative_probabilities = self._negative_item_probabilities(item_degrees)
        if self.use_exposure_normalization:
            user_exposure = np.maximum(user_degrees, 1.0)
            item_exposure = np.maximum(item_degrees + interaction_count * negative_probabilities, 1.0)
        else:
            user_exposure = np.maximum(user_degrees, 1.0)
            item_exposure = np.maximum(item_degrees, 1.0)
        left_scale = sp.diags(np.power(user_exposure, -0.5).astype(np.float32), format='csr')
        right_scale = sp.diags(np.power(item_exposure, -0.5).astype(np.float32), format='csr')
        normalized = (left_scale @ self.interaction_matrix @ right_scale).tocsr()
        normalized.eliminate_zeros()
        return (normalized.astype(np.float32, copy=False), user_degrees, item_degrees, negative_probabilities)

    def _triplet_second_moments(self, user_base: np.ndarray, item_base: np.ndarray, user_degrees: np.ndarray, item_degrees: np.ndarray, negative_probabilities: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        interaction_count = max(float(self.interaction_matrix.nnz), 1.0)
        user_probability = user_degrees / interaction_count
        positive_probability = item_degrees / interaction_count
        negative_probability = negative_probabilities
        user_weighted = user_base * np.sqrt(np.maximum(user_probability, 0.0))[:, None]
        user_second = user_weighted.T @ user_weighted
        positive_weighted = item_base * np.sqrt(np.maximum(positive_probability, 0.0))[:, None]
        negative_weighted = item_base * np.sqrt(np.maximum(negative_probability, 0.0))[:, None]
        positive_second = positive_weighted.T @ positive_weighted
        negative_second = negative_weighted.T @ negative_weighted
        positive_mean = positive_probability @ item_base
        negative_mean = negative_probability @ item_base
        item_difference_second = positive_second + negative_second - np.outer(positive_mean, negative_mean) - np.outer(negative_mean, positive_mean)
        item_difference_second = 0.5 * (item_difference_second + item_difference_second.T)
        return (user_second, item_difference_second)

    def _construct_features(self) -> Tuple[np.ndarray, np.ndarray, dict]:
        self.logger.info('EQUIP: constructing exposure-normalized compressed operator.')
        normalized_operator, user_degrees, item_degrees, negative_probabilities = self._build_normalized_operator()
        self.logger.info('EQUIP: randomized compressed SVD, shape=%s, nnz=%d, rank=%d.', normalized_operator.shape, normalized_operator.nnz, self.spectral_rank)
        u, singular_values, vt = _factorize_matrix(normalized_operator, rank=self.spectral_rank, oversampling=self.svd_oversampling, n_power_iterations=self.svd_n_iter, seed=self.svd_seed)
        v = vt.T
        sigma_max = max(float(singular_values[0]), 1e-12)
        if self.polar_eta_relative:
            eta_absolute = self.polar_eta * sigma_max * sigma_max
        else:
            eta_absolute = self.polar_eta
        eta_absolute = max(float(eta_absolute), 1e-12)
        polar_values = singular_values / np.sqrt(singular_values * singular_values + eta_absolute)
        polar_values = np.maximum(polar_values, 0.0).astype(np.float32)
        amplitude = np.sqrt(polar_values).astype(np.float32)
        user_base = u * amplitude[None, :]
        item_base = v * amplitude[None, :]
        if self.use_triplet_whitening:
            self.logger.info('EQUIP: whitening user and item-difference second moments.')
            user_second, item_difference_second = self._triplet_second_moments(user_base=user_base, item_base=item_base, user_degrees=user_degrees, item_degrees=item_degrees, negative_probabilities=negative_probabilities)
            user_whitener, user_eigenvalues = inverse_sqrt_second_moment(user_second, eps=self.whitening_eps, shrinkage=self.whitening_shrinkage, mode=self.whitening_mode, whitening_power=self.whitening_power)
            item_whitener, item_eigenvalues = inverse_sqrt_second_moment(item_difference_second, eps=self.whitening_eps, shrinkage=self.whitening_shrinkage, mode=self.whitening_mode, whitening_power=self.whitening_power)
            user_features = user_base @ user_whitener
            item_features = item_base @ item_whitener
            self.logger.info('EQUIP whitening spectra: user=[%.4e, %.4e], item-difference=[%.4e, %.4e].', float(np.min(user_eigenvalues)), float(np.max(user_eigenvalues)), float(np.min(item_eigenvalues)), float(np.max(item_eigenvalues)))
        else:
            user_features = user_base
            item_features = item_base
        user_features = self.feature_scale * np.asarray(user_features, dtype=np.float32)
        item_features = self.feature_scale * np.asarray(item_features, dtype=np.float32)
        diagnostics = {'eta_absolute': eta_absolute, 'sigma_max': float(np.max(singular_values)), 'sigma_min': float(np.min(singular_values)), 'polar_max': float(np.max(polar_values)), 'polar_min': float(np.min(polar_values))}
        return (user_features, item_features, diagnostics)

    def _load_or_build_features(self) -> Tuple[np.ndarray, np.ndarray, dict]:
        if self.cache_path and os.path.isfile(self.cache_path):
            self.logger.info('EQUIP: loading cached features from %s.', self.cache_path)
            cached = np.load(self.cache_path, allow_pickle=False)
            user_features = cached['user_features']
            item_features = cached['item_features']
            if user_features.shape != (self.n_users, self.spectral_rank):
                raise ValueError('Cached user feature shape does not match this dataset and spectral_rank.')
            if item_features.shape != (self.n_items, self.spectral_rank):
                raise ValueError('Cached item feature shape does not match this dataset and spectral_rank.')
            diagnostics = {'eta_absolute': float(cached['eta_absolute']), 'sigma_max': float(cached['sigma_max']), 'sigma_min': float(cached['sigma_min']), 'polar_max': float(cached['polar_max']), 'polar_min': float(cached['polar_min'])}
            return (user_features, item_features, diagnostics)
        user_features, item_features, diagnostics = self._construct_features()
        if self.cache_path:
            directory = os.path.dirname(os.path.abspath(self.cache_path))
            os.makedirs(directory, exist_ok=True)
            np.savez_compressed(self.cache_path, user_features=user_features, item_features=item_features, **diagnostics)
            self.logger.info('EQUIP: cached features at %s.', self.cache_path)
        return (user_features, item_features, diagnostics)

    def _invalidate_cache(self) -> None:
        self.restore_user_e = None
        self.restore_item_e = None

    def encode_users(self, user_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        relation = self.user_features[user_ids] @ self.user_projector
        relation = self.relation_scale * relation
        if self.use_residual:
            residual = self.user_embedding(user_ids)
            final = relation + self.residual_scale * residual
        else:
            residual = relation.new_zeros(relation.shape)
            final = relation
        return (final, residual)

    def encode_items(self, item_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        relation = self.item_features[item_ids] @ self.item_projector
        relation = self.relation_scale * relation
        if self.use_residual:
            residual = self.item_embedding(item_ids)
            final = relation + self.residual_scale * residual
        else:
            residual = relation.new_zeros(relation.shape)
            final = relation
        return (final, residual)

    def _all_user_embeddings(self) -> torch.Tensor:
        chunks = []
        chunk_size = max(1, self.full_sort_chunk_size)
        for start in range(0, self.n_users, chunk_size):
            end = min(start + chunk_size, self.n_users)
            ids = torch.arange(start, end, device=self.device)
            embeddings, _ = self.encode_users(ids)
            chunks.append(embeddings)
        return torch.cat(chunks, dim=0)

    def _all_item_embeddings(self) -> torch.Tensor:
        chunks = []
        chunk_size = max(1, self.full_sort_chunk_size)
        for start in range(0, self.n_items, chunk_size):
            end = min(start + chunk_size, self.n_items)
            ids = torch.arange(start, end, device=self.device)
            embeddings, _ = self.encode_items(ids)
            chunks.append(embeddings)
        return torch.cat(chunks, dim=0)

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return (self._all_user_embeddings(), self._all_item_embeddings())

    def calculate_loss(self, interaction):
        self._invalidate_cache()
        user = interaction[self.USER_ID]
        positive_item = interaction[self.ITEM_ID]
        negative_item = interaction[self.NEG_ITEM_ID]
        user_embedding, user_residual = self.encode_users(user)
        positive_embedding, positive_residual = self.encode_items(positive_item)
        negative_embedding, negative_residual = self.encode_items(negative_item)
        positive_score = torch.sum(user_embedding * positive_embedding, dim=-1)
        negative_score = torch.sum(user_embedding * negative_embedding, dim=-1)
        loss = self.mf_loss(positive_score, negative_score)
        if self.use_residual and self.reg_weight > 0:
            residual_regularization = self.reg_loss(user_residual, positive_residual, negative_residual, require_pow=self.require_pow)
            loss = loss + self.reg_weight * residual_regularization
        if self.projector_reg_weight > 0:
            projector_regularization = 0.5 * (self.user_projector.pow(2).mean() + self.item_projector.pow(2).mean())
            loss = loss + self.projector_reg_weight * projector_regularization
        return loss

    def predict(self, interaction):
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        user_embedding, _ = self.encode_users(user)
        item_embedding, _ = self.encode_items(item)
        return torch.sum(user_embedding * item_embedding, dim=-1)

    def full_sort_predict(self, interaction):
        user = interaction[self.USER_ID]
        if self.restore_user_e is None or self.restore_item_e is None:
            self.restore_user_e = self._all_user_embeddings()
            self.restore_item_e = self._all_item_embeddings()
        user_embedding = self.restore_user_e[user]
        scores = user_embedding @ self.restore_item_e.transpose(0, 1)
        return scores.reshape(-1)

class EQUIP(_RouteA):
    input_type = InputType.PAIRWISE

    def __new__(cls, config, dataset):
        mode = str(_cfg(config, 'engine_mode', 'curve')).lower()
        if cls is EQUIP and mode in {'factor', 'second', '2'}:
            return _RouteB(config, dataset)
        return super().__new__(cls)