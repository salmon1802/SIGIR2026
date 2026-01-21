# =========================================================================
# Copyright (C) 2024. The FuxiCTR Library. All rights reserved.
# Copyright (C) 2022. Huawei Technologies Co., Ltd. All rights reserved.
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================


import torch.nn as nn
import numpy as np
import torch
import os, sys
import logging
import time
from fuxictr.pytorch.layers import FeatureEmbeddingDict
from fuxictr.metrics import evaluate_metrics
from fuxictr.pytorch.torch_utils import get_device, get_optimizer, get_loss, get_regularizer
from fuxictr.utils import Monitor, not_in_whitelist
from tqdm import tqdm
from fvcore.nn import FlopCountAnalysis, flop_count_table

class BaseModel(nn.Module):
    def __init__(self,
                 feature_map: object,
                 model_id: object = "BaseModel",
                 task: object = "binary_classification",
                 gpu: object = -1,
                 monitor: object = "AUC",
                 save_best_only: object = True,
                 monitor_mode: object = "max",
                 early_stop_patience: object = 2,
                 eval_steps: object = None,
                 embedding_regularizer: object = None,
                 net_regularizer: object = None,
                 reduce_lr_on_plateau: object = True,
                 **kwargs: object) -> object:
        super(BaseModel, self).__init__()
        self.device = get_device(gpu)
        self._monitor = Monitor(kv=monitor)
        self._monitor_mode = monitor_mode
        self._early_stop_patience = early_stop_patience
        self._eval_steps = eval_steps  # None default, that is evaluating every epoch
        self._save_best_only = save_best_only
        self._embedding_regularizer = embedding_regularizer
        self._net_regularizer = net_regularizer
        self._reduce_lr_on_plateau = reduce_lr_on_plateau
        self._verbose = kwargs["verbose"]
        self.feature_map = feature_map
        self.output_activation = self.get_output_activation(task)
        self.model_id = model_id
        self.model_dir = os.path.join(kwargs["model_root"], feature_map.dataset_id)
        self.checkpoint = os.path.abspath(os.path.join(self.model_dir, self.model_id + ".model"))
        self.validation_metrics = kwargs["metrics"]

    def _split_embedding_and_network_params(self):
        """将模型参数按是否来自 FeatureEmbeddingDict 分成两组。
        返回: (emb_params: list[Parameter], net_params: list[Parameter])
        """
        from fuxictr.pytorch.layers import FeatureEmbeddingDict
        emb_param_names = set()
        emb_params = []
        net_params = []

        # 收集嵌入参数（以 FeatureEmbeddingDict 的参数为准）
        for m_name, module in self.named_modules():
            if type(module) == FeatureEmbeddingDict:
                for p_name, param in module.named_parameters():
                    if param.requires_grad:
                        emb_params.append(param)
                        emb_param_names.add(".".join([m_name, p_name]))

        # 收集非嵌入（网络层）参数
        for name, param in self.named_parameters():
            if param.requires_grad and name not in emb_param_names:
                net_params.append(param)

        # 兜底：若未找到嵌入参数，则将全部参数视为网络参数
        if len(emb_params) == 0 and len(net_params) == 0:
            for _, param in self.named_parameters():
                if param.requires_grad:
                    net_params.append(param)

        return emb_params, net_params

    def compile(self, loss, lr):
        # 支持 lr 为标量或 dict 分别指定
        if isinstance(lr, dict):
            lr_embed = lr.get("embed", lr.get("emb", lr.get("embedding", 1e-3)))
            lr_net = lr.get("net", lr.get("network", lr.get("dense", 1e-3)))
        else:
            lr_embed = lr_net = lr

        # 按模块类型拆分参数
        emb_params, net_params = self._split_embedding_and_network_params()

        # 为两类参数分别构建优化器
        self.emb_optimizer = get_optimizer("Adagrad", emb_params, lr_embed) if len(emb_params) > 0 else None
        self.net_optimizer = get_optimizer("RMSprop", net_params, lr_net) if len(net_params) > 0 else None


        # 构建损失
        self.loss_fn = get_loss(loss)

    def regularization_loss(self):
        reg_term = 0
        if self._embedding_regularizer or self._net_regularizer:
            emb_reg = get_regularizer(self._embedding_regularizer)
            net_reg = get_regularizer(self._net_regularizer)
            emb_params = set()
            for m_name, module in self.named_modules():
                if type(module) == FeatureEmbeddingDict:
                    for p_name, param in module.named_parameters():
                        if param.requires_grad:
                            emb_params.add(".".join([m_name, p_name]))
                            for emb_p, emb_lambda in emb_reg:
                                reg_term += (emb_lambda / emb_p) * torch.norm(param, emb_p) ** emb_p
            for name, param in self.named_parameters():
                if param.requires_grad:
                    if name not in emb_params:
                        for net_p, net_lambda in net_reg:
                            reg_term += (net_lambda / net_p) * torch.norm(param, net_p) ** net_p
        return reg_term

    def latency(self, data_generator):
        import time
        self.eval()  # 设置为评估模式
        total_inference_time = 0.0  # 总推理时间（秒）
        total_samples = 0  # 总样本数
        with torch.no_grad():
            # 如果需要显示进度条
            if self._verbose > 0:
                data_generator = tqdm(data_generator, disable=False, file=sys.stdout)
            # 遍历数据生成器
            for batch_idx, batch_data in enumerate(data_generator):
                # 获取当前批次的样本数量
                batch_size = len(batch_data)  # 假设输入数据在 "input" 键中
                start_time = time.time()
                return_dict = self.forward(batch_data)
                end_time = time.time()
                inference_time = end_time - start_time  # 当前批次推理时间（秒）
                total_inference_time += inference_time
                total_samples += batch_size
            avg_inference_time_per_sample = (total_inference_time / total_samples) * 1000 if total_samples > 0 else 0.0
            logging.info(f"Average inference time per sample (CPU): {avg_inference_time_per_sample:.4f} ms")
        return avg_inference_time_per_sample

    def reset_parameters(self):
        def default_reset_params(m):
            # initialize nn.Linear/nn.Conv1d layers by default
            if type(m) in [nn.Linear, nn.Conv1d]:
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    m.bias.data.fill_(0)

        def custom_reset_params(m):
            # initialize layers with customized init_weights()
            if hasattr(m, 'init_weights'):
                m.init_weights()

        self.apply(default_reset_params)
        self.apply(custom_reset_params)

    def get_inputs(self, inputs, feature_source=None):
        X_dict = dict()
        for feature in inputs.keys():
            if feature in self.feature_map.labels:
                continue
            spec = self.feature_map.features[feature]
            if spec["type"] == "meta":
                continue
            if feature_source and not_in_whitelist(spec["source"], feature_source):
                continue
            X_dict[feature] = inputs[feature].to(self.device)
        return X_dict

    def get_labels(self, inputs):
        """ Please override get_labels() when using multiple labels!
        """
        labels = self.feature_map.labels
        y = inputs[labels[0]].to(self.device)
        return y.float().view(-1, 1)

    def get_group_id(self, inputs):
        return inputs[self.feature_map.group_id]

    def model_to_device(self):
        self.to(device=self.device)

    def lr_decay(self, factor=0.1, min_lr=1e-6):
        reduced_lrs = []

        # 嵌入优化器
        if hasattr(self, "emb_optimizer") and self.emb_optimizer is not None:
            for param_group in self.emb_optimizer.param_groups:
                reduced_lr = max(param_group["lr"] * factor, min_lr)
                param_group["lr"] = reduced_lr
                reduced_lrs.append(reduced_lr)

        # 网络优化器
        if hasattr(self, "net_optimizer") and self.net_optimizer is not None:
            for param_group in self.net_optimizer.param_groups:
                reduced_lr = max(param_group["lr"] * factor, min_lr)
                param_group["lr"] = reduced_lr
                reduced_lrs.append(reduced_lr)

        # 向后兼容：若仍存在旧的单一优化器
        if not reduced_lrs and hasattr(self, "optimizer") and self.optimizer is not None:
            for param_group in self.optimizer.param_groups:
                reduced_lr = max(param_group["lr"] * factor, min_lr)
                param_group["lr"] = reduced_lr
                reduced_lrs.append(reduced_lr)

        return min(reduced_lrs) if reduced_lrs else None

    def fit(self, data_generator, epochs=1, validation_data=None,
            max_gradient_norm=10., **kwargs):
        self.valid_gen = validation_data
        self._max_gradient_norm = max_gradient_norm
        self._best_metric = np.inf if self._monitor_mode == "min" else -np.inf
        self._stopping_steps = 0
        self._steps_per_epoch = len(data_generator)
        self._stop_training = False
        self._total_steps = 0
        self._batch_index = 0
        self._epoch_index = 0
        if self._eval_steps is None:
            self._eval_steps = self._steps_per_epoch

        logging.info("Start training: {} batches/epoch".format(self._steps_per_epoch))
        logging.info("************ Epoch=1 start ************")
        for epoch in range(epochs):
            self._epoch_index = epoch
            self.train_epoch(data_generator)
            if self._stop_training:
                break
            else:
                logging.info("************ Epoch={} end ************".format(self._epoch_index + 1))
        logging.info("Training finished.")
        logging.info("Load best model: {}".format(self.checkpoint))
        self.load_weights(self.checkpoint)

    def checkpoint_and_earlystop(self, logs, min_delta=1e-6):
        monitor_value = self._monitor.get_value(logs)
        if (self._monitor_mode == "min" and monitor_value > self._best_metric - min_delta) or \
                (self._monitor_mode == "max" and monitor_value < self._best_metric + min_delta):
            self._stopping_steps += 1
            logging.info("Monitor({})={:.6f} STOP!".format(self._monitor_mode, monitor_value))
            if self._reduce_lr_on_plateau:
                current_lr = self.lr_decay()
                logging.info("Reduce learning rate on plateau: {:.6f}".format(current_lr))
        else:
            self._stopping_steps = 0
            self._best_metric = monitor_value
            if self._save_best_only:
                logging.info("Save best model: monitor({})={:.6f}" \
                             .format(self._monitor_mode, monitor_value))
                self.save_weights(self.checkpoint)
        if self._stopping_steps >= self._early_stop_patience:
            self._stop_training = True
            logging.info("********* Epoch={} early stop *********".format(self._epoch_index + 1))
        if not self._save_best_only:
            self.save_weights(self.checkpoint)

    def eval_step(self):
        logging.info('Evaluation @epoch {} - batch {}: '.format(self._epoch_index + 1, self._batch_index + 1))
        val_logs = self.evaluate(self.valid_gen, metrics=self._monitor.get_metrics())
        self.checkpoint_and_earlystop(val_logs)
        self.train()

    def add_loss(self, inputs):
        return_dict = self.forward(inputs)
        y_true = self.get_labels(inputs)
        loss = self.loss_fn(return_dict["y_pred"], y_true, reduction='mean')
        return loss

    def train_step(self, batch_data):
        if getattr(self, "emb_optimizer", None) is not None:
            self.emb_optimizer.zero_grad(set_to_none=True)
        if getattr(self, "net_optimizer", None) is not None:
            self.net_optimizer.zero_grad(set_to_none=True)

        loss = self.add_loss(batch_data) + self.regularization_loss()
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self._max_gradient_norm)

        if getattr(self, "emb_optimizer", None) is not None:
            self.emb_optimizer.step()
        if getattr(self, "net_optimizer", None) is not None:
            self.net_optimizer.step()
        if getattr(self, "emb_optimizer", None) is None and getattr(self, "net_optimizer", None) is None:
            # 兜底：若未创建双优化器，尝试使用旧单优化器
            assert hasattr(self, "optimizer") and self.optimizer is not None, \
                "No optimizer(s) found. Please call compile() before training."
            self.optimizer.zero_grad()
            self.optimizer.step()

        return loss

    def train_epoch(self, data_generator):
        self._batch_index = 0
        train_loss = 0
        self.train()
        if self._verbose == 0:
            batch_iterator = data_generator
        else:
            batch_iterator = tqdm(data_generator, disable=False, file=sys.stdout)
        for batch_index, batch_data in enumerate(batch_iterator):
            self._batch_index = batch_index
            self._total_steps += 1
            loss = self.train_step(batch_data)
            train_loss += loss.item()
            if self._total_steps % self._eval_steps == 0:
                logging.info("Train loss: {:.6f}".format(train_loss / self._eval_steps))
                train_loss = 0
                self.eval_step()
            if self._stop_training:
                break

    def evaluate(self, data_generator, metrics=None):
        self.eval()  # set to evaluation mode
        with torch.no_grad():
            y_pred = []
            y_true = []
            group_id = []
            if self._verbose > 0:
                data_generator = tqdm(data_generator, disable=False, file=sys.stdout)

            # 性能统计变量
            total_forward_time = 0.0
            total_samples = 0
            measured_flops = None
            profiler_used = None
            first_batch = True
            first_batch_size = None

            for batch_data in data_generator:
                # 首个 batch 额外测一次 FLOPs（有少量额外开销）
                if first_batch:
                    try:
                        measured_flops, _, profiler_used = self._measure_flops_once(batch_data)
                    except Exception:
                        measured_flops, profiler_used = None, None

                # 计时的前向（用于吞吐量）
                return_dict, fwd_time = self._time_forward(batch_data)
                total_forward_time += fwd_time

                # 统计样本数
                if isinstance(return_dict["y_pred"], torch.Tensor):
                    bs = return_dict["y_pred"].shape[0]
                else:
                    bs = len(return_dict["y_pred"])
                total_samples += bs
                if first_batch:
                    first_batch_size = bs
                    first_batch = False

                # 收集预测与标签
                y_pred.extend(return_dict["y_pred"].data.cpu().numpy().reshape(-1))
                y_true.extend(self.get_labels(batch_data).data.cpu().numpy().reshape(-1))
                if self.feature_map.group_id is not None:
                    group_id.extend(self.get_group_id(batch_data).numpy().reshape(-1))

            y_pred = np.array(y_pred, np.float64)
            y_true = np.array(y_true, np.float64)
            group_id = np.array(group_id) if len(group_id) > 0 else None
            if metrics is not None:
                val_logs = self.evaluate_metrics(y_true, y_pred, metrics, group_id)
            else:
                val_logs = self.evaluate_metrics(y_true, y_pred, self.validation_metrics, group_id)
            logging.info('[Metrics] ' + ' - '.join('{}: {:.6f}'.format(k, v) for k, v in val_logs.items()))

            # 输出 FLOPs/Batch 与吞吐量
            if measured_flops is not None:
                pretty_flops = self._format_flops(measured_flops)
                if profiler_used is None:
                    logging.info(f"[Perf] FLOPs/Batch: {pretty_flops} (batch_size={first_batch_size})")
                else:
                    logging.info(
                        f"[Perf] FLOPs/Batch: {pretty_flops} (batch_size={first_batch_size}, via {profiler_used})")
            else:
                logging.info(f"[Perf] FLOPs/Batch: N/A (未能自动获取)")

            if total_forward_time > 0:
                throughput = total_samples / total_forward_time
                logging.info(f"[Perf] Throughput: {throughput:.2f} samples/s on device={self.device}")
            else:
                logging.info(f"[Perf] Throughput: N/A")

            return val_logs

    def predict(self, data_generator):
        self.eval()  # set to evaluation mode
        with torch.no_grad():
            y_pred = []
            if self._verbose > 0:
                data_generator = tqdm(data_generator, disable=False, file=sys.stdout)

            # 预测阶段同样统计吞吐量与首个 batch FLOPs
            total_forward_time = 0.0
            total_samples = 0
            measured_flops = None
            profiler_used = None
            first_batch = True
            first_batch_size = None

            for batch_data in data_generator:
                if first_batch:
                    try:
                        measured_flops, _, profiler_used = self._measure_flops_once(batch_data)
                    except Exception:
                        measured_flops, profiler_used = None, None

                return_dict, fwd_time = self._time_forward(batch_data)
                total_forward_time += fwd_time

                if isinstance(return_dict["y_pred"], torch.Tensor):
                    bs = return_dict["y_pred"].shape[0]
                else:
                    bs = len(return_dict["y_pred"])
                total_samples += bs
                if first_batch:
                    first_batch_size = bs
                    first_batch = False

                y_pred.extend(return_dict["y_pred"].data.cpu().numpy().reshape(-1))
            y_pred = np.array(y_pred, np.float64)

            # 输出性能信息
            if measured_flops is not None:
                pretty_flops = self._format_flops(measured_flops)
                if profiler_used is None:
                    logging.info(f"[Perf] FLOPs/Batch: {pretty_flops} (batch_size={first_batch_size})")
                else:
                    logging.info(
                        f"[Perf] FLOPs/Batch: {pretty_flops} (batch_size={first_batch_size}, via {profiler_used})")
            else:
                logging.info(f"[Perf] FLOPs/Batch: N/A (未能自动获取)")
            if total_forward_time > 0:
                throughput = total_samples / total_forward_time
                logging.info(f"[Perf] Throughput: {throughput:.2f} samples/s on device={self.device}")
            else:
                logging.info(f"[Perf] Throughput: N/A")

            return y_pred

    def evaluate_metrics(self, y_true, y_pred, metrics, group_id=None):
        return evaluate_metrics(y_true, y_pred, metrics, group_id)

    def save_weights(self, checkpoint):
        torch.save(self.state_dict(), checkpoint)

    def load_weights(self, checkpoint):
        self.to(self.device)
        state_dict = torch.load(checkpoint, map_location="cpu")
        self.load_state_dict(state_dict)

    def get_output_activation(self, task):
        if task == "binary_classification":
            return nn.Sigmoid()
        elif task == "regression":
            return nn.Identity()
        else:
            raise NotImplementedError("task={} is not supported.".format(task))

    def count_parameters(self, count_embedding=True):
        total_params = 0
        embedding_params = 0

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            n = param.numel()
            total_params += n
            lname = name.lower()
            if ("embedding" in lname) or ("embed" in lname):
                embedding_params += n
        network_params = total_params - embedding_params
        logging.info(f"Total number of parameters: {total_params}.")
        logging.info(f"Total number of network parameters: {network_params}.")
        logging.info(f"Total number of embedding parameters: {embedding_params}.")

    # ===========================
    # 新增：FLOPs 与吞吐量辅助函数
    # ===========================
    def _time_forward(self, batch_data):
        """仅计时前向推理时间（秒），自动处理 CUDA 同步。"""
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        return_dict = self.forward(batch_data)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        return return_dict, elapsed

    def _measure_flops_once(self, batch_data):
        """测量单个 batch 的 forward FLOPs。
        优先使用 fvcore.FlopCountAnalysis（对 einsum 友好），
        若失败再回退到 torch.profiler(with_flops=True)。
        返回: (flops:int|None, return_dict|None, profiler_used:str|None)
        注意：torch.profiler 路径会返回 forward 的输出；fvcore 路径不返回（为节省一次额外 forward）。
        """
        flops = None
        return_dict = None
        profiler_used = None

        # 1) 优先：fvcore（覆盖 aten::einsum）
        try:
            if 'FlopCountAnalysis' in globals() and FlopCountAnalysis is not None:
                class _FvcoreWrapper(nn.Module):
                    def __init__(self, model):
                        super().__init__()
                        self.model = model
                    def forward(self, batch):
                        out = self.model.forward(batch)
                        # 仅返回张量，避免 dict
                        return out["y_pred"]

                wrapper = _FvcoreWrapper(self).eval()
                with torch.no_grad():
                    analysis = FlopCountAnalysis(wrapper, (batch_data,))
                    flops = int(analysis.total())
                if flops > 0:
                    profiler_used = "fvcore"
                    return flops, return_dict, profiler_used
        except Exception:
            pass

        # 2) 回退：torch.profiler（注意要 record_shapes=True）
        try:
            from torch.profiler import profile, ProfilerActivity
            activities = [ProfilerActivity.CPU]
            if self.device.type == "cuda":
                activities.append(ProfilerActivity.CUDA)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            with profile(
                activities=activities,
                with_flops=True,
                record_shapes=True,   # 关键：开启形状记录，避免 flops 为 0
                profile_memory=False,
                with_stack=False
            ) as prof:
                with torch.no_grad():
                    return_dict = self.forward(batch_data)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            total_flops = 0
            for evt in prof.key_averages():
                if hasattr(evt, "flops") and evt.flops is not None:
                    total_flops += evt.flops
            if total_flops and total_flops > 0:
                flops = int(total_flops)
                profiler_used = "torch.profiler"
                return flops, return_dict, profiler_used
        except Exception:
            pass

        return flops, return_dict, profiler_used

    def _format_flops(self, flops):
        """将 FLOPs 数值美化为 k/M/G/T 单位字符串。"""
        if flops is None or flops <= 0:
            return "N/A"
        units = [("TFLOPs", 1e12), ("GFLOPs", 1e9), ("MFLOPs", 1e6), ("kFLOPs", 1e3), ("FLOPs", 1)]
        for name, factor in units:
            if flops >= factor:
                return f"{flops / factor:.2f} {name}"
        return f"{flops:.0f} FLOPs"