# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
from .base import BaseEngine, EngineRegistry
from .fsdp import FSDPEngine, FSDPEngineWithLMHead

__all__ = [
    "BaseEngine",
    "EngineRegistry",
    "FSDPEngine",
    "FSDPEngineWithLMHead",
]

try:
    from .torchtitan import TorchTitanEngine, TorchTitanEngineWithLMHead

    __all__ += ["TorchTitanEngine", "TorchTitanEngineWithLMHead"]
except ImportError:
    TorchTitanEngine = None
    TorchTitanEngineWithLMHead = None

try:
    from .veomni import VeOmniEngine, VeOmniEngineWithLMHead

    __all__ += ["VeOmniEngine", "VeOmniEngineWithLMHead"]
except ImportError:
    VeOmniEngine = None
    VeOmniEngineWithLMHead = None

# Mindspeed must be imported before Megatron to ensure the related monkey patches take effect as expected.
#
# transformer_engine (a transitive dependency of both) probes torch.cuda.is_available() and
# get_device_compute_capability() at module level.  That call initialises the CUDA runtime in
# the importing process.  Ray later writes CUDA_VISIBLE_DEVICES into already-running worker
# processes to assign GPU resources, which corrupts an already-initialised CUDA context and
# causes cudaErrorUnknown on every subsequent call.
#
# Workaround: hide all GPUs during these imports by setting CUDA_VISIBLE_DEVICES="" so that
# torch.cuda.is_available() returns False and the probe short-circuits before any runtime init.
import os as _os

_saved_cvd = _os.environ.get("CUDA_VISIBLE_DEVICES")
_os.environ["CUDA_VISIBLE_DEVICES"] = ""
try:
    from .mindspeed import MindspeedEngineWithLMHead

    __all__ += ["MindspeedEngineWithLMHead"]
except Exception:
    MindspeedEngineWithLMHead = None
finally:
    if _saved_cvd is None:
        _os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        _os.environ["CUDA_VISIBLE_DEVICES"] = _saved_cvd

_saved_cvd = _os.environ.get("CUDA_VISIBLE_DEVICES")
_os.environ["CUDA_VISIBLE_DEVICES"] = ""
try:
    from .megatron import MegatronEngine, MegatronEngineWithLMHead

    __all__ += ["MegatronEngine", "MegatronEngineWithLMHead"]
except Exception:
    MegatronEngine = None
    MegatronEngineWithLMHead = None
finally:
    if _saved_cvd is None:
        _os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        _os.environ["CUDA_VISIBLE_DEVICES"] = _saved_cvd

del _os, _saved_cvd
