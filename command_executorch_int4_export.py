import torch
from pathlib import Path
import importlib.util
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
    XnnpackPartitioner,
)
from torchao.quantization import (
    Int8DynamicActivationIntxWeightConfig,
    quantize_,
)
from torchao.quantization.granularity import PerGroup

from command_cnn import CNNNetwork


CHECKPOINT_PATH = "cnn.pth"
OUTPUT_PATH = "cnn_int4.pte"
EXAMPLE_INPUT_SHAPE = (1, 1, 64, 32)
# XNNPACK only supports 4-bit weights for linear layers; group size must divide
# the linear layer's in_features (128*5*3 = 1920).
INT4_GROUP_SIZE = 32


def export_cnn(
    checkpoint_path: str = CHECKPOINT_PATH,
    output_path: str = OUTPUT_PATH,
) -> None:
    executorch_spec = importlib.util.find_spec("executorch")
    if executorch_spec is None or not executorch_spec.submodule_search_locations:
        raise RuntimeError("ExecuTorch package location could not be found")
    executorch_package_dir = Path(next(iter(executorch_spec.submodule_search_locations)))
    quantized_ops_library = (
        executorch_package_dir
        / "kernels"
        / "quantized"
        / "libquantized_ops_aot_lib.dylib"
    )
    if not quantized_ops_library.is_file():
        raise FileNotFoundError(
            f"ExecuTorch quantized AOT operators not found: {quantized_ops_library}"
        )
    torch.ops.load_library(str(quantized_ops_library))

    cnn = CNNNetwork()
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    cnn.load_state_dict(state_dict)
    cnn.eval()

    # Original floating-point export:
    # exported_program = torch.export.export(cnn, (example_input,), strict=False)
    # edge_program = to_edge(exported_program)
    # executorch_program = edge_program.to_executorch()

    # command_inference.py adds a batch dimension to each 64x32 Mel spectrogram.
    example_input = torch.randn(EXAMPLE_INPUT_SHAPE)

    # INT4 weights (per-group) with dynamic INT8 activations (8da4w) on the
    # linear layer. Conv layers are not supported for 4-bit weights by XNNPACK
    # and stay in floating point.
    quantize_(
        cnn,
        Int8DynamicActivationIntxWeightConfig(
            weight_dtype=torch.int4,
            weight_granularity=PerGroup(INT4_GROUP_SIZE),
        ),
        filter_fn=lambda module, _: isinstance(module, torch.nn.Linear),
    )
    quantized_model = cnn

    with torch.no_grad():
        quantized_exported_program = torch.export.export(
            quantized_model,
            (example_input,),
            strict=False,
        )
        quantization_node_count = sum(
            1
            for node in quantized_exported_program.graph_module.graph.nodes
            if node.op == "call_function"
            and "quantize" in str(node.target)
        )
        if quantization_node_count == 0:
            raise RuntimeError(
                "INT4 quantization verification failed: no quantize operators "
                "were found in the exported graph"
            )
        print(
            f"Verified INT4 quantized export: "
            f"{quantization_node_count} quantization operators"
        )
        executorch_program = to_edge_transform_and_lower(
            quantized_exported_program,
            partitioner=[XnnpackPartitioner()],
        ).to_executorch()

    executorch_program.save(output_path)
    print(f"Exported CNN to ExecuTorch model at {output_path}")


if __name__ == "__main__":
    export_cnn()