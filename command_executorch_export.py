import torch
import torchaudio
from pathlib import Path
import importlib.util
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    XNNPACKQuantizer,
    get_symmetric_quantization_config,
)
from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
    XnnpackPartitioner,
)
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from torchao.quantization.pt2e import move_exported_model_to_eval

from command_cnn import CNNNetwork
from command_dataset import CommandVoiceDataset
from command_train import ANNOTATIONS_FILE, AUDIO_DIR, SAMPLE_RATE, NUM_SAMPLES


CHECKPOINT_PATH = "cnn.pth"
OUTPUT_PATH = "cnn1.pte"
EXAMPLE_INPUT_SHAPE = (1, 1, 64, 32)
CALIBRATION_SAMPLES = 100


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

    quantizer = XNNPACKQuantizer()
    quantizer.set_global(
        get_symmetric_quantization_config(
            is_per_channel=True,
            is_qat=False,
            is_dynamic=False,
        )
    )

    exported_program = torch.export.export(cnn, (example_input,), strict=False)
    prepared_model = prepare_pt2e(exported_program.module(), quantizer)

    mel_spectrogram = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=1024,
        hop_length=512,
        n_mels=64,
    )
    calibration_dataset = CommandVoiceDataset(
        ANNOTATIONS_FILE,
        AUDIO_DIR,
        mel_spectrogram,
        SAMPLE_RATE,
        NUM_SAMPLES,
        "cpu",
    )
    calibration_count = min(CALIBRATION_SAMPLES, len(calibration_dataset))
    if calibration_count == 0:
        raise ValueError("No calibration samples are available")

    # prepared_model.eval()
    move_exported_model_to_eval(prepared_model)
    with torch.no_grad():
        for index in range(calibration_count):
            calibration_input, _ = calibration_dataset[index]
            prepared_model(calibration_input.unsqueeze(0))

    quantized_model = convert_pt2e(prepared_model)
    # quantized_model.eval()
    move_exported_model_to_eval(quantized_model)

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
                "INT8 quantization verification failed: no quantize operators "
                "were found in the exported graph"
            )
        print(
            f"Verified INT8 quantized export: "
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