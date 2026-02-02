import cv2
import time
import pickle
import numpy as np

from pathlib import Path
from constants import ModelConstants
from parse_model_outputs import Parser
from runners.ort_helpers import make_onnx_cpu_runner

import matplotlib
matplotlib.use('tkagg')
import matplotlib.pyplot as plt

SEND_RAW_PRED = 1
MODEL_PATH = Path(__file__).parent / 'models/supercombo.onnx'
METADATA_PATH = Path(__file__).parent / 'models/supercombo_metadata.pkl'

def slice_outputs(output_slices, model_outputs: np.ndarray) -> dict[str, np.ndarray]:
    parsed_model_outputs = {k: model_outputs[np.newaxis, v] for k,v in output_slices.items()}
    if SEND_RAW_PRED:
        parsed_model_outputs['raw_pred'] = model_outputs.copy()
    return parsed_model_outputs

def rgb2yuv(image):
    h, w = image.shape[:2]

    yuv = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)

    y, u, v = yuv[:,:,0], yuv[:,:,1], yuv[:,:,2]

    y0 = y[0::2,0::2].astype(np.float32) / 255.0
    y1 = y[1::2,0::2].astype(np.float32) / 255.0
    y2 = y[0::2,1::2].astype(np.float32) / 255.0
    y3 = y[1::2,1::2].astype(np.float32) / 255.0
    u = cv2.resize(u, (256, 128)).astype(np.float32) / 255.0
    v = cv2.resize(v, (256, 128)).astype(np.float32) / 255.0

    return np.array([y0, y1, y2, y3, u, v])

def main():
    # preprocess input imag
    src = np.array([[300,600],[420,500],[780,500], [900, 600]], np.float32)
    dst = np.array([[300,600],[300,500],[900,500], [900, 600]], np.float32)
    H = cv2.getPerspectiveTransform(src, dst)

    pre = cv2.imread('data/frames/frame_0378.jpg')
    cur = cv2.imread('data/frames/frame_0379.jpg')

    # pre_image = cv2.warpPerspective(pre, H, (1164, 874))
    pre_image = cv2.resize(pre, (512,256))

    # cur_image = cv2.warpPerspective(cur, H, (1164, 874))
    cur_image = cv2.resize(cur, (512,256))
    
    pre_tensor = rgb2yuv(pre_image)
    cur_tensor = rgb2yuv(cur_image)

    input_img = np.concatenate([pre_tensor, cur_tensor], axis=0)
    print(input_img.shape)

    numpy_inputs = {
        'input_imgs': np.expand_dims(input_img, axis=0),
        'big_input_imgs': np.expand_dims(input_img, axis=0),
        'desire': np.zeros((1, (ModelConstants.FULL_HISTORY_BUFFER_LEN+1), ModelConstants.DESIRE_LEN), dtype=np.float32),
        'traffic_convention': np.zeros((1, ModelConstants.TRAFFIC_CONVENTION_LEN), dtype=np.float32),
        'lateral_control_params': np.zeros((1, ModelConstants.LATERAL_CONTROL_PARAMS_LEN), dtype=np.float32),
        'prev_desired_curv': np.zeros((1, (ModelConstants.FULL_HISTORY_BUFFER_LEN+1), ModelConstants.PREV_DESIRED_CURV_LEN), dtype=np.float32),
        'features_buffer': np.zeros((1, ModelConstants.FULL_HISTORY_BUFFER_LEN,  ModelConstants.FEATURE_LEN), dtype=np.float32),
    }
    
    # model
    with open(METADATA_PATH, 'rb') as f:
        model_metadata = pickle.load(f)
    input_shapes =  model_metadata['input_shapes']
    output_slices = model_metadata['output_slices']
    net_output_size = model_metadata['output_shapes']['outputs'][1]
    output = np.zeros(net_output_size, dtype=np.float32)

    onnx_cpu_runner = make_onnx_cpu_runner(MODEL_PATH)
    mt1 = time.perf_counter()
    output = onnx_cpu_runner.run(None, numpy_inputs)[0].flatten()
    mt2 = time.perf_counter()
    model_execution_time = mt2 - mt1
    print(f"model execution time: {model_execution_time}")

    parser = Parser()
    output = parser.parse_outputs(slice_outputs(output_slices, output))
    print(output.keys())
    
    # plt.plot(output['plan'][0][0])
    plt.plot(output['lane_lines'][0, 0, :, 0])
    plt.plot(output['lane_lines'][0, 1, :, 0])
    plt.plot(output['lane_lines_stds'][0,:,0,0])
    plt.plot(output['road_edges'][0, 0, :, 0])
    plt.plot(output['road_edges'][0, 1, :, 0])
    plt.plot(output['road_edges_stds'][0,:,0,0])
    plt.show()
    


if __name__ == "__main__":
    main()
