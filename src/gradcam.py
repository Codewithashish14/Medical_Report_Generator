import numpy as np
import tensorflow as tf
from PIL import Image
def make_gradcam(model, img_arr, cls, layer_name=None):
    if layer_name is None:
        for l in reversed(model.layers):
            if 'conv' in l.name:
                layer_name = l.name
                break
    grad_model = tf.keras.models.Model([model.inputs], [model.get_layer(layer_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_arr[np.newaxis,...])
        loss = predictions[:, cls]
    grads = tape.gradient(loss, conv_outputs)[0]
    weights = np.mean(grads, axis=(0,1))
    cam = np.zeros(conv_outputs.shape[1:3], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * conv_outputs[0,:,:,i]
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-8)
    cam = Image.fromarray(np.uint8(cam*255)).resize((img_arr.shape[1], img_arr.shape[0]), Image.BILINEAR)
    return np.array(cam)/255.0